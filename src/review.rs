use crate::calibrate::{apply_calibrator, CalibratorConfig};
use crate::features::{self, Z_BASE_COLS};
use anyhow::{anyhow, bail, Context, Result};
use datafusion::arrow::array::{Array, ArrayRef, Float64Array, Int64Array};
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::DataType;
use datafusion::prelude::*;
use forust_ml::gradientbooster::ContributionsMethod;
use forust_ml::{GradientBooster, Matrix};
use reqwest::Client;
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

const MARGIN_SCALE: f64 = 100.0;
const MIN_HERO_OBS: i64 = 30;
const BIN_SECONDS: f64 = 60.0;
const END_BUFFER_S: i32 = 60;

#[derive(Clone)]
struct ZBucket {
    n_obs: i64,
    means: [f64; 19],
    stds: [f64; 19],
}

struct ZStats {
    hero: HashMap<(i64, i32), ZBucket>,
    global: HashMap<i32, ZBucket>,
}

#[derive(Default, Clone)]
struct RawTick {
    boss_dmg: f64,
    neutral_dmg: f64,
    creep_dmg: f64,
    player_dmg: f64,
    dmg_taken: f64,
    deaths: f64,
    mitigated: f64,
    self_heal: f64,
    mate_heal: f64,
    mate_barrier: f64,
    self_barrier: f64,
    denies: f64,
}

#[derive(Clone)]
struct PlayerMeta {
    team: String,
    slot: i32,
    account_id: i64,
    hero_id: i64,
    kills: i64,
    deaths: i64,
    assists: i64,
    net_worth: i64,
    player_damage: i64,
    boss_damage: i64,
}

struct ScoredRow {
    team: String,
    slot: i32,
    hero_id: i64,
    ts_s: i32,
    elapsed_min: f64,
    feats: [f64; 32],
}

#[derive(Serialize)]
struct TickJs {
    min: f64,
    p0: f64,
    p1: f64,
    diff: f64,
    favored: String,
    drivers: Vec<String>,
}

struct TimelinePoint {
    elapsed_min: f64,
    team0_win_prob: f64,
    margin_diff_scaled: f64,
    favored_team: String,
    top_drivers: Vec<(String, f64)>,
}

struct PlayerSummary {
    team: String,
    slot: i32,
    account_id: i64,
    hero: String,
    avg_margin: f64,
    vs_team: f64,
    vs_opp: f64,
    early_vs_team: Option<f64>,
    mid_vs_team: Option<f64>,
    late_vs_team: Option<f64>,
    kills: i64,
    deaths: i64,
    assists: i64,
    net_worth: i64,
    player_damage: i64,
    boss_damage: i64,
    top_drivers: Vec<(String, f64)>,
}

fn pretty_feat(name: &str) -> &'static str {
    match name {
        "elapsed_min" => "Match Time",
        "boss_dmg_z" => "Boss Dmg (Z)",
        "neutral_dmg_z" => "Neutral Dmg (Z)",
        "creep_dmg_z" => "Creep Dmg (Z)",
        "player_dmg_z" => "Hero Dmg (Z)",
        "dmg_taken_z" => "Dmg Taken (Z)",
        "mitigated_per_death_z" => "Mitigated/Death (Z)",
        "self_heal_per_death_z" => "Self Heal/Death (Z)",
        "mate_heal_z" => "Mate Heal (Z)",
        "mate_barrier_z" => "Mate Barrier (Z)",
        "self_barrier_per_death_z" => "Self Barrier/Death (Z)",
        "denies_z" => "Denies (Z)",
        "boss_dmg_rate_z" => "Boss Dmg/m (Z)",
        "neutral_dmg_rate_z" => "Neutral Dmg/m (Z)",
        "creep_dmg_rate_z" => "Creep Dmg/m (Z)",
        "player_dmg_rate_z" => "Hero Dmg/m (Z)",
        "dmg_taken_rate_z" => "Dmg Taken/m (Z)",
        "mitigated_per_death_rate_z" => "Mitigated/D Rate (Z)",
        "self_heal_per_death_rate_z" => "Self Heal/D Rate (Z)",
        "self_barrier_per_death_rate_z" => "Self Barrier/D Rate (Z)",
        "boss_dmg_mix" => "Boss Dmg Share",
        "player_dmg_mix" => "Hero Dmg Share",
        "creep_dmg_mix" => "Creep Dmg Share",
        "neutral_dmg_mix" => "Neutral Dmg Share",
        "d_boss_dmg_mix" => "Recent Boss Share",
        "d_player_dmg_mix" => "Recent Hero Share",
        "d_creep_dmg_mix" => "Recent Creep Share",
        "d_neutral_dmg_mix" => "Recent Neutral Share",
        "dmg_trade_ratio" => "Dmg Trade Ratio",
        "d_dmg_trade_ratio" => "Recent Dmg Trade",
        "sustain_ratio" => "Sustain Ratio",
        "mitigation_share" => "Mitigation Share",
        _ => "Feature",
    }
}

fn norm_team(val: Option<&Value>) -> Option<String> {
    let s = match val? {
        Value::String(s) => s.trim().to_ascii_lowercase(),
        Value::Number(n) => n.to_string(),
        _ => return None,
    };
    match s.as_str() {
        "team0" | "0" | "amber" | "team_amber" => Some("Team0".to_string()),
        "team1" | "1" | "sapphire" | "team_sapphire" => Some("Team1".to_string()),
        _ => None,
    }
}

fn val_f64(obj: &Value, keys: &[&str]) -> f64 {
    for k in keys {
        if let Some(v) = obj.get(*k) {
            if let Some(f) = v.as_f64() {
                return f;
            }
            if let Some(i) = v.as_i64() {
                return i as f64;
            }
        }
    }
    0.0
}

fn val_i64(obj: &Value, keys: &[&str], default: i64) -> i64 {
    for k in keys {
        if let Some(v) = obj.get(*k) {
            if let Some(i) = v.as_i64() {
                return i;
            }
            if let Some(u) = v.as_u64() {
                return u as i64;
            }
            if let Some(f) = v.as_f64() {
                return f.round() as i64;
            }
        }
    }
    default
}

fn col_to_i64(col: &ArrayRef) -> Result<Vec<i64>> {
    let casted = cast(col, &DataType::Int64)?;
    let arr = casted
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| anyhow!("failed to cast column to Int64"))?;
    Ok((0..arr.len()).map(|i| arr.value(i)).collect())
}

fn col_to_f64(col: &ArrayRef) -> Result<Vec<f64>> {
    let casted = cast(col, &DataType::Float64)?;
    let arr = casted
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| anyhow!("failed to cast column to Float64"))?;
    Ok((0..arr.len())
        .map(|i| if arr.is_null(i) { 0.0 } else { arr.value(i) })
        .collect())
}

async fn load_zstats(model_dir: &Path) -> Result<ZStats> {
    let ctx = SessionContext::new();
    let hero_path = model_dir.join("hero_zstats.parquet");
    let global_path = model_dir.join("global_zstats.parquet");

    let mut select_cols = vec!["n_obs".to_string()];
    for c in Z_BASE_COLS {
        select_cols.push(format!("{c}__m"));
    }
    for c in Z_BASE_COLS {
        select_cols.push(format!("{c}__s"));
    }
    let cols_sql = select_cols.join(", ");

    // Hero zstats
    ctx.register_parquet(
        "hz",
        hero_path
            .to_str()
            .ok_or_else(|| anyhow!("non-utf8 hero_zstats path"))?,
        ParquetReadOptions::default(),
    )
        .await?;
    let h_batches = ctx
        .sql(&format!("SELECT hero_id, ts_min, {cols_sql} FROM hz"))
        .await?
        .collect()
        .await?;

    let mut hero = HashMap::new();
    for b in h_batches {
        let hero_ids = col_to_i64(b.column(0))?;
        let ts_mins = col_to_i64(b.column(1))?;
        let n_obs = col_to_i64(b.column(2))?;
        let mut mean_cols = Vec::with_capacity(19);
        let mut std_cols = Vec::with_capacity(19);
        for i in 0..19 {
            mean_cols.push(col_to_f64(b.column(3 + i))?);
            std_cols.push(col_to_f64(b.column(3 + 19 + i))?);
        }
        for row in 0..b.num_rows() {
            let mut means = [0.0; 19];
            let mut stds = [1.0; 19];
            for i in 0..19 {
                means[i] = mean_cols[i][row];
                stds[i] = std_cols[i][row].max(1e-6);
            }
            hero.insert(
                (hero_ids[row], ts_mins[row] as i32),
                ZBucket {
                    n_obs: n_obs[row],
                    means,
                    stds,
                },
            );
        }
    }

    // Global zstats
    ctx.register_parquet(
        "gz",
        global_path
            .to_str()
            .ok_or_else(|| anyhow!("non-utf8 global_zstats path"))?,
        ParquetReadOptions::default(),
    )
        .await?;
    let g_batches = ctx
        .sql(&format!("SELECT ts_min, {cols_sql} FROM gz"))
        .await?
        .collect()
        .await?;

    let mut global = HashMap::new();
    for b in g_batches {
        let ts_mins = col_to_i64(b.column(0))?;
        let n_obs = col_to_i64(b.column(1))?;
        let mut mean_cols = Vec::with_capacity(19);
        let mut std_cols = Vec::with_capacity(19);
        for i in 0..19 {
            mean_cols.push(col_to_f64(b.column(2 + i))?);
            std_cols.push(col_to_f64(b.column(2 + 19 + i))?);
        }
        for row in 0..b.num_rows() {
            let mut means = [0.0; 19];
            let mut stds = [1.0; 19];
            for i in 0..19 {
                means[i] = mean_cols[i][row];
                stds[i] = std_cols[i][row].max(1e-6);
            }
            global.insert(
                ts_mins[row] as i32,
                ZBucket {
                    n_obs: n_obs[row],
                    means,
                    stds,
                },
            );
        }
    }

    Ok(ZStats { hero, global })
}

async fn fetch_json_cached(client: &Client, url: &str, cache_path: &Path) -> Result<Value> {
    if cache_path.exists() {
        if let Ok(text) = fs::read_to_string(cache_path) {
            if let Ok(v) = serde_json::from_str::<Value>(&text) {
                return Ok(v);
            }
        }
    }
    if let Some(parent) = cache_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let resp = client
        .get(url)
        .header("User-Agent", "deadlock-win-predictor-rust/0.1")
        .send()
        .await?
        .error_for_status()?;
    let text = resp.text().await?;
    let v: Value = serde_json::from_str(&text)?;
    let _ = fs::write(cache_path, &text);
    Ok(v)
}

async fn load_hero_names(client: &Client, cache_dir: &Path) -> HashMap<i64, String> {
    let cache_path = cache_dir.join("heroes_cache.json");
    let mut map = HashMap::new();
    if let Ok(val) =
        fetch_json_cached(client, "https://assets.deadlock-api.com/v2/heroes", &cache_path).await
    {
        if let Some(arr) = val.as_array() {
            for h in arr {
                if let (Some(id), Some(name)) =
                    (h.get("id").and_then(|v| v.as_i64()), h.get("name").and_then(|v| v.as_str()))
                {
                    map.insert(id, name.to_string());
                }
            }
        }
    }
    map
}

fn load_death_smooth(model_dir: &Path) -> f64 {
    let meta_path = model_dir.join("metadata.json");
    if let Ok(text) = fs::read_to_string(meta_path) {
        if let Ok(v) = serde_json::from_str::<Value>(&text) {
            if let Some(ds) = v.get("death_smooth").and_then(|x| x.as_f64()) {
                if ds > 0.0 {
                    return ds;
                }
            }
        }
    }
    1.0
}

fn build_scored_rows(
    info: &Value,
    zstats: &ZStats,
    death_smooth: f64,
) -> Result<(String, Vec<ScoredRow>, HashMap<(String, i32), PlayerMeta>)> {
    let winning_team = norm_team(info.get("winning_team"))
        .ok_or_else(|| anyhow!("missing or invalid winning_team in match metadata"))?;
    let duration_s = val_i64(info, &["duration_s"], 0) as i32;
    let players = info
        .get("players")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow!("missing players array in match metadata"))?;

    let mut meta_map: HashMap<(String, i32), PlayerMeta> = HashMap::new();
    let mut candidate_rows: Vec<ScoredRow> = Vec::new();
    let mut team_counts: HashMap<(i32, String), usize> = HashMap::new();

    for (idx, p) in players.iter().enumerate() {
        let Some(team) = norm_team(p.get("team")) else {
            continue;
        };
        let Some(hero_id) = p.get("hero_id").and_then(|v| v.as_i64()) else {
            continue;
        };
        let slot = val_i64(p, &["player_slot"], idx as i64) as i32;
        let account_id = val_i64(p, &["account_id"], -1);

        let stats = p
            .get("stats")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();

        // Grab final snapshot for box-score summary
        let last_s = stats
            .iter()
            .max_by_key(|s| val_i64(s, &["time_stamp_s"], 0))
            .cloned()
            .unwrap_or(Value::Null);

        meta_map.insert(
            (team.clone(), slot),
            PlayerMeta {
                team: team.clone(),
                slot,
                account_id,
                hero_id,
                kills: val_i64(p, &["kills"], val_i64(&last_s, &["kills"], 0)),
                deaths: val_i64(
                    p,
                    &["deaths"],
                    val_i64(&last_s, &["deaths", "player_deaths"], 0),
                ),
                assists: val_i64(p, &["assists"], val_i64(&last_s, &["assists"], 0)),
                net_worth: val_i64(p, &["net_worth"], val_i64(&last_s, &["net_worth"], 0)),
                player_damage: val_i64(&last_s, &["player_damage"], 0),
                boss_damage: val_i64(&last_s, &["boss_damage"], 0),
            },
        );

        // Bin & dedup ticks matching src/extract.rs
        let mut binned: BTreeMap<i32, RawTick> = BTreeMap::new();
        for s in &stats {
            let raw_ts = val_i64(s, &["time_stamp_s"], 0) as i32;
            if raw_ts <= 0 {
                continue;
            }
            if duration_s > END_BUFFER_S && raw_ts > duration_s - END_BUFFER_S {
                continue;
            }
            let ts_bin = ((raw_ts as f64 / BIN_SECONDS).round() * BIN_SECONDS) as i32;
            if ts_bin <= 0 {
                continue;
            }
            let e = binned.entry(ts_bin).or_default();
            e.boss_dmg = e.boss_dmg.max(val_f64(s, &["boss_damage"]));
            e.neutral_dmg = e.neutral_dmg.max(val_f64(s, &["neutral_damage"]));
            e.creep_dmg = e.creep_dmg.max(val_f64(s, &["creep_damage"]));
            e.player_dmg = e.player_dmg.max(val_f64(s, &["player_damage"]));
            e.dmg_taken = e
                .dmg_taken
                .max(val_f64(s, &["player_damage_taken", "damage_taken"]));
            e.deaths = e.deaths.max(val_f64(s, &["player_deaths", "deaths"]));
            e.mitigated = e.mitigated.max(val_f64(s, &["damage_mitigated"]));
            e.self_heal = e.self_heal.max(val_f64(s, &["self_healing"]));
            e.mate_heal = e.mate_heal.max(val_f64(s, &["teammate_healing"]));
            e.mate_barrier = e.mate_barrier.max(val_f64(s, &["teammate_barriering"]));
            e.self_barrier = e.self_barrier.max(val_f64(s, &["player_barriering"]));
            e.denies = e.denies.max(val_f64(s, &["player_denies", "denies"]));
        }

        // Compute flow rates, z-scores, and ratios matching src/features.rs
        let mut prev_ts = 0i32;
        let mut prev = RawTick::default();
        for (ts_s, cur) in binned {
            let dt_min = ((ts_s - prev_ts) as f64).max(60.0) / 60.0;
            let d_boss = (cur.boss_dmg - prev.boss_dmg).max(0.0);
            let d_neut = (cur.neutral_dmg - prev.neutral_dmg).max(0.0);
            let d_creep = (cur.creep_dmg - prev.creep_dmg).max(0.0);
            let d_player = (cur.player_dmg - prev.player_dmg).max(0.0);
            let d_taken = (cur.dmg_taken - prev.dmg_taken).max(0.0);
            let d_deaths = (cur.deaths - prev.deaths).max(0.0);
            let d_mit = (cur.mitigated - prev.mitigated).max(0.0);
            let d_sheal = (cur.self_heal - prev.self_heal).max(0.0);
            let d_sbar = (cur.self_barrier - prev.self_barrier).max(0.0);

            let ts_min = (ts_s as f64 / 60.0).round() as i32;
            let elapsed_min = ts_s as f64 / 60.0;

            let base_19 = [
                cur.boss_dmg,
                cur.neutral_dmg,
                cur.creep_dmg,
                cur.player_dmg,
                cur.dmg_taken,
                cur.mitigated / (cur.deaths + death_smooth),
                cur.self_heal / (cur.deaths + death_smooth),
                cur.mate_heal,
                cur.mate_barrier,
                cur.self_barrier / (cur.deaths + death_smooth),
                cur.denies,
                d_boss / dt_min,
                d_neut / dt_min,
                d_creep / dt_min,
                d_player / dt_min,
                d_taken / dt_min,
                (d_mit / dt_min) / (d_deaths + death_smooth),
                (d_sheal / dt_min) / (d_deaths + death_smooth),
                (d_sbar / dt_min) / (d_deaths + death_smooth),
            ];

            let hero_b = zstats
                .hero
                .get(&(hero_id, ts_min))
                .filter(|b| b.n_obs >= MIN_HERO_OBS);
            let glob_b = zstats.global.get(&ts_min);

            let mut feats = [0.0f64; 32];
            feats[0] = elapsed_min;
            for i in 0..19 {
                let (m, s) = match (hero_b, glob_b) {
                    (Some(h), _) => (h.means[i], h.stds[i]),
                    (None, Some(g)) => (g.means[i], g.stds[i]),
                    (None, None) => (0.0, 1.0),
                };
                feats[1 + i] = ((base_19[i] - m) / s.max(1e-6)).clamp(-6.0, 6.0);
            }

            let tot_dmg = cur.player_dmg + cur.boss_dmg + cur.creep_dmg + cur.neutral_dmg + 1.0;
            let d_tot_dmg = d_player + d_boss + d_creep + d_neut + 1.0;
            feats[20] = cur.boss_dmg / tot_dmg;
            feats[21] = cur.player_dmg / tot_dmg;
            feats[22] = cur.creep_dmg / tot_dmg;
            feats[23] = cur.neutral_dmg / tot_dmg;
            feats[24] = d_boss / d_tot_dmg;
            feats[25] = d_player / d_tot_dmg;
            feats[26] = d_creep / d_tot_dmg;
            feats[27] = d_neut / d_tot_dmg;
            feats[28] = cur.player_dmg / ((cur.dmg_taken + 1.0) * (cur.deaths + death_smooth));
            feats[29] = d_player / ((d_taken + 1.0) * (d_deaths + death_smooth));
            feats[30] = (cur.self_heal + cur.mate_heal + cur.mate_barrier + cur.self_barrier)
                / (cur.dmg_taken + 1.0);
            feats[31] = cur.mitigated / (cur.dmg_taken + cur.mitigated + 1.0);

            *team_counts.entry((ts_s, team.clone())).or_insert(0) += 1;
            candidate_rows.push(ScoredRow {
                team: team.clone(),
                slot,
                hero_id,
                ts_s,
                elapsed_min,
                feats,
            });

            prev_ts = ts_s;
            prev = cur;
        }
    }

    // Keep only full 6v6 ticks
    let rows: Vec<ScoredRow> = candidate_rows
        .into_iter()
        .filter(|r| {
            team_counts.get(&(r.ts_s, "Team0".to_string())).copied().unwrap_or(0) == 6
                && team_counts.get(&(r.ts_s, "Team1".to_string())).copied().unwrap_or(0) == 6
        })
        .collect();

    if rows.is_empty() {
        bail!("No valid 6v6 player ticks found for this match");
    }

    Ok((winning_team, rows, meta_map))
}

fn mean_slice(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / xs.len() as f64
    }
}

fn fmt_k(v: i64) -> String {
    if v >= 1000 {
        format!("{:.1}k", v as f64 / 1000.0)
    } else {
        v.to_string()
    }
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn build_html_report(
    match_id: u64,
    winning_team: &str,
    timeline: &[TimelinePoint],
    summaries: &[PlayerSummary],
    winner_min_prob: f64,
    top_k: usize,
) -> String {
    let svg_w = 960.0;
    let svg_h = 250.0;
    let (pad_l, pad_r, pad_t, pad_b) = (52.0, 24.0, 22.0, 34.0);
    let plot_w = svg_w - pad_l - pad_r;
    let plot_h = svg_h - pad_t - pad_b;
    let max_min = timeline
        .iter()
        .map(|t| t.elapsed_min)
        .fold(1.0f64, f64::max);

    let px = |m: f64| pad_l + (m / max_min) * plot_w;
    let py = |p: f64| pad_t + (1.0 - p.clamp(0.0, 1.0)) * plot_h;
    let mid_y = py(0.5);

    let mut y_guides = String::new();
    for pct in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let gy = py(pct);
        let style = if (pct - 0.5).abs() < 1e-9 {
            r##"stroke-dasharray="5 5" stroke="#64748b""##
        } else {
            r##"stroke="#1e293b""##
        };
        y_guides.push_str(&format!(
            r#"<line x1="{pad_l}" y1="{gy:.1}" x2="{:.1}" y2="{gy:.1}" {style} stroke-width="1" />"#,
            svg_w - pad_r
        ));
        y_guides.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" text-anchor="end" fill="#94a3b8" font-size="11">{}%</text>"##,
            pad_l - 8.0,
            gy + 4.0,
            (pct * 100.0).round() as i32
        ));
    }

    let pts: Vec<(f64, f64)> = timeline
        .iter()
        .map(|t| (px(t.elapsed_min), py(t.team0_win_prob)))
        .collect();
    let polyline: String = pts
        .iter()
        .map(|(x, y)| format!("{x:.1},{y:.1}"))
        .collect::<Vec<_>>()
        .join(" ");
    let area_pts = if let (Some(first), Some(last)) = (pts.first(), pts.last()) {
        format!(
            "{:.1},{mid_y:.1} {polyline} {:.1},{mid_y:.1}",
            first.0, last.0
        )
    } else {
        String::new()
    };

    let mut x_labels = String::new();
    for t in timeline {
        let lx = px(t.elapsed_min);
        x_labels.push_str(&format!(
            r##"<text x="{lx:.1}" y="{:.1}" text-anchor="middle" fill="#94a3b8" font-size="11">{:.0}m</text>"##,
            svg_h - 10.0,
            t.elapsed_min
        ));
    }

    let mut circles = String::new();
    let mut tick_js = Vec::with_capacity(timeline.len());
    for (idx, (t, (cx, cy))) in timeline.iter().zip(pts.iter()).enumerate() {
        let color = if t.team0_win_prob >= 0.5 {
            "#f59e0b"
        } else {
            "#38bdf8"
        };
        circles.push_str(&format!(
            r##"<circle class="tick-dot" data-idx="{idx}" cx="{cx:.1}" cy="{cy:.1}" r="5.5" fill="{color}" stroke="#0b0f17" stroke-width="2" />"##
        ));
        tick_js.push(TickJs {
            min: t.elapsed_min,
            p0: (t.team0_win_prob * 1000.0).round() / 10.0,
            p1: ((1.0 - t.team0_win_prob) * 1000.0).round() / 10.0,
            diff: (t.margin_diff_scaled * 100.0).round() / 100.0,
            favored: t.favored_team.clone(),
            drivers: t
                .top_drivers
                .iter()
                .take(3)
                .map(|(f, v)| format!("{} ({v:+.2})", pretty_feat(f)))
                .collect(),
        });
    }

    let max_abs_margin = summaries
        .iter()
        .map(|s| s.avg_margin.abs())
        .fold(25.0f64, f64::max);

    let render_team = |team_name: &str, css_cls: &str| -> String {
        let mut players: Vec<&PlayerSummary> = summaries
            .iter()
            .filter(|s| s.team == team_name)
            .collect();
        players.sort_by(|a, b| b.avg_margin.total_cmp(&a.avg_margin));

        let won = team_name == winning_team;
        let team_avg = mean_slice(&players.iter().map(|p| p.avg_margin).collect::<Vec<_>>());
        let tag_cls = if won { "tag-win" } else { "tag-loss" };
        let tag_txt = if won { "WIN" } else { "LOSS" };

        let mut cards = String::new();
        for p in players {
            let pct_w = ((p.avg_margin.abs() / max_abs_margin) * 50.0).min(50.0);
            let bar_left = if p.avg_margin >= 0.0 {
                50.0
            } else {
                50.0 - pct_w
            };
            let bar_cls = if p.avg_margin >= 0.0 {
                "bar-pos"
            } else {
                "bar-neg"
            };
            let fmt_opt = |o: Option<f64>| {
                o.map(|v| format!("{v:+.2}"))
                    .unwrap_or_else(|| "n/a".to_string())
            };
            let acct = if p.account_id > 0 {
                format!("ID {}", p.account_id)
            } else {
                format!("Slot {}", p.slot)
            };

            let mut chips = String::new();
            for (feat, val) in &p.top_drivers {
                let chip_cls = if *val >= 0.0 { "chip-pos" } else { "chip-neg" };
                chips.push_str(&format!(
                    r#"<span class="chip {chip_cls}" title="{}">{} <b>{val:+.2}</b></span>"#,
                    html_escape(feat),
                    html_escape(pretty_feat(feat))
                ));
            }

            cards.push_str(&format!(
                r#"
                <div class="player-card">
                  <div class="p-head">
                    <div class="p-title">
                      <span class="p-hero">{}</span>
                      <span class="p-meta">Slot {} &bull; {}</span>
                    </div>
                    <div class="p-nums">
                      <span class="num-pill">Margin <b>{:+.2}</b></span>
                      <span class="num-pill">vs Team <b>{:+.2}</b></span>
                      <span class="num-pill">vs Opp <b>{:+.2}</b></span>
                    </div>
                  </div>
                  <div class="bar-wrap">
                    <div class="bar-mid"></div>
                    <div class="bar-fill {bar_cls}" style="left:{bar_left:.1}%;width:{pct_w:.1}%;"></div>
                  </div>
                  <div class="p-sub">
                    <span>Phases vs Team (E/M/L): <b>{} / {} / {}</b></span>
                    <span>K/D/A: <b>{}/{}/{}</b> &bull; Hero: <b>{}</b> &bull; Boss: <b>{}</b> &bull; Souls: <b>{}</b></span>
                  </div>
                  <div class="drv-lbl">Top {top_k} Margin Contributions</div>
                  <div class="chip-row">{chips}</div>
                </div>
                "#,
                html_escape(&p.hero),
                p.slot,
                html_escape(&acct),
                p.avg_margin,
                p.vs_team,
                p.vs_opp,
                fmt_opt(p.early_vs_team),
                fmt_opt(p.mid_vs_team),
                fmt_opt(p.late_vs_team),
                p.kills,
                p.deaths,
                p.assists,
                fmt_k(p.player_damage),
                fmt_k(p.boss_damage),
                fmt_k(p.net_worth),
            ));
        }

        format!(
            r#"
            <section class="team-col {css_cls}">
              <div class="team-hdr">
                <div>
                  <h2>{team_name}</h2>
                  <span class="team-avg">Team Avg Margin: <b>{team_avg:+.2}</b></span>
                </div>
                <span class="team-tag {tag_cls}">{tag_txt}</span>
              </div>
              {cards}
            </section>
            "#
        )
    };

    let duration_min = timeline.last().map(|t| t.elapsed_min).unwrap_or(0.0);
    let header_meta = format!(
        r#"
        <span class="hdr-pill">Winner: <b>{}</b></span>
        <span class="hdr-pill">Duration: <b>{duration_min:.1}m</b></span>
        <span class="hdr-pill">Ticks: <b>{}</b></span>
        <span class="hdr-pill">Winner Low: <b>{:.1}%</b></span>
        "#,
        html_escape(winning_team),
        timeline.len(),
        winner_min_prob * 100.0
    );

    let svg_body = format!(
        r##"
        <svg viewBox="0 0 {svg_w} {svg_h}" role="img" aria-label="Win Probability Timeline">
          <defs>
            <linearGradient id="probGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#f59e0b" stop-opacity="0.28" />
              <stop offset="50%" stop-color="#64748b" stop-opacity="0.06" />
              <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.28" />
            </linearGradient>
          </defs>
          {y_guides}
          {x_labels}
          <polygon points="{area_pts}" fill="url(#probGrad)" />
          <polyline points="{polyline}" fill="none" stroke="#e2e8f0" stroke-width="2.5" stroke-linejoin="round" />
          {circles}
        </svg>
        "##
    );

    let ticks_json = serde_json::to_string(&tick_js).unwrap_or_else(|_| "[]".to_string());

    HTML_TEMPLATE
        .replace("__MATCH_ID__", &match_id.to_string())
        .replace("__HEADER_META__", &header_meta)
        .replace("__SVG_BODY__", &svg_body)
        .replace("__TEAM0_HTML__", &render_team("Team0", "team0"))
        .replace("__TEAM1_HTML__", &render_team("Team1", "team1"))
        .replace("__TICKS_JSON__", &ticks_json)
}

const HTML_TEMPLATE: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Match __MATCH_ID__ — Deadlock Player Margin Report</title>
<style>
  :root {
    --bg: #070a10; --panel: #0f1522; --panel-2: #141c2d; --border: #1f2a40;
    --text: #e2e8f0; --muted: #94a3b8; --amber: #f59e0b; --sapphire: #38bdf8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 28px 24px 48px; color: var(--text);
    background: radial-gradient(circle at top center, #11192b 0%, var(--bg) 55%);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }
  .wrap { max-width: 1260px; margin: 0 auto; }
  header {
    display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap;
    gap: 16px; margin-bottom: 20px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
  }
  h1 { margin: 0; font-size: 23px; letter-spacing: -0.02em; }
  .hdr-meta { display: flex; gap: 10px; flex-wrap: wrap; color: var(--muted); font-size: 13px; }
  .hdr-pill { background: var(--panel); border: 1px solid var(--border); border-radius: 999px; padding: 5px 12px; }
  .hdr-pill b { color: var(--text); }
  .chart-panel {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 16px 20px; margin-bottom: 20px;
  }
  .chart-hdr { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
  .chart-hdr h3 { margin: 0; font-size: 15px; }
  .tick-inspector { font-size: 12px; color: var(--muted); min-height: 18px; }
  .tick-inspector b { color: var(--text); }
  svg { width: 100%; height: auto; display: block; }
  .tick-dot { cursor: pointer; transition: r 0.12s ease; }
  .tick-dot:hover { r: 8; }
  .teams-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(540px, 1fr)); gap: 20px; }
  .team-col { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }
  .team-hdr {
    display: flex; justify-content: space-between; align-items: center;
    padding-bottom: 12px; margin-bottom: 12px; border-bottom: 1px solid var(--border);
  }
  .team-hdr h2 { margin: 0; font-size: 18px; }
  .team0 h2 { color: var(--amber); }
  .team1 h2 { color: var(--sapphire); }
  .team-avg { font-size: 12px; color: var(--muted); }
  .team-avg b { color: var(--text); }
  .team-tag { font-size: 11px; font-weight: 800; padding: 4px 10px; border-radius: 6px; letter-spacing: 0.06em; }
  .tag-win { background: rgba(34, 197, 94, 0.18); color: #86efac; border: 1px solid rgba(34, 197, 94, 0.45); }
  .tag-loss { background: rgba(239, 68, 68, 0.15); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.4); }
  .player-card {
    background: var(--panel-2); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 14px; margin-bottom: 10px;
  }
  .player-card:last-child { margin-bottom: 0; }
  .p-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
  .p-title { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .p-hero { font-weight: 700; font-size: 15px; }
  .p-meta { font-size: 11px; color: var(--muted); }
  .p-nums { display: flex; gap: 6px; flex-wrap: wrap; }
  .num-pill {
    font-size: 11px; color: var(--muted); background: rgba(7, 10, 16, 0.55);
    border: 1px solid rgba(255, 255, 255, 0.06); border-radius: 6px; padding: 2px 7px;
  }
  .num-pill b { color: var(--text); }
  .bar-wrap { position: relative; height: 7px; background: #0a0f1a; border-radius: 999px; margin-bottom: 8px; overflow: hidden; }
  .bar-mid { position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: #475569; z-index: 2; }
  .bar-fill { position: absolute; top: 0; bottom: 0; border-radius: 999px; }
  .bar-pos { background: linear-gradient(90deg, #16a34a, #4ade80); }
  .bar-neg { background: linear-gradient(90deg, #f87171, #dc2626); }
  .p-sub {
    display: flex; justify-content: space-between; flex-wrap: wrap;
    gap: 6px; font-size: 11.5px; color: var(--muted); margin-bottom: 8px;
  }
  .p-sub b { color: #cbd5e1; }
  .drv-lbl { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin-bottom: 5px; }
  .chip-row { display: flex; gap: 6px; flex-wrap: wrap; }
  .chip { font-size: 11px; padding: 2px 8px; border-radius: 6px; border: 1px solid transparent; }
  .chip-pos { background: rgba(34, 197, 94, 0.12); border-color: rgba(34, 197, 94, 0.35); color: #bbf7d0; }
  .chip-neg { background: rgba(239, 68, 68, 0.12); border-color: rgba(239, 68, 68, 0.35); color: #fecaca; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div><h1>Match __MATCH_ID__ — Player Margin &amp; Contribution Report</h1></div>
    <div class="hdr-meta">__HEADER_META__</div>
  </header>
  <div class="chart-panel">
    <div class="chart-hdr">
      <h3>Team0 Calibrated Win Probability Timeline (Amber vs Sapphire)</h3>
      <div id="tick-inspector" class="tick-inspector">Hover any dot to inspect match-level drivers at that minute.</div>
    </div>
    __SVG_BODY__
  </div>
  <div class="teams-grid">
    __TEAM0_HTML__
    __TEAM1_HTML__
  </div>
</div>
<script>
const TICKS = __TICKS_JSON__;
const box = document.getElementById("tick-inspector");
document.querySelectorAll(".tick-dot").forEach(dot => {
  dot.addEventListener("mouseenter", () => {
    const t = TICKS[Number(dot.dataset.idx)];
    if (!t) return;
    const drv = t.drivers.length ? t.drivers.join(" • ") : "none";
    box.innerHTML = `<b>${t.min.toFixed(1)}m</b> | Team0 <b>${t.p0}%</b> / Team1 <b>${t.p1}%</b> | diff <b>${t.diff >= 0 ? '+' : ''}${t.diff.toFixed(2)}</b> | Top drivers: <b>${drv}</b>`;
  });
});
</script>
</body>
</html>
"#;

pub async fn run(
    match_id: u64,
    model_dir: &Path,
    output_html: Option<&Path>,
    top_k: usize,
    no_open: bool,
) -> Result<()> {
    let client = Client::builder().timeout(Duration::from_secs(30)).build()?;
    let reports_dir = model_dir.join("reports");
    let cache_dir = reports_dir.join("cache");
    fs::create_dir_all(&cache_dir)?;

    println!("Fetching match {match_id} metadata...");
    let match_url = format!("https://api.deadlock-api.com/v1/matches/{match_id}/metadata");
    let payload = fetch_json_cached(&client, &match_url, &cache_dir.join(format!("{match_id}.json")))
        .await
        .with_context(|| format!("failed to fetch match {match_id}"))?;
    let info = payload.get("match_info").unwrap_or(&payload);

    let hero_names = load_hero_names(&client, &cache_dir).await;
    let zstats = load_zstats(model_dir).await?;
    let death_smooth = load_death_smooth(model_dir);
    let (winning_team, rows, meta_map) = build_scored_rows(info, &zstats, death_smooth)?;

    let model_path = model_dir.join("nw_free_player_model.json");
    let booster = GradientBooster::load_booster(
        model_path
            .to_str()
            .ok_or_else(|| anyhow!("non-utf8 model path"))?,
    )
        .map_err(|e| anyhow!("failed to load booster: {e:?}"))?;

    let cal_text = fs::read_to_string(model_dir.join("team_calibrator.json"))
        .context("failed to read team_calibrator.json")?;
    let calibrator: CalibratorConfig = serde_json::from_str(&cal_text)?;

    // Build column-major Matrix (n_rows x 32)
    let n_rows = rows.len();
    let n_feats = 32usize;
    let mut col_major = vec![0.0f64; n_rows * n_feats];
    for (r_idx, r) in rows.iter().enumerate() {
        for c in 0..n_feats {
            col_major[c * n_rows + r_idx] = r.feats[c];
        }
    }
    let matrix = Matrix::new(&col_major, n_rows, n_feats);

    let margins = booster.predict(&matrix, true);
    let contribs = booster.predict_contributions(&matrix, ContributionsMethod::Shapley, true);

    // Auto-detect row-major vs col-major layout from row 0 additivity check
    let stride = n_feats + 1;
    let rm_sum: f64 = (0..stride).map(|c| contribs[c]).sum();
    let cm_sum: f64 = (0..stride).map(|c| contribs[c * n_rows]).sum();
    let is_row_major = (rm_sum - margins[0]).abs() <= (cm_sum - margins[0]).abs();
    let get_contrib = |r: usize, c: usize| -> f64 {
        if is_row_major {
            contribs[r * stride + c]
        } else {
            contribs[c * n_rows + r]
        }
    };

    let feat_names = features::feature_cols();

    // Group row indices by tick timestamp
    let mut by_tick: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for (idx, r) in rows.iter().enumerate() {
        by_tick.entry(r.ts_s).or_default().push(idx);
    }

    struct PlayerAcc {
        team: String,
        slot: i32,
        hero_id: i64,
        margins: Vec<f64>,
        d_team: Vec<f64>,
        d_opp: Vec<f64>,
        early: Vec<f64>,
        mid: Vec<f64>,
        late: Vec<f64>,
        feat_contribs: [Vec<f64>; 32],
    }

    let mut player_acc: HashMap<(String, i32), PlayerAcc> = HashMap::new();
    let mut timeline: Vec<TimelinePoint> = Vec::with_capacity(by_tick.len());

    for (_ts, idxs) in by_tick {
        let elapsed_min = rows[idxs[0]].elapsed_min;
        let t0: Vec<usize> = idxs.iter().copied().filter(|&i| rows[i].team == "Team0").collect();
        let t1: Vec<usize> = idxs.iter().copied().filter(|&i| rows[i].team == "Team1").collect();
        if t0.is_empty() || t1.is_empty() {
            continue;
        }

        let t0_mean = mean_slice(&t0.iter().map(|&i| margins[i]).collect::<Vec<_>>());
        let t1_mean = mean_slice(&t1.iter().map(|&i| margins[i]).collect::<Vec<_>>());
        let margin_diff = t0_mean - t1_mean;
        let p0 = apply_calibrator(&calibrator, margin_diff, elapsed_min);

        // Match-level feature drivers (Team0 mean - Team1 mean, excluding elapsed_min)
        let mut tick_drivers: Vec<(String, f64)> = (1..n_feats)
            .map(|c| {
                let c0 = mean_slice(&t0.iter().map(|&i| get_contrib(i, c)).collect::<Vec<_>>());
                let c1 = mean_slice(&t1.iter().map(|&i| get_contrib(i, c)).collect::<Vec<_>>());
                (feat_names[c].clone(), (c0 - c1) * MARGIN_SCALE)
            })
            .collect();
        tick_drivers.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        tick_drivers.truncate(3);

        timeline.push(TimelinePoint {
            elapsed_min,
            team0_win_prob: p0,
            margin_diff_scaled: margin_diff * MARGIN_SCALE,
            favored_team: if p0 >= 0.5 { "Team0" } else { "Team1" }.to_string(),
            top_drivers: tick_drivers,
        });

        for i in idxs {
            let r = &rows[i];
            let own_m = if r.team == "Team0" { t0_mean } else { t1_mean };
            let opp_m = if r.team == "Team0" { t1_mean } else { t0_mean };
            let d_team = (margins[i] - own_m) * MARGIN_SCALE;
            let d_opp = (margins[i] - opp_m) * MARGIN_SCALE;

            let acc = player_acc
                .entry((r.team.clone(), r.slot))
                .or_insert_with(|| PlayerAcc {
                    team: r.team.clone(),
                    slot: r.slot,
                    hero_id: r.hero_id,
                    margins: Vec::new(),
                    d_team: Vec::new(),
                    d_opp: Vec::new(),
                    early: Vec::new(),
                    mid: Vec::new(),
                    late: Vec::new(),
                    feat_contribs: std::array::from_fn(|_| Vec::new()),
                });

            acc.margins.push(margins[i] * MARGIN_SCALE);
            acc.d_team.push(d_team);
            acc.d_opp.push(d_opp);
            if elapsed_min <= 12.0 {
                acc.early.push(d_team);
            } else if elapsed_min <= 25.0 {
                acc.mid.push(d_team);
            } else {
                acc.late.push(d_team);
            }
            for c in 1..n_feats {
                acc.feat_contribs[c].push(get_contrib(i, c) * MARGIN_SCALE);
            }
        }
    }

    let winner_min_prob = timeline
        .iter()
        .map(|t| {
            if winning_team == "Team0" {
                t.team0_win_prob
            } else {
                1.0 - t.team0_win_prob
            }
        })
        .fold(1.0f64, f64::min);

    let mut summaries: Vec<PlayerSummary> = player_acc
        .into_iter()
        .map(|(key, acc)| {
            let extra = meta_map.get(&key);
            let mut drivers: Vec<(String, f64)> = (1..n_feats)
                .map(|c| (feat_names[c].clone(), mean_slice(&acc.feat_contribs[c])))
                .collect();
            drivers.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
            drivers.truncate(top_k);

            PlayerSummary {
                team: acc.team,
                slot: acc.slot,
                account_id: extra.map(|m| m.account_id).unwrap_or(-1),
                hero: hero_names
                    .get(&acc.hero_id)
                    .cloned()
                    .unwrap_or_else(|| format!("Hero {}", acc.hero_id)),
                avg_margin: mean_slice(&acc.margins),
                vs_team: mean_slice(&acc.d_team),
                vs_opp: mean_slice(&acc.d_opp),
                early_vs_team: (!acc.early.is_empty()).then(|| mean_slice(&acc.early)),
                mid_vs_team: (!acc.mid.is_empty()).then(|| mean_slice(&acc.mid)),
                late_vs_team: (!acc.late.is_empty()).then(|| mean_slice(&acc.late)),
                kills: extra.map(|m| m.kills).unwrap_or(0),
                deaths: extra.map(|m| m.deaths).unwrap_or(0),
                assists: extra.map(|m| m.assists).unwrap_or(0),
                net_worth: extra.map(|m| m.net_worth).unwrap_or(0),
                player_damage: extra.map(|m| m.player_damage).unwrap_or(0),
                boss_damage: extra.map(|m| m.boss_damage).unwrap_or(0),
                top_drivers: drivers,
            }
        })
        .collect();

    summaries.sort_by(|a, b| {
        a.team
            .cmp(&b.team)
            .then_with(|| b.avg_margin.total_cmp(&a.avg_margin))
    });

    println!(
        "\nMatch {match_id} | Winner: {winning_team} | Ticks: {} | Winner Low: {:.1}%",
        timeline.len(),
        winner_min_prob * 100.0
    );
    for p in &summaries {
        let drv = p
            .top_drivers
            .iter()
            .map(|(f, v)| format!("{}({v:+.2})", pretty_feat(f)))
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "  {} | {:<16} | margin={:+6.2} | vs_team={:+6.2} | top{top_k}: {drv}",
            p.team, p.hero, p.avg_margin, p.vs_team
        );
    }

    let out_path: PathBuf = output_html
        .map(Path::to_path_buf)
        .unwrap_or_else(|| reports_dir.join(format!("match_{match_id}_review.html")));
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let html = build_html_report(
        match_id,
        &winning_team,
        &timeline,
        &summaries,
        winner_min_prob,
        top_k,
    );
    fs::write(&out_path, html)?;
    println!("\nSaved HTML report -> {}", out_path.display());

    if !no_open && cfg!(target_os = "windows") {
        let _ = Command::new("cmd")
            .args(["/C", "start", "", &out_path.to_string_lossy()])
            .spawn();
    }
    Ok(())
}