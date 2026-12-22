use crate::features;
use anyhow::{anyhow, Context, Result};
use datafusion::arrow::array::Int64Array;
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::Client;
use serde::Deserialize;
use std::fs;
use std::path::Path;
use std::thread;
use std::time::Duration;

const MANIFEST_URL: &str = "https://data.deadlock-api.com/v2/manifest.json";
const MAX_EMPTY_STREAK: usize = 250;

#[derive(Deserialize)]
struct Manifest {
    public_url: String,
    tables: ManifestTables,
}

#[derive(Deserialize)]
struct ManifestTables {
    match_player: TableEntries,
}

#[derive(Deserialize)]
struct TableEntries {
    files: Vec<FileEntry>,
}

#[derive(Deserialize)]
struct FileEntry {
    key: String,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    partition: Option<u64>,
    #[serde(default)]
    max_match_id: Option<u64>,
    #[serde(default)]
    max_start_time: Option<i64>,
}

/// Converts "YYYY-MM-DD" (UTC midnight) to Unix timestamp in seconds
fn parse_ymd_to_unix(date_str: &str) -> Result<i64> {
    let parts: Vec<&str> = date_str.trim().split('-').collect();
    if parts.len() != 3 {
        return Err(anyhow!("expected YYYY-MM-DD date, got '{date_str}'"));
    }
    let mut y: i64 = parts[0].parse()?;
    let m: i64 = parts[1].parse()?;
    let d: i64 = parts[2].parse()?;
    if m <= 2 {
        y -= 1;
    }
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days_since_epoch = era * 146097 + doe - 719468;
    Ok(days_since_epoch * 86_400)
}

async fn count_distinct_matches(vortex_path: &Path) -> Result<usize> {
    let ctx = features::vortex_context()?;
    features::register_vortex(&ctx, "t", vortex_path).await?;
    let batches = ctx
        .sql("SELECT CAST(COUNT(DISTINCT match_id) AS BIGINT) AS n FROM t")
        .await?
        .collect()
        .await?;
    let n = batches
        .first()
        .and_then(|b| b.column(0).as_any().downcast_ref::<Int64Array>())
        .map(|arr| arr.value(0) as usize)
        .unwrap_or(0);
    Ok(n)
}

async fn download_with_retries(client: &Client, url: &str, dest: &Path) -> Result<()> {
    for attempt in 0..3 {
        match client.get(url).send().await {
            Ok(resp) if resp.status().is_success() => {
                let bytes = resp.bytes().await?;
                fs::write(dest, &bytes)?;
                return Ok(());
            }
            Ok(resp) if attempt < 2 => {
                let status = resp.status();
                eprintln!("HTTP {status} for {url}, retrying...");
            }
            Ok(resp) => return Err(anyhow!("HTTP {} for {}", resp.status(), url)),
            Err(err) if attempt < 2 => {
                eprintln!("Download error ({err}), retrying...");
            }
            Err(err) => return Err(err.into()),
        }
        thread::sleep(Duration::from_secs(3 * (attempt + 1) as u64));
    }
    unreachable!()
}

async fn process_shard(
    raw_file: &Path,
    out_parquet: &Path,
    bin_seconds: i32,
    min_start_time: &str,
    end_buffer_s: i32,
    min_duration_s: i32,
) -> Result<()> {
    let ctx = features::vortex_context()?;
    features::register_vortex(&ctx, "raw_shard", raw_file).await?;

    let safe_start = min_start_time.replace('\'', "''");
    let sql = format!(
        r#"
        WITH base AS (
            SELECT
                match_id,
                start_time,
                duration_s,
                match_mode,
                winning_team,
                team,
                won,
                account_id AS player_account_id,
                player_slot,
                hero_id,
                assigned_lane,
                abandon_match_time_s,
                "stats.time_stamp_s" AS ts_arr,
                "stats.net_worth" AS nw_arr,
                "stats.kills" AS k_arr,
                "stats.deaths" AS d_arr,
                "stats.assists" AS a_arr,
                "stats.boss_damage" AS bd_arr,
                "stats.neutral_damage" AS nd_arr,
                "stats.creep_damage" AS cd_arr,
                "stats.player_damage" AS pd_arr,
                "stats.player_damage_taken" AS pdt_arr,
                "stats.damage_mitigated" AS dm_arr,
                "stats.self_healing" AS sh_arr,
                "stats.teammate_healing" AS th_arr,
                "stats.teammate_barriering" AS tb_arr,
                "stats.player_barriering" AS pb_arr,
                "stats.denies" AS den_arr
            FROM raw_shard
            WHERE game_mode = 'Normal'
              AND match_mode IN ('Unranked', 'Ranked')
              AND COALESCE(not_scored, false) = false
              AND COALESCE(low_pri_pool, false) = false
              AND team IN ('Team0', 'Team1')
              AND winning_team IN ('Team0', 'Team1')
              AND duration_s >= {min_duration_s}
              AND CAST(start_time AS TIMESTAMP) >= CAST('{safe_start} 00:00:00' AS TIMESTAMP)
              AND cardinality("stats.time_stamp_s") > 0
        ),
        match_qc AS (
            SELECT
                *,
                SUM(CASE WHEN team = 'Team0' THEN 1 ELSE 0 END) OVER (PARTITION BY match_id) AS n_t0,
                SUM(CASE WHEN team = 'Team1' THEN 1 ELSE 0 END) OVER (PARTITION BY match_id) AS n_t1,
                MAX(CASE WHEN COALESCE(abandon_match_time_s, 0) > 0 THEN 1 ELSE 0 END)
                    OVER (PARTITION BY match_id) AS has_abandon
            FROM base
        ),
        filtered AS (
            SELECT *
            FROM match_qc
            WHERE n_t0 = 6
              AND n_t1 = 6
              AND has_abandon = 0
        ),
        unnested AS (
            SELECT
                match_id,
                start_time,
                duration_s,
                match_mode,
                winning_team,
                team,
                won,
                player_account_id,
                player_slot,
                hero_id,
                assigned_lane,
                abandon_match_time_s,
                UNNEST(ts_arr) AS raw_ts,
                UNNEST(nw_arr) AS player_net_worth,
                UNNEST(k_arr) AS player_kills,
                UNNEST(d_arr) AS player_deaths,
                UNNEST(a_arr) AS player_assists,
                UNNEST(bd_arr) AS boss_damage,
                UNNEST(nd_arr) AS neutral_damage,
                UNNEST(cd_arr) AS creep_damage,
                UNNEST(pd_arr) AS player_damage,
                UNNEST(pdt_arr) AS player_damage_taken,
                UNNEST(dm_arr) AS damage_mitigated,
                UNNEST(sh_arr) AS self_healing,
                UNNEST(th_arr) AS teammate_healing,
                UNNEST(tb_arr) AS teammate_barriering,
                UNNEST(pb_arr) AS player_barriering,
                UNNEST(den_arr) AS player_denies
            FROM filtered
        ),
        binned AS (
            SELECT
                *,
                CAST(ROUND(CAST(raw_ts AS DOUBLE) / {bin_seconds}.0) * {bin_seconds} AS INT)
                    AS stat_time_stamp_s
            FROM unnested
            WHERE raw_ts IS NOT NULL
              AND raw_ts > 0
              AND raw_ts <= duration_s - {end_buffer_s}
        )
        SELECT
            match_id,
            team,
            player_slot,
            hero_id,
            stat_time_stamp_s,
            ANY_VALUE(start_time) AS start_time,
            ANY_VALUE(duration_s) AS duration_s,
            ANY_VALUE(match_mode) AS match_mode,
            ANY_VALUE(winning_team) AS winning_team,
            ANY_VALUE(won) AS won,
            ANY_VALUE(player_account_id) AS player_account_id,
            ANY_VALUE(assigned_lane) AS assigned_lane,
            ANY_VALUE(abandon_match_time_s) AS abandon_match_time_s,
            MAX(player_net_worth) AS player_net_worth,
            MAX(player_kills) AS player_kills,
            MAX(player_deaths) AS player_deaths,
            MAX(player_assists) AS player_assists,
            MAX(boss_damage) AS boss_damage,
            MAX(neutral_damage) AS neutral_damage,
            MAX(creep_damage) AS creep_damage,
            MAX(player_damage) AS player_damage,
            MAX(player_damage_taken) AS player_damage_taken,
            MAX(damage_mitigated) AS damage_mitigated,
            MAX(self_healing) AS self_healing,
            MAX(teammate_healing) AS teammate_healing,
            MAX(teammate_barriering) AS teammate_barriering,
            MAX(player_barriering) AS player_barriering,
            MAX(player_denies) AS player_denies
        FROM binned
        GROUP BY match_id, team, player_slot, hero_id, stat_time_stamp_s
        ORDER BY match_id, team, player_slot, stat_time_stamp_s
        "#
    );

    features::run_sql_to_vortex(&ctx, &sql, out_parquet).await?;

    Ok(())
}

pub async fn run(
    target_matches: usize,
    bin_seconds: i32,
    min_start_time: &str,
    end_buffer_s: i32,
    min_duration_s: i32,
    out_dir: &Path,
) -> Result<()> {
    fs::create_dir_all(out_dir)?;
    let min_start_unix = parse_ymd_to_unix(min_start_time)?;

    let client = Client::builder()
        .timeout(Duration::from_secs(180))
        .build()?;

    println!("Fetching manifest from {MANIFEST_URL}...");
    let manifest: Manifest = client
        .get(MANIFEST_URL)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await
        .context("failed to parse Deadlock manifest.json")?;

    let total_listed = manifest.tables.match_player.files.len();
    let mut files: Vec<FileEntry> = manifest
        .tables
        .match_player
        .files
        .into_iter()
        .filter(|e| {
            let ext_ok = e.key.ends_with(".vortex") || e.key.ends_with(".parquet");
            let date_ok = e.max_start_time.map(|t| t >= min_start_unix).unwrap_or(true);
            ext_ok && date_ok
        })
        .collect();

    // Sort newest matches first using manifest timestamps / match IDs
    files.sort_by(|a, b| {
        b.max_start_time
            .cmp(&a.max_start_time)
            .then_with(|| b.max_match_id.cmp(&a.max_match_id))
            .then_with(|| b.key.cmp(&a.key))
    });

    println!(
        "Filtered {total_listed} manifest shards -> {} shards with matches >= {min_start_time}",
        files.len()
    );

    let pb = ProgressBar::new(files.len() as u64);
    pb.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} [{elapsed_precise}] [{bar:30.cyan/blue}] {pos}/{len} ({msg})",
        )?
            .progress_chars("#>-"),
    );

    let mut total_matches = 0usize;
    let mut empty_streak = 0usize;

    for entry in &files {
        if total_matches >= target_matches {
            break;
        }

        let key_path = Path::new(&entry.key);
        let file_stem = key_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("shard");
        let raw_ext = key_path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("vortex");
        let kind_tag = entry.kind.as_deref().unwrap_or("shard");
        let shard_id = match entry.partition {
            Some(p) => format!("p{p}_{kind_tag}_{file_stem}"),
            None => format!("{kind_tag}_{file_stem}"),
        };

        let out_file = out_dir.join(format!("clean_ticks_{shard_id}.vortex"));
        let tmp_file = out_dir.join(format!("_tmp_clean_ticks_{shard_id}.vortex"));
        let raw_tmp = out_dir.join(format!("_raw_download_tmp.{raw_ext}"));

        // Reuse already-processed shard if present and valid
        if out_file.exists() && fs::metadata(&out_file).map(|m| m.len()).unwrap_or(0) > 0 {
            match count_distinct_matches(&out_file).await {
                Ok(n) => {
                    total_matches += n;
                    if n > 0 {
                        empty_streak = 0;
                    }
                    pb.set_message(format!("matches: {total_matches}/{target_matches} (cached)"));
                    pb.inc(1);
                    continue;
                }
                Err(_) => {
                    let _ = fs::remove_file(&out_file);
                }
            }
        }

        let url = format!("{}/{}", manifest.public_url.trim_end_matches('/'), entry.key);
        if let Err(err) = download_with_retries(&client, &url, &raw_tmp).await {
            pb.println(format!("Skipping {shard_id} (download failed): {err}"));
            let _ = fs::remove_file(&raw_tmp);
            pb.inc(1);
            continue;
        }

        let process_res = process_shard(
            &raw_tmp,
            &tmp_file,
            bin_seconds,
            min_start_time,
            end_buffer_s,
            min_duration_s,
        )
            .await;
        let _ = fs::remove_file(&raw_tmp);

        if let Err(err) = process_res {
            pb.println(format!("Skipping {shard_id} (SQL/vortex error): {err}"));
            let _ = fs::remove_file(&tmp_file);
            pb.inc(1);
            continue;
        }

        let n_matches = count_distinct_matches(&tmp_file).await.unwrap_or(0);
        if n_matches == 0 {
            let _ = fs::remove_file(&tmp_file);
            if total_matches > 0 {
                empty_streak += 1;
                if empty_streak >= MAX_EMPTY_STREAK {
                    pb.println(format!(
                        "Stopping early after {empty_streak} consecutive empty shards."
                    ));
                    break;
                }
            }
        } else {
            if out_file.exists() {
                let _ = fs::remove_file(&out_file);
            }
            fs::rename(&tmp_file, &out_file)?;
            total_matches += n_matches;
            empty_streak = 0;
        }

        pb.set_message(format!(
            "matches: {total_matches}/{target_matches} (last: {n_matches})"
        ));
        pb.inc(1);
    }

    pb.finish_with_message(format!("done: {total_matches} matches"));
    println!(
        "Done. Approx {total_matches} match-file entries written to {}.",
        out_dir.display()
    );
    Ok(())
}