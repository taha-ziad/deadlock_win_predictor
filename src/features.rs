use anyhow::{anyhow, bail, Result};
use datafusion::arrow::array::{Float64Array, Int64Array};
use datafusion::config::TableParquetOptions;
use datafusion::dataframe::DataFrameWriteOptions;
use datafusion::prelude::*;
use std::fs;
use std::path::Path;
use std::time::Instant;

/// 19 base columns standardized per (hero_id, ts_min) on the train split
pub const Z_BASE_COLS: [&str; 19] = [
    "boss_dmg",
    "neutral_dmg",
    "creep_dmg",
    "player_dmg",
    "dmg_taken",
    "mitigated_per_death",
    "self_heal_per_death",
    "mate_heal",
    "mate_barrier",
    "self_barrier_per_death",
    "denies",
    "boss_dmg_rate",
    "neutral_dmg_rate",
    "creep_dmg_rate",
    "player_dmg_rate",
    "dmg_taken_rate",
    "mitigated_per_death_rate",
    "self_heal_per_death_rate",
    "self_barrier_per_death_rate",
];

/// 12 single-player allocation and efficiency ratios
pub const SELF_RATIO_COLS: [&str; 12] = [
    "boss_dmg_mix",
    "player_dmg_mix",
    "creep_dmg_mix",
    "neutral_dmg_mix",
    "d_boss_dmg_mix",
    "d_player_dmg_mix",
    "d_creep_dmg_mix",
    "d_neutral_dmg_mix",
    "dmg_trade_ratio",
    "d_dmg_trade_ratio",
    "sustain_ratio",
    "mitigation_share",
];

/// All 32 NW-free features in exact model column order:
/// elapsed_min + 19 hero-time z-scores + 12 self ratios
pub fn feature_cols() -> Vec<String> {
    let mut cols = Vec::with_capacity(1 + Z_BASE_COLS.len() + SELF_RATIO_COLS.len());
    cols.push("elapsed_min".to_string());
    for col in Z_BASE_COLS {
        cols.push(format!("{col}_z"));
    }
    for col in SELF_RATIO_COLS {
        cols.push(col.to_string());
    }
    cols
}

pub fn format_elapsed(seconds: f64) -> String {
    if seconds < 60.0 {
        format!("{seconds:.1}s")
    } else {
        let mins = (seconds / 60.0).floor() as u64;
        let rem = seconds - (mins as f64) * 60.0;
        format!("{mins}m {rem:.1}s")
    }
}

fn path_to_str(path: &Path) -> Result<&str> {
    path.to_str()
        .ok_or_else(|| anyhow!("non-utf8 path: {}", path.display()))
}

pub async fn run_sql_to_parquet(ctx: &SessionContext, sql: &str, out_path: &Path) -> Result<()> {
    let df = ctx.sql(sql).await?;
    let mut opts = TableParquetOptions::default();
    opts.global.compression = Some(
        "zstd(3)"
            .parse()
            .map_err(|e| anyhow!("invalid parquet compression: {e}"))?,
    );
    df.write_parquet(
        path_to_str(out_path)?,
        DataFrameWriteOptions::new().with_single_file_output(true),
        Some(opts),
    )
        .await?;
    Ok(())
}

pub async fn prepare_feature_cache(
    data_dir: &Path,
    cache_dir: &Path,
    output_dir: &Path,
    ticks_per_train_match: usize,
    death_smooth: f32,
) -> Result<()> {
    if death_smooth <= 0.0 {
        bail!("death_smooth must be positive");
    }

    // Verify input directory has at least one .parquet file
    let parquet_count = fs::read_dir(data_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("parquet"))
        .count();
    if parquet_count == 0 {
        bail!("No .parquet files found in {}", data_dir.display());
    }

    if cache_dir.exists() {
        fs::remove_dir_all(cache_dir)?;
    }
    fs::create_dir_all(cache_dir)?;
    fs::create_dir_all(output_dir)?;

    let start = Instant::now();
    let ds = format!("{:.6}", death_smooth as f64);
    println!(
        "[0.0s] prepping {parquet_count} parquet file(s) from {} (death_smooth={death_smooth})...",
        data_dir.display()
    );

    let base_path = cache_dir.join("_base_features.parquet");
    let hero_stats_path = output_dir.join("hero_zstats.parquet");
    let global_stats_path = output_dir.join("global_zstats.parquet");

    // Scope SessionContext so all file handles close before removing _base_features.parquet on Windows
    {
        let ctx = SessionContext::new();
        ctx.register_parquet("raw_ticks", path_to_str(data_dir)?, ParquetReadOptions::default())
            .await?;

        // 1. Dedup, compute per-player flow rates, per-death survivability, self ratios, and deterministic 80/5/5/10 splits
        let w = "PARTITION BY match_id, team, player_slot ORDER BY stat_time_stamp_s";
        let base_sql = format!(
            r#"
            WITH dedup AS (
                SELECT
                    match_id,
                    team,
                    player_slot,
                    stat_time_stamp_s,
                    ANY_VALUE(hero_id) AS hero_id,
                    ANY_VALUE(winning_team) AS winning_team,
                    CAST(MAX(COALESCE(boss_damage, 0)) AS DOUBLE) AS boss_dmg,
                    CAST(MAX(COALESCE(neutral_damage, 0)) AS DOUBLE) AS neutral_dmg,
                    CAST(MAX(COALESCE(creep_damage, 0)) AS DOUBLE) AS creep_dmg,
                    CAST(MAX(COALESCE(player_damage, 0)) AS DOUBLE) AS player_dmg,
                    CAST(MAX(COALESCE(player_damage_taken, 0)) AS DOUBLE) AS dmg_taken,
                    CAST(MAX(COALESCE(player_deaths, 0)) AS DOUBLE) AS deaths,
                    CAST(MAX(COALESCE(damage_mitigated, 0)) AS DOUBLE) AS mitigated,
                    CAST(MAX(COALESCE(self_healing, 0)) AS DOUBLE) AS self_heal,
                    CAST(MAX(COALESCE(teammate_healing, 0)) AS DOUBLE) AS mate_heal,
                    CAST(MAX(COALESCE(teammate_barriering, 0)) AS DOUBLE) AS mate_barrier,
                    CAST(MAX(COALESCE(player_barriering, 0)) AS DOUBLE) AS self_barrier,
                    CAST(MAX(COALESCE(player_denies, 0)) AS DOUBLE) AS denies
                FROM raw_ticks
                WHERE match_id IS NOT NULL
                  AND hero_id IS NOT NULL
                  AND team IN ('Team0', 'Team1')
                  AND winning_team IN ('Team0', 'Team1')
                  AND stat_time_stamp_s IS NOT NULL
                GROUP BY match_id, team, player_slot, stat_time_stamp_s
            ),
            with_flow AS (
                SELECT
                    match_id,
                    team,
                    player_slot,
                    hero_id,
                    winning_team,
                    stat_time_stamp_s,
                    GREATEST(
                        60.0,
                        CAST(stat_time_stamp_s - COALESCE(LAG(stat_time_stamp_s) OVER ({w}), 0) AS DOUBLE)
                    ) / 60.0 AS dt_min,
                    boss_dmg, neutral_dmg, creep_dmg, player_dmg, dmg_taken, deaths,
                    mitigated, self_heal, mate_heal, mate_barrier, self_barrier, denies,
                    GREATEST(0.0, boss_dmg - COALESCE(LAG(boss_dmg) OVER ({w}), 0.0)) AS d_boss_dmg,
                    GREATEST(0.0, neutral_dmg - COALESCE(LAG(neutral_dmg) OVER ({w}), 0.0)) AS d_neutral_dmg,
                    GREATEST(0.0, creep_dmg - COALESCE(LAG(creep_dmg) OVER ({w}), 0.0)) AS d_creep_dmg,
                    GREATEST(0.0, player_dmg - COALESCE(LAG(player_dmg) OVER ({w}), 0.0)) AS d_player_dmg,
                    GREATEST(0.0, dmg_taken - COALESCE(LAG(dmg_taken) OVER ({w}), 0.0)) AS d_dmg_taken,
                    GREATEST(0.0, deaths - COALESCE(LAG(deaths) OVER ({w}), 0.0)) AS d_deaths,
                    GREATEST(0.0, mitigated - COALESCE(LAG(mitigated) OVER ({w}), 0.0)) AS d_mitigated,
                    GREATEST(0.0, self_heal - COALESCE(LAG(self_heal) OVER ({w}), 0.0)) AS d_self_heal,
                    GREATEST(0.0, self_barrier - COALESCE(LAG(self_barrier) OVER ({w}), 0.0)) AS d_self_barrier
                FROM dedup
            ),
            non_final AS (
                SELECT
                    *,
                    COUNT(*) OVER (PARTITION BY match_id, stat_time_stamp_s, team) AS team_n,
                    COUNT(*) OVER (PARTITION BY match_id, stat_time_stamp_s) AS lobby_n
                FROM with_flow
                WHERE stat_time_stamp_s > 0
            )
            SELECT
                match_id,
                hero_id,
                stat_time_stamp_s,
                CAST(ROUND(CAST(stat_time_stamp_s AS DOUBLE) / 60.0) AS INT) AS ts_min,
                CAST(CAST(stat_time_stamp_s AS DOUBLE) / 60.0 AS FLOAT) AS elapsed_min,
                CAST(CASE
                    WHEN md5(CAST(match_id AS VARCHAR)) < 'cccc' THEN 0
                    WHEN md5(CAST(match_id AS VARCHAR)) < 'd999' THEN 1
                    WHEN md5(CAST(match_id AS VARCHAR)) < 'e666' THEN 2
                    ELSE 3
                END AS TINYINT) AS split_id,
                CAST(CASE WHEN team = 'Team0' THEN 1 ELSE 0 END AS TINYINT) AS is_team0,
                CAST(CASE WHEN team = winning_team THEN 1 ELSE 0 END AS TINYINT) AS player_won,
                CAST(boss_dmg AS FLOAT) AS boss_dmg,
                CAST(neutral_dmg AS FLOAT) AS neutral_dmg,
                CAST(creep_dmg AS FLOAT) AS creep_dmg,
                CAST(player_dmg AS FLOAT) AS player_dmg,
                CAST(dmg_taken AS FLOAT) AS dmg_taken,
                CAST(mitigated / (deaths + {ds}) AS FLOAT) AS mitigated_per_death,
                CAST(self_heal / (deaths + {ds}) AS FLOAT) AS self_heal_per_death,
                CAST(mate_heal AS FLOAT) AS mate_heal,
                CAST(mate_barrier AS FLOAT) AS mate_barrier,
                CAST(self_barrier / (deaths + {ds}) AS FLOAT) AS self_barrier_per_death,
                CAST(denies AS FLOAT) AS denies,
                CAST(d_boss_dmg / dt_min AS FLOAT) AS boss_dmg_rate,
                CAST(d_neutral_dmg / dt_min AS FLOAT) AS neutral_dmg_rate,
                CAST(d_creep_dmg / dt_min AS FLOAT) AS creep_dmg_rate,
                CAST(d_player_dmg / dt_min AS FLOAT) AS player_dmg_rate,
                CAST(d_dmg_taken / dt_min AS FLOAT) AS dmg_taken_rate,
                CAST((d_mitigated / dt_min) / (d_deaths + {ds}) AS FLOAT) AS mitigated_per_death_rate,
                CAST((d_self_heal / dt_min) / (d_deaths + {ds}) AS FLOAT) AS self_heal_per_death_rate,
                CAST((d_self_barrier / dt_min) / (d_deaths + {ds}) AS FLOAT) AS self_barrier_per_death_rate,
                CAST(boss_dmg / (player_dmg + boss_dmg + creep_dmg + neutral_dmg + 1.0) AS FLOAT) AS boss_dmg_mix,
                CAST(player_dmg / (player_dmg + boss_dmg + creep_dmg + neutral_dmg + 1.0) AS FLOAT) AS player_dmg_mix,
                CAST(creep_dmg / (player_dmg + boss_dmg + creep_dmg + neutral_dmg + 1.0) AS FLOAT) AS creep_dmg_mix,
                CAST(neutral_dmg / (player_dmg + boss_dmg + creep_dmg + neutral_dmg + 1.0) AS FLOAT) AS neutral_dmg_mix,
                CAST(d_boss_dmg / (d_player_dmg + d_boss_dmg + d_creep_dmg + d_neutral_dmg + 1.0) AS FLOAT) AS d_boss_dmg_mix,
                CAST(d_player_dmg / (d_player_dmg + d_boss_dmg + d_creep_dmg + d_neutral_dmg + 1.0) AS FLOAT) AS d_player_dmg_mix,
                CAST(d_creep_dmg / (d_player_dmg + d_boss_dmg + d_creep_dmg + d_neutral_dmg + 1.0) AS FLOAT) AS d_creep_dmg_mix,
                CAST(d_neutral_dmg / (d_player_dmg + d_boss_dmg + d_creep_dmg + d_neutral_dmg + 1.0) AS FLOAT) AS d_neutral_dmg_mix,
                CAST(player_dmg / ((dmg_taken + 1.0) * (deaths + {ds})) AS FLOAT) AS dmg_trade_ratio,
                CAST(d_player_dmg / ((d_dmg_taken + 1.0) * (d_deaths + {ds})) AS FLOAT) AS d_dmg_trade_ratio,
                CAST((self_heal + mate_heal + mate_barrier + self_barrier) / (dmg_taken + 1.0) AS FLOAT) AS sustain_ratio,
                CAST(mitigated / (dmg_taken + mitigated + 1.0) AS FLOAT) AS mitigation_share
            FROM non_final
            WHERE team_n = 6 AND lobby_n = 12
            "#
        );

        run_sql_to_parquet(&ctx, &base_sql, &base_path).await?;
        println!(
            "[{}] base features materialized",
            format_elapsed(start.elapsed().as_secs_f64())
        );

        ctx.register_parquet(
            "base_features",
            path_to_str(&base_path)?,
            ParquetReadOptions::default(),
        )
            .await?;

        // 2. Fit hero_zstats and global_zstats strictly on split_id = 0 (train)
        let mean_aggs = Z_BASE_COLS
            .iter()
            .map(|c| format!("CAST(AVG({c}) AS FLOAT) AS {c}__m"))
            .collect::<Vec<_>>()
            .join(", ");
        let std_aggs = Z_BASE_COLS
            .iter()
            .map(|c| format!("CAST(GREATEST(COALESCE(STDDEV_SAMP({c}), 1.0), 1e-6) AS FLOAT) AS {c}__s"))
            .collect::<Vec<_>>()
            .join(", ");

        let hero_zstats_sql = format!(
            "SELECT hero_id, ts_min, CAST(COUNT(*) AS BIGINT) AS n_obs, {mean_aggs}, {std_aggs} \
             FROM base_features WHERE split_id = 0 GROUP BY hero_id, ts_min"
        );
        let global_zstats_sql = format!(
            "SELECT ts_min, CAST(COUNT(*) AS BIGINT) AS n_obs, {mean_aggs}, {std_aggs} \
             FROM base_features WHERE split_id = 0 GROUP BY ts_min"
        );

        run_sql_to_parquet(&ctx, &hero_zstats_sql, &hero_stats_path).await?;
        run_sql_to_parquet(&ctx, &global_zstats_sql, &global_stats_path).await?;

        ctx.register_parquet(
            "hero_zstats",
            path_to_str(&hero_stats_path)?,
            ParquetReadOptions::default(),
        )
            .await?;
        ctx.register_parquet(
            "global_zstats",
            path_to_str(&global_stats_path)?,
            ParquetReadOptions::default(),
        )
            .await?;

        // 3. Export 4 splits with z-scores (hero fallback -> global when n_obs < 30, clipped to [-6, 6])
        let zscore_select_sql = Z_BASE_COLS
            .iter()
            .map(|c| {
                format!(
                    "CAST(LEAST(6.0, GREATEST(-6.0, \
                        (CAST(b.{c} AS DOUBLE) - COALESCE(CASE WHEN h.n_obs >= 30 THEN CAST(h.{c}__m AS DOUBLE) END, CAST(g.{c}__m AS DOUBLE), 0.0)) \
                        / GREATEST(COALESCE(CASE WHEN h.n_obs >= 30 THEN CAST(h.{c}__s AS DOUBLE) END, CAST(g.{c}__s AS DOUBLE), 1.0), 1e-6) \
                    )) AS FLOAT) AS {c}_z"
                )
            })
            .collect::<Vec<_>>()
            .join(",\n");

        let ratio_select_sql = SELF_RATIO_COLS
            .iter()
            .map(|c| format!("b.{c}"))
            .collect::<Vec<_>>()
            .join(", ");

        let splits = [
            (0u8, "train.parquet", ticks_per_train_match),
            (1u8, "early_stop.parquet", ticks_per_train_match),
            (2u8, "calibration.parquet", 0usize),
            (3u8, "test.parquet", 0usize),
        ];

        for (split_id, filename, max_ticks) in splits {
            let source_cte = if max_ticks > 0 {
                format!(
                    r#"
                    WITH distinct_ticks AS (
                        SELECT DISTINCT match_id, stat_time_stamp_s
                        FROM base_features
                        WHERE split_id = {split_id}
                    ),
                    ranked_ticks AS (
                        SELECT
                            match_id,
                            stat_time_stamp_s,
                            ROW_NUMBER() OVER (
                                PARTITION BY match_id
                                ORDER BY md5(CONCAT(CAST(match_id AS VARCHAR), ':', CAST(stat_time_stamp_s AS VARCHAR)))
                            ) AS rn
                        FROM distinct_ticks
                    ),
                    chosen_ticks AS (
                        SELECT match_id, stat_time_stamp_s
                        FROM ranked_ticks
                        WHERE rn <= {max_ticks}
                    ),
                    src AS (
                        SELECT b.*
                        FROM base_features b
                        INNER JOIN chosen_ticks ct
                            ON b.match_id = ct.match_id
                           AND b.stat_time_stamp_s = ct.stat_time_stamp_s
                        WHERE b.split_id = {split_id}
                    )
                    "#
                )
            } else {
                format!(
                    "WITH src AS (SELECT * FROM base_features WHERE split_id = {split_id})"
                )
            };

            let export_sql = format!(
                r#"
                {source_cte}
                SELECT
                    b.match_id,
                    b.stat_time_stamp_s,
                    b.is_team0,
                    b.player_won,
                    b.elapsed_min,
                    {zscore_select_sql},
                    {ratio_select_sql}
                FROM src b
                LEFT JOIN hero_zstats h
                    ON b.hero_id = h.hero_id AND b.ts_min = h.ts_min
                LEFT JOIN global_zstats g
                    ON b.ts_min = g.ts_min
                "#
            );

            run_sql_to_parquet(&ctx, &export_sql, &cache_dir.join(filename)).await?;
        }
    }

    let _ = fs::remove_file(&base_path);
    println!(
        "[{}] feature cache ready in {}",
        format_elapsed(start.elapsed().as_secs_f64()),
        cache_dir.display()
    );
    Ok(())
}

/// Prints row counts, match counts, column counts, and win-rate balance for Step 1 verification
#[allow(dead_code)]
pub async fn print_cache_summary(cache_dir: &Path, output_dir: &Path) -> Result<()> {
    println!("\nFeature Cache Verification:");
    for filename in [
        "train.parquet",
        "early_stop.parquet",
        "calibration.parquet",
        "test.parquet",
    ] {
        let path = cache_dir.join(filename);
        let ctx = SessionContext::new();
        ctx.register_parquet("s", path_to_str(&path)?, ParquetReadOptions::default())
            .await?;
        let n_cols = ctx.table("s").await?.schema().fields().len();
        let batches = ctx
            .sql(
                "SELECT
                    CAST(COUNT(*) AS BIGINT) AS n_rows,
                    CAST(COUNT(DISTINCT match_id) AS BIGINT) AS n_matches,
                    CAST(AVG(CAST(player_won AS DOUBLE)) AS DOUBLE) AS win_rate
                 FROM s",
            )
            .await?
            .collect()
            .await?;

        let b = &batches[0];
        let n_rows = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap().value(0);
        let n_matches = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap().value(0);
        let win_rate = b.column(2).as_any().downcast_ref::<Float64Array>().unwrap().value(0);
        println!(
            "  {filename:<20} | cols={n_cols} | rows={n_rows:>9} | matches={n_matches:>6} | player_won={win_rate:.4}"
        );
    }

    for filename in ["hero_zstats.parquet", "global_zstats.parquet"] {
        let path = output_dir.join(filename);
        let ctx = SessionContext::new();
        ctx.register_parquet("z", path_to_str(&path)?, ParquetReadOptions::default())
            .await?;
        let batches = ctx
            .sql("SELECT CAST(COUNT(*) AS BIGINT) AS n FROM z")
            .await?
            .collect()
            .await?;
        let n_rows = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0);
        println!("  {filename:<20} | buckets={n_rows}");
    }
    Ok(())
}