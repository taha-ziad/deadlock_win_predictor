use anyhow::{anyhow, bail, Result};
use datafusion::arrow::array::{Float64Array, Int64Array};
use datafusion::config::TableParquetOptions;
use datafusion::dataframe::DataFrameWriteOptions;
use datafusion::datasource::file_format::FileFormatFactory;
use datafusion::datasource::listing::{
    ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl,
};
use datafusion::execution::memory_pool::FairSpillPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::prelude::*;
use indicatif::{ProgressBar, ProgressStyle};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use vortex_datafusion::VortexFormatFactory;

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

/// SessionContext with Vortex registered alongside default DataFusion formats (Parquet/CSV/JSON)
pub fn vortex_context() -> Result<SessionContext> {
    let mut state = SessionStateBuilder::new_with_default_features().build();
    state.register_file_format(Arc::new(VortexFormatFactory::new()), true)?;
    Ok(SessionContext::new_with_state(state))
}

/// SessionContext with Vortex + a bounded FairSpillPool for large multi-million-row runs
pub fn vortex_context_with_spill(spill_dir: &Path, memory_bytes: usize) -> Result<SessionContext> {
    fs::create_dir_all(spill_dir)?;
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(FairSpillPool::new(memory_bytes)))
        .with_temp_file_path(spill_dir)
        .build_arc()?;
    let mut state = SessionStateBuilder::new_with_default_features()
        .with_runtime_env(runtime)
        .build();
    state.register_file_format(Arc::new(VortexFormatFactory::new()), true)?;
    Ok(SessionContext::new_with_state(state))
}

/// Registers a single .vortex file or a directory of .vortex files (falls back to Parquet if .parquet)
pub async fn register_vortex(ctx: &SessionContext, table_name: &str, path: &Path) -> Result<()> {
    let is_parquet = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("parquet"))
        .unwrap_or(false);

    let normalized = path_to_str(path)?.replace('\\', "/");
    if is_parquet {
        ctx.register_parquet(table_name, &normalized, ParquetReadOptions::default())
            .await?;
    } else {
        let format = FileFormatFactory::default(&VortexFormatFactory::new());
        let table_url = ListingTableUrl::parse(&normalized)?;
        let config = ListingTableConfig::new(table_url)
            .with_listing_options(ListingOptions::new(format))
            .infer_schema(&ctx.state())
            .await?;
        let table = Arc::new(ListingTable::try_new(config)?);
        ctx.register_table(table_name, table)?;
    }
    Ok(())
}

/// Writes a SQL query result to a single .vortex file via DataFusion COPY
pub async fn run_sql_to_vortex(ctx: &SessionContext, sql: &str, out_path: &Path) -> Result<()> {
    if out_path.exists() {
        let _ = fs::remove_file(out_path);
    }
    let out_str = path_to_str(out_path)?
        .replace('\\', "/")
        .replace('\'', "''");
    let copy_sql = format!("COPY ({sql}) TO '{out_str}' STORED AS VORTEX");
    ctx.sql(&copy_sql).await?.collect().await?;
    Ok(())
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

    let mut shard_paths: Vec<PathBuf> = fs::read_dir(data_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("vortex"))
        .collect();
    shard_paths.sort();

    if shard_paths.is_empty() {
        bail!("No .vortex files found in {}", data_dir.display());
    }

    if cache_dir.exists() {
        fs::remove_dir_all(cache_dir)?;
    }
    fs::create_dir_all(cache_dir)?;
    fs::create_dir_all(output_dir)?;

    let start = Instant::now();
    let ds = format!("{:.6}", death_smooth as f64);
    println!(
        "[0.0s] prepping {} vortex shard(s) from {} (death_smooth={death_smooth})...",
        shard_paths.len(),
        data_dir.display()
    );

    let spill_dir = cache_dir.join("_df_spill");
    let base_shards_dir = cache_dir.join("_base_shards");
    fs::create_dir_all(&base_shards_dir)?;

    let hero_stats_path = output_dir.join("hero_zstats.parquet");
    let global_stats_path = output_dir.join("global_zstats.parquet");

    // 1. Compute flow rates, ratios, deterministic splits, and per-match tick sampling shard-by-shard
    let w = "PARTITION BY match_id, team, player_slot ORDER BY stat_time_stamp_s";
    let keep_expr = if ticks_per_train_match > 0 {
        format!("r.tick_rn <= {ticks_per_train_match}")
    } else {
        "TRUE".to_string()
    };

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
            FROM raw_shard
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
        ),
        computed AS (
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
        ),
        distinct_ticks AS (
            SELECT DISTINCT match_id, stat_time_stamp_s
            FROM computed
        ),
        ranked_ticks AS (
            SELECT
                match_id,
                stat_time_stamp_s,
                ROW_NUMBER() OVER (
                    PARTITION BY match_id
                    ORDER BY md5(CONCAT(CAST(match_id AS VARCHAR), ':', CAST(stat_time_stamp_s AS VARCHAR)))
                ) AS tick_rn
            FROM distinct_ticks
        )
        SELECT
            c.*,
            CAST(CASE WHEN {keep_expr} THEN 1 ELSE 0 END AS TINYINT) AS in_sampled_ticks
        FROM computed c
        INNER JOIN ranked_ticks r
            ON c.match_id = r.match_id
           AND c.stat_time_stamp_s = r.stat_time_stamp_s
        "#
    );

    let pb = ProgressBar::new(shard_paths.len() as u64);
    pb.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} [{elapsed_precise}] [{bar:30.cyan/blue}] {pos}/{len} base shards",
        )?
            .progress_chars("#>-"),
    );

    for (idx, shard_path) in shard_paths.iter().enumerate() {
        let shard_out = base_shards_dir.join(format!("base_{idx:04}.vortex"));
        let ctx = vortex_context()?;
        register_vortex(&ctx, "raw_shard", shard_path).await?;
        run_sql_to_vortex(&ctx, &base_sql, &shard_out).await?;
        pb.inc(1);
    }
    pb.finish_and_clear();
    println!(
        "[{}] base features materialized across {} shards",
        format_elapsed(start.elapsed().as_secs_f64()),
        shard_paths.len()
    );

    // 2. Streaming zstats aggregation + streaming 4-split export (no global sorts/spills)
    {
        let ctx = vortex_context_with_spill(&spill_dir, 16 * 1024 * 1024 * 1024)?;
        register_vortex(&ctx, "base_features", &base_shards_dir).await?;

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
        println!(
            "[{}] hero/global zstats computed",
            format_elapsed(start.elapsed().as_secs_f64())
        );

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
            (0u8, "train.vortex", ticks_per_train_match > 0),
            (1u8, "early_stop.vortex", ticks_per_train_match > 0),
            (2u8, "calibration.vortex", false),
            (3u8, "test.vortex", false),
        ];

        for (split_id, filename, use_sampled_ticks) in splits {
            let tick_filter = if use_sampled_ticks {
                "AND b.in_sampled_ticks = 1"
            } else {
                ""
            };

            let export_sql = format!(
                r#"
                SELECT
                    b.match_id,
                    b.stat_time_stamp_s,
                    b.is_team0,
                    b.player_won,
                    b.elapsed_min,
                    {zscore_select_sql},
                    {ratio_select_sql}
                FROM base_features b
                LEFT JOIN hero_zstats h
                    ON b.hero_id = h.hero_id AND b.ts_min = h.ts_min
                LEFT JOIN global_zstats g
                    ON b.ts_min = g.ts_min
                WHERE b.split_id = {split_id} {tick_filter}
                "#
            );

            run_sql_to_vortex(&ctx, &export_sql, &cache_dir.join(filename)).await?;
            println!(
                "[{}] exported {filename}",
                format_elapsed(start.elapsed().as_secs_f64())
            );
        }
    }

    let _ = fs::remove_dir_all(&base_shards_dir);
    let _ = fs::remove_dir_all(&spill_dir);
    println!(
        "[{}] feature cache ready in {}",
        format_elapsed(start.elapsed().as_secs_f64()),
        cache_dir.display()
    );
    Ok(())
}

#[allow(dead_code)]
pub async fn print_cache_summary(cache_dir: &Path, output_dir: &Path) -> Result<()> {
    println!("\nFeature Cache Verification:");
    for filename in [
        "train.vortex",
        "early_stop.vortex",
        "calibration.vortex",
        "test.vortex",
    ] {
        let path = cache_dir.join(filename);
        let ctx = vortex_context()?;
        register_vortex(&ctx, "s", &path).await?;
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
            .as_any().downcast_ref::<Int64Array>()
            .unwrap()
            .value(0);
        println!("  {filename:<20} | buckets={n_rows}");
    }
    Ok(())
}