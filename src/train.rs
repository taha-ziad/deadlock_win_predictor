use crate::calibrate;
use crate::metrics;
use crate::features::{self, format_elapsed, SELF_RATIO_COLS, Z_BASE_COLS};
use anyhow::{anyhow, Result};
use datafusion::arrow::array::{Array, Float64Array, Int32Array, Int64Array, Int8Array};
use datafusion::prelude::*;
use forust_ml::metric::Metric;
use forust_ml::objective::ObjectiveType;
use forust_ml::{GradientBooster, Matrix};
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

// Base GBDT hyperparameters (mirrors train_live_win_predictor.py)
const NUM_ITERATIONS: usize = 1500;
const LEARNING_RATE: f32 = 0.04;
const MAX_LEAVES: usize = 63;
const MAX_DEPTH: usize = 12;
const MIN_LEAF_WEIGHT: f32 = 250.0; // ~1000 rows * 0.25 max binary logloss Hessian
const MIN_TEST_MATCHES: usize = 200;
const COLSAMPLE_BYTREE: f32 = 0.8;
const SUBSAMPLE: f32 = 0.8;
const L2_REG: f32 = 5.0;
const EARLY_STOPPING_ROUNDS: usize = 40;
const SEED: u64 = 42;

pub struct ScoredPlayers {
    pub match_ids: Vec<i64>,
    pub timestamps_s: Vec<i32>,
    pub elapsed_mins: Vec<f64>,
    pub is_team0: Vec<u8>,
    pub player_won: Vec<u8>,
    pub margins: Vec<f64>,
}

pub struct ScoredMatches {
    pub match_ids: Vec<i64>,
    pub timestamps_s: Vec<i32>,
    pub elapsed_mins: Vec<f64>,
    pub team0_won: Vec<u8>,
    pub margin_diffs: Vec<f64>,
}

struct SplitArrays {
    /// Column-major feature matrix buffer for forust-ml::Matrix
    col_major_x: Vec<f64>,
    y: Vec<f64>,
    n_rows: usize,
    n_matches: usize,
}

#[derive(Serialize)]
struct Hyperparams {
    learning_rate: f32,
    max_leaves: usize,
    max_depth: usize,
    min_leaf_weight: f32,
    colsample_bytree: f32,
    subsample: f32,
    lambda_l2: f32,
}

#[derive(Serialize)]
struct Metadata {
    model_file: String,
    hero_zstats_file: String,
    global_zstats_file: String,
    team_calibrator_file: String,
    feature_cols: Vec<String>,
    z_base_cols: Vec<String>,
    self_ratio_cols: Vec<String>,
    death_smooth: f32,
    best_iteration: usize,
    ticks_per_train_match: usize,
    train_row_count: usize,
    train_match_count: usize,
    hyperparams: Hyperparams,
}

fn path_to_str(path: &Path) -> Result<&str> {
    path.to_str()
        .ok_or_else(|| anyhow!("non-utf8 path: {}", path.display()))
}

/// Loads a cached parquet split into column-major f64 buffers for forust-ml
async fn load_training_split(parquet_path: &Path, feat_cols: &[String]) -> Result<SplitArrays> {
    let ctx = SessionContext::new();
    ctx.register_parquet("s", path_to_str(parquet_path)?, ParquetReadOptions::default())
        .await?;

    let feat_select = feat_cols
        .iter()
        .map(|c| format!("CAST({c} AS DOUBLE) AS {c}"))
        .collect::<Vec<_>>()
        .join(", ");
    let sql = format!(
        "SELECT CAST(match_id AS BIGINT) AS match_id, CAST(player_won AS DOUBLE) AS player_won, {feat_select} FROM s"
    );
    let batches = ctx.sql(&sql).await?.collect().await?;

    let n_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    let n_cols = feat_cols.len();

    let mut match_ids = HashSet::new();
    let mut y = Vec::with_capacity(n_rows);
    for batch in &batches {
        let mid_arr = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| anyhow!("expected Int64Array for match_id"))?;
        let y_arr = batch
            .column(1)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| anyhow!("expected Float64Array for player_won"))?;
        for i in 0..batch.num_rows() {
            match_ids.insert(mid_arr.value(i));
            y.push(y_arr.value(i));
        }
    }

    // Fill column-major buffer: all rows of col 0, then all rows of col 1, ...
    let mut col_major_x = Vec::with_capacity(n_rows * n_cols);
    for col_idx in 0..n_cols {
        for batch in &batches {
            let arr = batch
                .column(2 + col_idx)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| anyhow!("expected Float64Array for feature {}", feat_cols[col_idx]))?;
            for i in 0..arr.len() {
                col_major_x.push(if arr.is_null(i) { f64::NAN } else { arr.value(i) });
            }
        }
    }

    Ok(SplitArrays {
        col_major_x,
        y,
        n_rows,
        n_matches: match_ids.len(),
    })
}

/// Scores a parquet split RecordBatch-by-RecordBatch to keep peak RAM low
async fn score_parquet_in_batches(
    model: &GradientBooster,
    parquet_path: &Path,
    feat_cols: &[String],
) -> Result<ScoredPlayers> {
    let ctx = SessionContext::new();
    ctx.register_parquet("s", path_to_str(parquet_path)?, ParquetReadOptions::default())
        .await?;

    let feat_select = feat_cols
        .iter()
        .map(|c| format!("CAST({c} AS DOUBLE) AS {c}"))
        .collect::<Vec<_>>()
        .join(", ");
    let sql = format!(
        "SELECT
            CAST(match_id AS BIGINT) AS match_id,
            CAST(stat_time_stamp_s AS INT) AS stat_time_stamp_s,
            CAST(is_team0 AS TINYINT) AS is_team0,
            CAST(player_won AS TINYINT) AS player_won,
            {feat_select}
         FROM s"
    );
    let batches = ctx.sql(&sql).await?.collect().await?;
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    let n_cols = feat_cols.len();

    let mut out = ScoredPlayers {
        match_ids: Vec::with_capacity(total_rows),
        timestamps_s: Vec::with_capacity(total_rows),
        elapsed_mins: Vec::with_capacity(total_rows),
        is_team0: Vec::with_capacity(total_rows),
        player_won: Vec::with_capacity(total_rows),
        margins: Vec::with_capacity(total_rows),
    };

    for batch in &batches {
        let rows = batch.num_rows();
        if rows == 0 {
            continue;
        }

        let mid_arr = batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        let ts_arr = batch.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
        let t0_arr = batch.column(2).as_any().downcast_ref::<Int8Array>().unwrap();
        let won_arr = batch.column(3).as_any().downcast_ref::<Int8Array>().unwrap();
        let emin_arr = batch.column(4).as_any().downcast_ref::<Float64Array>().unwrap();

        let mut batch_x = Vec::with_capacity(rows * n_cols);
        for col_idx in 0..n_cols {
            let arr = batch
                .column(4 + col_idx)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap();
            for i in 0..rows {
                batch_x.push(if arr.is_null(i) { f64::NAN } else { arr.value(i) });
            }
        }

        let x = Matrix::new(&batch_x, rows, n_cols);
        let preds = model.predict(&x, true);

        for i in 0..rows {
            out.match_ids.push(mid_arr.value(i));
            out.timestamps_s.push(ts_arr.value(i));
            out.is_team0.push(t0_arr.value(i) as u8);
            out.player_won.push(won_arr.value(i) as u8);
            out.elapsed_mins.push(emin_arr.value(i));
        }
        out.margins.extend(preds);
    }

    Ok(out)
}

/// Rolls up player margins into match-level (team0_mean_margin - team1_mean_margin) per tick
fn rollup_to_matches(players: &ScoredPlayers) -> ScoredMatches {
    struct Acc {
        elapsed_min: f64,
        t0_sum: f64,
        t0_n: u32,
        t1_sum: f64,
        t1_n: u32,
        t0_won: Option<u8>,
    }

    let mut groups: BTreeMap<(i64, i32), Acc> = BTreeMap::new();
    for i in 0..players.match_ids.len() {
        let key = (players.match_ids[i], players.timestamps_s[i]);
        let entry = groups.entry(key).or_insert(Acc {
            elapsed_min: players.elapsed_mins[i],
            t0_sum: 0.0,
            t0_n: 0,
            t1_sum: 0.0,
            t1_n: 0,
            t0_won: None,
        });
        if players.is_team0[i] == 1 {
            entry.t0_sum += players.margins[i];
            entry.t0_n += 1;
            if entry.t0_won.is_none() {
                entry.t0_won = Some(players.player_won[i]);
            }
        } else {
            entry.t1_sum += players.margins[i];
            entry.t1_n += 1;
        }
    }

    let mut out = ScoredMatches {
        match_ids: Vec::with_capacity(groups.len()),
        timestamps_s: Vec::with_capacity(groups.len()),
        elapsed_mins: Vec::with_capacity(groups.len()),
        team0_won: Vec::with_capacity(groups.len()),
        margin_diffs: Vec::with_capacity(groups.len()),
    };

    for ((mid, ts), acc) in groups {
        if acc.t0_n == 0 || acc.t1_n == 0 {
            continue;
        }
        if let Some(won) = acc.t0_won {
            let diff = (acc.t0_sum / acc.t0_n as f64) - (acc.t1_sum / acc.t1_n as f64);
            out.match_ids.push(mid);
            out.timestamps_s.push(ts);
            out.elapsed_mins.push(acc.elapsed_min);
            out.team0_won.push(won);
            out.margin_diffs.push(diff);
        }
    }

    out
}

pub async fn run(
    data_dir: &Path,
    cache_dir: &Path,
    output_dir: &Path,
    ticks_per_train_match: usize,
    death_smooth: f32,
    rebuild_cache: bool,
) -> Result<()> {
    let script_start = Instant::now();
    fs::create_dir_all(output_dir)?;

    // 1. Build or reuse feature cache
    let required_cache = [
        "train.parquet",
        "early_stop.parquet",
        "calibration.parquet",
        "test.parquet",
    ];
    let missing_cache = required_cache.iter().any(|f| !cache_dir.join(f).exists());
    let missing_zstats = !output_dir.join("hero_zstats.parquet").exists()
        || !output_dir.join("global_zstats.parquet").exists();

    if rebuild_cache || missing_cache || missing_zstats {
        features::prepare_feature_cache(
            data_dir,
            cache_dir,
            output_dir,
            ticks_per_train_match,
            death_smooth,
        )
            .await?;
    } else {
        println!("Using existing cache in {}", cache_dir.display());
    }

    let feat_cols = features::feature_cols();
    let n_features = feat_cols.len();

    // 2. Load train + early_stop splits
    let train_start = Instant::now();
    let train_data = load_training_split(&cache_dir.join("train.parquet"), &feat_cols).await?;
    let eval_data = load_training_split(&cache_dir.join("early_stop.parquet"), &feat_cols).await?;

    let train_row_count = train_data.n_rows;
    let train_match_count = train_data.n_matches;
    println!(
        "[{}] training on {} ticks ({} matches, {} features)...",
        format_elapsed(script_start.elapsed().as_secs_f64()),
        train_row_count,
        train_match_count,
        n_features
    );

    // 3. Train forust-ml GBDT with early stopping, then drop raw training matrices
    let mut model = GradientBooster::default()
        .set_objective_type(ObjectiveType::LogLoss)
        .set_iterations(NUM_ITERATIONS)
        .set_learning_rate(LEARNING_RATE.into())
        .set_max_leaves(MAX_LEAVES)
        .set_max_depth(MAX_DEPTH)
        .set_min_leaf_weight(MIN_LEAF_WEIGHT.into())
        .set_colsample_bytree(COLSAMPLE_BYTREE.into())
        .set_subsample(SUBSAMPLE.into())
        .set_l2(L2_REG.into())
        .set_early_stopping_rounds(Some(EARLY_STOPPING_ROUNDS))
        .set_evaluation_metric(Some(Metric::LogLoss))
        .set_seed(SEED);

    {
        let train_x = Matrix::new(&train_data.col_major_x, train_data.n_rows, n_features);
        let eval_x = Matrix::new(&eval_data.col_major_x, eval_data.n_rows, n_features);
        let eval_w = vec![1.0_f64; eval_data.n_rows];
        model.fit_unweighted(
            &train_x,
            &train_data.y,
            Some(vec![(eval_x, &eval_data.y, &eval_w)]),
        )?;
    }

    drop(train_data);
    drop(eval_data);

    let best_iteration = model.best_iteration.unwrap_or(NUM_ITERATIONS);
    let model_path = output_dir.join("nw_free_player_model.json");
    model.save_booster(path_to_str(&model_path)?)?;
    println!(
        "[{}] trained in {} (best_iter={best_iteration}) -> {}",
        format_elapsed(script_start.elapsed().as_secs_f64()),
        format_elapsed(train_start.elapsed().as_secs_f64()),
        model_path.display()
    );

    // 4. Score calibration split, roll up to matches, fit 3-weight Platt calibrator
    let cal_players =
        score_parquet_in_batches(&model, &cache_dir.join("calibration.parquet"), &feat_cols)
            .await?;
    let cal_matches = rollup_to_matches(&cal_players);
    drop(cal_players);

    let cal_cfg = calibrate::fit_team_calibrator(
        &cal_matches.margin_diffs,
        &cal_matches.elapsed_mins,
        &cal_matches.team0_won,
    );
    let cal_path = output_dir.join("team_calibrator.json");
    fs::write(&cal_path, serde_json::to_string_pretty(&cal_cfg)?)?;
    println!(
        "[{}] calibrator fit on {} match ticks (w0={:.4}, w1={:.4}, w2={:.4}) -> {}",
        format_elapsed(script_start.elapsed().as_secs_f64()),
        cal_cfg.calibration_match_ticks,
        cal_cfg.weights.diff,
        cal_cfg.weights.diff_x_time_linear,
        cal_cfg.weights.diff_x_time_log,
        cal_path.display()
    );
    drop(cal_matches);

    // 5. Save metadata.json for downstream web app / inference
    let metadata = Metadata {
        model_file: "nw_free_player_model.json".into(),
        hero_zstats_file: "hero_zstats.parquet".into(),
        global_zstats_file: "global_zstats.parquet".into(),
        team_calibrator_file: "team_calibrator.json".into(),
        feature_cols: feat_cols.clone(),
        z_base_cols: Z_BASE_COLS.iter().map(|s| (*s).into()).collect(),
        self_ratio_cols: SELF_RATIO_COLS.iter().map(|s| (*s).into()).collect(),
        death_smooth,
        best_iteration,
        ticks_per_train_match,
        train_row_count,
        train_match_count,
        hyperparams: Hyperparams {
            learning_rate: LEARNING_RATE,
            max_leaves: MAX_LEAVES,
            max_depth: MAX_DEPTH,
            min_leaf_weight: MIN_LEAF_WEIGHT,
            colsample_bytree: COLSAMPLE_BYTREE,
            subsample: SUBSAMPLE,
            lambda_l2: L2_REG,
        },
    };
    fs::write(
        output_dir.join("metadata.json"),
        serde_json::to_string_pretty(&metadata)?,
    )?;

    // 6. Score untouched 10% test split and write evaluation tables/CSVs
    let test_players =
        score_parquet_in_batches(&model, &cache_dir.join("test.parquet"), &feat_cols).await?;
    let test_matches = rollup_to_matches(&test_players);
    metrics::evaluate_and_report(
        &test_players,
        &test_matches,
        &cal_cfg,
        output_dir,
        MIN_TEST_MATCHES,
    )?;

    println!(
        "\ndone in {} -> {}",
        format_elapsed(script_start.elapsed().as_secs_f64()),
        output_dir.display()
    );
    Ok(())
}