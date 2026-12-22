use crate::calibrate::{apply_calibrator, sigmoid, CalibratorConfig};
use crate::train::{ScoredMatches, ScoredPlayers};
use anyhow::Result;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

/// Exact tie-averaged ROC-AUC (equivalent to sklearn.metrics.roc_auc_score)
pub fn roc_auc(y_true: &[u8], y_prob: &[f64]) -> f64 {
    let mut pairs: Vec<(f64, u8)> = y_prob
        .iter()
        .copied()
        .zip(y_true.iter().copied())
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut n_pos = 0.0_f64;
    let mut n_neg = 0.0_f64;
    let mut rank_sum_pos = 0.0_f64;

    let n = pairs.len();
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && pairs[j].0 == pairs[i].0 {
            j += 1;
        }
        // 1-based average rank across tied scores
        let avg_rank = (i + 1 + j) as f64 * 0.5;
        for &(_, y) in &pairs[i..j] {
            if y == 1 {
                n_pos += 1.0;
                rank_sum_pos += avg_rank;
            } else {
                n_neg += 1.0;
            }
        }
        i = j;
    }

    if n_pos == 0.0 || n_neg == 0.0 {
        return f64::NAN;
    }
    (rank_sum_pos - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg)
}

pub fn log_loss(y_true: &[u8], y_prob: &[f64]) -> f64 {
    if y_true.is_empty() {
        return f64::NAN;
    }
    let sum: f64 = y_true
        .iter()
        .zip(y_prob)
        .map(|(&y, &p)| {
            let pc = p.clamp(1e-15, 1.0 - 1e-15);
            if y == 1 {
                -pc.ln()
            } else {
                -(1.0 - pc).ln()
            }
        })
        .sum();
    sum / (y_true.len() as f64)
}

pub fn brier_score(y_true: &[u8], y_prob: &[f64]) -> f64 {
    if y_true.is_empty() {
        return f64::NAN;
    }
    let sum: f64 = y_true
        .iter()
        .zip(y_prob)
        .map(|(&y, &p)| {
            let diff = p - (y as f64);
            diff * diff
        })
        .sum();
    sum / (y_true.len() as f64)
}

pub fn expected_calibration_error(y_true: &[u8], y_prob: &[f64], num_bins: usize) -> f64 {
    if y_true.is_empty() || num_bins == 0 {
        return f64::NAN;
    }
    let mut counts = vec![0usize; num_bins];
    let mut sum_y = vec![0.0_f64; num_bins];
    let mut sum_p = vec![0.0_f64; num_bins];

    for (&y, &p) in y_true.iter().zip(y_prob) {
        let bin = ((p.clamp(0.0, 1.0) * num_bins as f64).floor() as usize).min(num_bins - 1);
        counts[bin] += 1;
        sum_y[bin] += y as f64;
        sum_p[bin] += p;
    }

    let n = y_true.len() as f64;
    let mut ece = 0.0_f64;
    for b in 0..num_bins {
        if counts[b] == 0 {
            continue;
        }
        let c = counts[b] as f64;
        ece += (c / n) * ((sum_y[b] / c) - (sum_p[b] / c)).abs();
    }
    ece
}

pub fn evaluate_and_report(
    test_players: &ScoredPlayers,
    test_matches: &ScoredMatches,
    cal_cfg: &CalibratorConfig,
    output_dir: &Path,
    min_test_matches: usize,
) -> Result<()> {
    let player_probs: Vec<f64> = test_players
        .margins
        .iter()
        .map(|&m| sigmoid(m).clamp(1e-6, 1.0 - 1e-6))
        .collect();
    let player_labels = &test_players.player_won;

    let match_probs: Vec<f64> = test_matches
        .margin_diffs
        .iter()
        .zip(&test_matches.elapsed_mins)
        .map(|(&d, &t)| apply_calibrator(cal_cfg, d, t).clamp(1e-6, 1.0 - 1e-6))
        .collect();
    let match_labels = &test_matches.team0_won;

    let n_matches = match_probs.len() as f64;
    let mean_conf = match_probs
        .iter()
        .map(|&p| p.max(1.0 - p))
        .sum::<f64>()
        / n_matches;
    let lean_acc = match_probs
        .iter()
        .zip(match_labels)
        .filter(|&(&p, &y)| (p >= 0.5) == (y == 1))
        .count() as f64
        / n_matches;

    // 1. Overall headline metrics
    println!("\nTest Set Summary (10% held-out matches)");
    println!(
        "  player ({} ticks): auc={:.4} | logloss={:.4} | brier={:.4} | ece={:.4}",
        player_labels.len(),
        roc_auc(player_labels, &player_probs),
        log_loss(player_labels, &player_probs),
        brier_score(player_labels, &player_probs),
        expected_calibration_error(player_labels, &player_probs, 10),
    );
    println!(
        "  match  ({} ticks): auc={:.4} | logloss={:.4} | brier={:.4} | ece={:.4} | conf={:.1}% | acc={:.1}%",
        match_labels.len(),
        roc_auc(match_labels, &match_probs),
        log_loss(match_labels, &match_probs),
        brier_score(match_labels, &match_probs),
        expected_calibration_error(match_labels, &match_probs, 10),
        mean_conf * 100.0,
        lean_acc * 100.0,
    );

    // 2. Per-timestamp breakdown + stage_confidence_metrics.csv
    let mut match_by_ts: BTreeMap<i32, (Vec<u8>, Vec<f64>)> = BTreeMap::new();
    for i in 0..test_matches.timestamps_s.len() {
        let entry = match_by_ts.entry(test_matches.timestamps_s[i]).or_default();
        entry.0.push(match_labels[i]);
        entry.1.push(match_probs[i]);
    }

    let mut player_by_ts: BTreeMap<i32, (Vec<u8>, Vec<f64>)> = BTreeMap::new();
    for i in 0..test_players.timestamps_s.len() {
        let entry = player_by_ts.entry(test_players.timestamps_s[i]).or_default();
        entry.0.push(player_labels[i]);
        entry.1.push(player_probs[i]);
    }

    let mut stage_csv = String::from(
        "min,matches,player_auc,match_auc,logloss,brier,ece,mean_confidence_pct,lean_accuracy_pct\n",
    );
    println!("\nPer-Timestamp Metrics");
    println!(
        "  {:>5} | {:>7} | {:>10} | {:>9} | {:>7} | {:>6} | {:>6} | {:>6} | {:>6}",
        "min", "matches", "player_auc", "match_auc", "logloss", "brier", "ece", "conf%", "acc%"
    );

    for (ts_s, (m_y, m_p)) in &match_by_ts {
        if m_y.len() < min_test_matches {
            continue;
        }
        let has_pos = m_y.contains(&1);
        let has_neg = m_y.contains(&0);
        if !has_pos || !has_neg {
            continue;
        }

        let (p_y, p_p) = match player_by_ts.get(ts_s) {
            Some(v) => v,
            None => continue,
        };

        let min_val = (*ts_s as f64) / 60.0;
        let p_auc = roc_auc(p_y, p_p);
        let m_auc = roc_auc(m_y, m_p);
        let ll = log_loss(m_y, m_p);
        let br = brier_score(m_y, m_p);
        let ece = expected_calibration_error(m_y, m_p, 10);
        let conf_pct = (m_p.iter().map(|&p| p.max(1.0 - p)).sum::<f64>() / m_p.len() as f64) * 100.0;
        let acc_pct = (m_p
            .iter()
            .zip(m_y)
            .filter(|&(&p, &y)| (p >= 0.5) == (y == 1))
            .count() as f64
            / m_p.len() as f64)
            * 100.0;

        println!(
            "  {:>5.1} | {:>7} | {:>10.4} | {:>9.4} | {:>7.4} | {:>6.4} | {:>6.4} | {:>5.1}% | {:>5.1}%",
            min_val,
            m_y.len(),
            p_auc,
            m_auc,
            ll,
            br,
            ece,
            conf_pct,
            acc_pct
        );
        writeln!(
            &mut stage_csv,
            "{min_val:.1},{},{p_auc:.4},{m_auc:.4},{ll:.4},{br:.4},{ece:.4},{conf_pct:.1},{acc_pct:.1}",
            m_y.len()
        )?;
    }
    fs::write(output_dir.join("stage_confidence_metrics.csv"), stage_csv)?;

    // 3. Calibration reliability (favored team 5% bins) + calibration_reliability.csv
    let mut rel_csv = String::from("confidence_bin,match_ticks,predicted_pct,actual_win_pct,gap_pct\n");
    println!("\nCalibration Reliability (favored team win rate)");
    println!(
        "  {:>8} | {:>11} | {:>13} | {:>14} | {:>7}",
        "bin", "match_ticks", "predicted_pct", "actual_win_pct", "gap_pct"
    );

    for bin_idx in 0..10 {
        let low = 0.50 + 0.05 * (bin_idx as f64);
        let high = 0.50 + 0.05 * ((bin_idx + 1) as f64);
        let mut count = 0usize;
        let mut sum_pred = 0.0_f64;
        let mut sum_correct = 0.0_f64;

        for (&p, &y) in match_probs.iter().zip(match_labels) {
            let fav = p.max(1.0 - p);
            let in_bin = if bin_idx == 9 {
                fav >= low && fav <= 1.0
            } else {
                fav >= low && fav < high
            };
            if in_bin {
                count += 1;
                sum_pred += fav;
                if (p >= 0.5) == (y == 1) {
                    sum_correct += 1.0;
                }
            }
        }

        if count == 0 {
            continue;
        }
        let bin_label = format!("{}-{}%", (low * 100.0).round() as u32, (high * 100.0).round() as u32);
        let pred_pct = (sum_pred / count as f64) * 100.0;
        let actual_pct = (sum_correct / count as f64) * 100.0;
        let gap_pct = actual_pct - pred_pct;

        println!(
            "  {:>8} | {:>11} | {:>12.2}% | {:>13.2}% | {:>+6.2}%",
            bin_label, count, pred_pct, actual_pct, gap_pct
        );
        writeln!(
            &mut rel_csv,
            "{bin_label},{count},{pred_pct:.2},{actual_pct:.2},{gap_pct:.2}"
        )?;
    }
    fs::write(output_dir.join("calibration_reliability.csv"), rel_csv)?;

    Ok(())
}