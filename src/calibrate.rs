use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibratorWeights {
    pub diff: f64,
    pub diff_x_time_linear: f64,
    pub diff_x_time_log: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibratorConfig {
    #[serde(rename = "type")]
    pub kind: String,
    pub formula: String,
    pub weights: CalibratorWeights,
    pub calibration_match_ticks: usize,
}

pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

fn basis(margin_diff: f64, elapsed_min: f64) -> [f64; 3] {
    [
        margin_diff,
        margin_diff * (elapsed_min / 30.0),
        margin_diff * (elapsed_min.ln_1p() / 3.0),
    ]
}

/// Fits 3-parameter no-intercept logistic regression via Newton-Raphson (IRLS)
pub fn fit_team_calibrator(
    margin_diffs: &[f64],
    elapsed_mins: &[f64],
    team0_won: &[u8],
) -> CalibratorConfig {
    let mut w = [1.0_f64, 0.0, 0.0];
    let l2 = 1e-4; // matches C=1e4 in sklearn

    for _ in 0..25 {
        let mut grad = [l2 * w[0], l2 * w[1], l2 * w[2]];
        let mut hess = [[l2, 0.0, 0.0], [0.0, l2, 0.0], [0.0, 0.0, l2]];

        for ((&d, &t), &y) in margin_diffs.iter().zip(elapsed_mins).zip(team0_won) {
            let x = basis(d, t);
            let p = sigmoid(w[0] * x[0] + w[1] * x[1] + w[2] * x[2]);
            let err = p - (y as f64);
            let wt = (p * (1.0 - p)).max(1e-12);

            for i in 0..3 {
                grad[i] += err * x[i];
                for j in 0..3 {
                    hess[i][j] += wt * x[i] * x[j];
                }
            }
        }

        let step = solve_3x3(hess, grad);
        let max_step = step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        for i in 0..3 {
            w[i] -= step[i];
        }
        if max_step < 1e-9 {
            break;
        }
    }

    CalibratorConfig {
        kind: "side_agnostic_time_platt".into(),
        formula: "logit = w0*d + w1*d*(elapsed_min/30) + w2*d*(ln(1+elapsed_min)/3)".into(),
        weights: CalibratorWeights {
            diff: w[0],
            diff_x_time_linear: w[1],
            diff_x_time_log: w[2],
        },
        calibration_match_ticks: margin_diffs.len(),
    }
}

pub fn apply_calibrator(cfg: &CalibratorConfig, margin_diff: f64, elapsed_min: f64) -> f64 {
    let x = basis(margin_diff, elapsed_min);
    let w = &cfg.weights;
    sigmoid(x[0] * w.diff + x[1] * w.diff_x_time_linear + x[2] * w.diff_x_time_log)
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    for i in 0..3 {
        let pivot = a[i][i];
        for j in i..3 { a[i][j] /= pivot; }
        b[i] /= pivot;
        for r in 0..3 {
            if r != i {
                let f = a[r][i];
                for j in i..3 { a[r][j] -= f * a[i][j]; }
                b[r] -= f * b[i];
            }
        }
    }
    b
}