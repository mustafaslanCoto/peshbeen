use nalgebra::DMatrix;
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
};
use pyo3::prelude::*;

use crate::linalg::{logsumexp_slice, solve_spd_or_lstsq};

const LOG_2PI: f64 = 1.8378770664093453; // ln(2 * pi)

struct EStepOut {
    loglik: f64,
    log_forward: Array2<f64>,
    log_backward: Array2<f64>,
    gamma: Array2<f64>,
    numer: Array2<f64>,
    fitted: Array2<f64>,
}

fn e_step_core(
    x: &ArrayView2<f64>,
    y: &ArrayView1<f64>,
    coeffs: &Array2<f64>,
    stds: &Array1<f64>,
    pi: &Array1<f64>,
    a: &Array2<f64>,
    collect_xi: bool,
) -> (EStepOut, Option<Array3<f64>>) {
    let t_len = x.nrows();
    let p_len = x.ncols();
    let n_states = coeffs.nrows();

    let mut log_a = Array2::<f64>::zeros((n_states, n_states));
    let mut log_pi = Array1::<f64>::zeros(n_states);
    for i in 0..n_states {
        log_pi[i] = (pi[i] + 1e-300).ln();
        for j in 0..n_states {
            log_a[(i, j)] = (a[(i, j)] + 1e-300).ln();
        }
    }

    // Emissions: logB[s, t] and fitted[s, t]
    let mut log_b = Array2::<f64>::zeros((n_states, t_len));
    let mut fitted = Array2::<f64>::zeros((n_states, t_len));
    for s in 0..n_states {
        let sigma = stds[s].max(1e-12);
        let inv_var = 1.0 / (sigma * sigma);
        let log_norm = -0.5 * LOG_2PI - sigma.ln();
        for t in 0..t_len {
            let mut mu = 0.0_f64;
            for k in 0..p_len {
                mu += x[(t, k)] * coeffs[(s, k)];
            }
            fitted[(s, t)] = mu;
            let diff = y[t] - mu;
            log_b[(s, t)] = log_norm - 0.5 * diff * diff * inv_var;
        }
    }

    // Forward pass
    let mut log_alpha = Array2::<f64>::zeros((n_states, t_len));
    for s in 0..n_states {
        log_alpha[(s, 0)] = log_pi[s] + log_b[(s, 0)];
    }
    let mut tmp = vec![0.0_f64; n_states];
    for t in 1..t_len {
        for j in 0..n_states {
            for i in 0..n_states {
                tmp[i] = log_alpha[(i, t - 1)] + log_a[(i, j)];
            }
            log_alpha[(j, t)] = log_b[(j, t)] + logsumexp_slice(&tmp);
        }
    }
    for i in 0..n_states {
        tmp[i] = log_alpha[(i, t_len - 1)];
    }
    let loglik = logsumexp_slice(&tmp);

    // Backward pass
    let mut log_beta = Array2::<f64>::zeros((n_states, t_len));
    for t in (0..t_len.saturating_sub(1)).rev() {
        for i in 0..n_states {
            for j in 0..n_states {
                tmp[j] = log_a[(i, j)] + log_b[(j, t + 1)] + log_beta[(j, t + 1)];
            }
            log_beta[(i, t)] = logsumexp_slice(&tmp);
        }
    }

    // Gamma
    let mut gamma = Array2::<f64>::zeros((n_states, t_len));
    for t in 0..t_len {
        for s in 0..n_states {
            tmp[s] = log_alpha[(s, t)] + log_beta[(s, t)] - loglik;
        }
        let lse = logsumexp_slice(&tmp);
        for s in 0..n_states {
            gamma[(s, t)] = (tmp[s] - lse).exp();
        }
    }

    // Xi & accumulated numer[i, j] = sum_t xi[i, j, t]
    let mut numer = Array2::<f64>::zeros((n_states, n_states));
    let mut xi_opt = if collect_xi {
        Some(Array3::<f64>::zeros((n_states, n_states, t_len.saturating_sub(1))))
    } else {
        None
    };
    let mut xi_buf = vec![0.0_f64; n_states * n_states];
    for t in 0..t_len.saturating_sub(1) {
        for i in 0..n_states {
            let la = log_alpha[(i, t)];
            for j in 0..n_states {
                xi_buf[i * n_states + j] = la + log_a[(i, j)] + log_b[(j, t + 1)] + log_beta[(j, t + 1)];
            }
        }
        let lse = logsumexp_slice(&xi_buf);
        for i in 0..n_states {
            for j in 0..n_states {
                let val = (xi_buf[i * n_states + j] - lse).exp();
                numer[(i, j)] += val;
                if let Some(ref mut xi_arr) = xi_opt {
                    xi_arr[(i, j, t)] = val;
                }
            }
        }
    }

    (
        EStepOut {
            loglik,
            log_forward: log_alpha,
            log_backward: log_beta,
            gamma,
            numer,
            fitted,
        },
        xi_opt,
    )
}

#[pyfunction]
#[pyo3(signature = (x, y, coeffs_init, stds_init, pi_init, a_init, switching_var, ridge, n_iter, tol, var_floor, w_floor, penalize_intercept = true))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn ms_arr_em_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    coeffs_init: PyReadonlyArray2<'py, f64>,
    stds_init: PyReadonlyArray1<'py, f64>,
    pi_init: PyReadonlyArray1<'py, f64>,
    a_init: PyReadonlyArray2<'py, f64>,
    switching_var: bool,
    ridge: f64,
    n_iter: usize,
    tol: f64,
    var_floor: f64,
    w_floor: f64,
    penalize_intercept: bool,
) -> (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    f64,
    Vec<f64>,
) {
    let x_view = x.as_array();
    let y_view = y.as_array();
    let mut coeffs = coeffs_init.as_array().to_owned();
    let mut stds = stds_init.as_array().to_owned();
    let mut pi = pi_init.as_array().to_owned();
    let mut a = a_init.as_array().to_owned();

    let (
        coeffs_out,
        stds_out,
        pi_out,
        a_out,
        log_forward_out,
        log_backward_out,
        posterior_out,
        fitted_out,
        ll_out,
        ll_hist_out,
    ) = py.allow_threads(|| {
        let t_len = x_view.nrows();
        let p_len = x_view.ncols();
        let n_states = coeffs.nrows();

        let mut prev_ll = f64::NEG_INFINITY;
        let mut log_likelihoods = Vec::with_capacity(n_iter);

        let mut last_log_forward = Array2::<f64>::zeros((n_states, t_len));
        let mut last_log_backward = Array2::<f64>::zeros((n_states, t_len));
        let mut last_posterior = Array2::<f64>::zeros((n_states, t_len));
        let mut last_fitted = Array2::<f64>::zeros((n_states, t_len));
        let mut last_ll = 0.0_f64;

        let mut w_buf = vec![0.0_f64; t_len];
        let mut xtx = DMatrix::<f64>::zeros(p_len, p_len);
        let mut xty = DMatrix::<f64>::zeros(p_len, 1);

        for it in 0..n_iter {
            let (est, _) = e_step_core(&x_view, &y_view, &coeffs, &stds, &pi, &a, false);
            last_ll = est.loglik;
            last_log_forward = est.log_forward;
            last_log_backward = est.log_backward;
            last_posterior = est.gamma;
            last_fitted = est.fitted;

            // M-step: transition matrix A and initial probabilities pi
            for i in 0..n_states {
                let mut denom = 0.0_f64;
                for t in 0..t_len.saturating_sub(1) {
                    denom += last_posterior[(i, t)];
                }
                let mut row_sum = 0.0_f64;
                for j in 0..n_states {
                    let v = (est.numer[(i, j)] / (denom + 1e-12)).max(1e-12);
                    a[(i, j)] = v;
                    row_sum += v;
                }
                for j in 0..n_states {
                    a[(i, j)] /= row_sum;
                }
            }
            let mut pi_sum = 0.0_f64;
            for i in 0..n_states {
                pi_sum += last_posterior[(i, 0)];
            }
            for i in 0..n_states {
                pi[i] = last_posterior[(i, 0)] / pi_sum;
            }

            // M-step: weighted ridge regression and state variances
            let mut total_unnorm_resid = 0.0_f64;
            let mut total_unnorm_weights = 0.0_f64;

            for s in 0..n_states {
                let mut w_sum = 0.0_f64;
                for t in 0..t_len {
                    let w_val = last_posterior[(s, t)] + w_floor;
                    w_buf[t] = w_val;
                    w_sum += w_val;
                }
                for t in 0..t_len {
                    w_buf[t] /= w_sum;
                }

                xtx.fill(0.0);
                xty.fill(0.0);
                for t in 0..t_len {
                    let wt = w_buf[t];
                    let yt = y_view[t];
                    for a_idx in 0..p_len {
                        let xa = x_view[(t, a_idx)];
                        let wxa = wt * xa;
                        xty[(a_idx, 0)] += wxa * yt;
                        for b_idx in a_idx..p_len {
                            xtx[(a_idx, b_idx)] += wxa * x_view[(t, b_idx)];
                        }
                    }
                }
                let start_reg = if penalize_intercept { 0 } else { 1 };
                for a_idx in 0..p_len {
                    if a_idx >= start_reg {
                        xtx[(a_idx, a_idx)] += ridge;
                    }
                    for b_idx in (a_idx + 1)..p_len {
                        xtx[(b_idx, a_idx)] = xtx[(a_idx, b_idx)];
                    }
                }

                let beta_s = solve_spd_or_lstsq(&xtx, &xty);
                for k in 0..p_len {
                    coeffs[(s, k)] = beta_s[(k, 0)];
                }

                let mut w_resid_sum = 0.0_f64;
                for t in 0..t_len {
                    let mut mu = 0.0_f64;
                    for k in 0..p_len {
                        mu += x_view[(t, k)] * coeffs[(s, k)];
                    }
                    let r = y_view[t] - mu;
                    w_resid_sum += w_buf[t] * r * r;
                }

                if switching_var {
                    // Exact EM MLE regime variance (w_buf sums to 1.0)
                    let var_s = w_resid_sum.max(var_floor);
                    stds[s] = var_s.sqrt();
                } else {
                    // Accumulate occupancy-weighted unnormalized squared residuals across regimes
                    total_unnorm_resid += w_sum * w_resid_sum;
                    total_unnorm_weights += w_sum;
                }
            }

            if !switching_var {
                let denom_df = (total_unnorm_weights - (p_len as f64)).max(1.0);
                let pooled_var = (total_unnorm_resid / denom_df).max(var_floor);
                let pooled_std = pooled_var.sqrt();
                for s in 0..n_states {
                    stds[s] = pooled_std;
                }
            }

            log_likelihoods.push(last_ll);
            if it > 10 && (last_ll - prev_ll).abs() < tol {
                break;
            }
            prev_ll = last_ll;
        }

        // Refresh E-step quantities on the final converged M-step parameters so outputs are self-consistent
        if n_iter > 0 {
            let (est, _) = e_step_core(&x_view, &y_view, &coeffs, &stds, &pi, &a, false);
            last_ll = est.loglik;
            last_log_forward = est.log_forward;
            last_log_backward = est.log_backward;
            last_posterior = est.gamma;
            last_fitted = est.fitted;
        }

        (
            coeffs,
            stds,
            pi,
            a,
            last_log_forward,
            last_log_backward,
            last_posterior,
            last_fitted,
            last_ll,
            log_likelihoods,
        )
    });

    (
        coeffs_out.into_pyarray(py),
        stds_out.into_pyarray(py),
        pi_out.into_pyarray(py),
        a_out.into_pyarray(py),
        log_forward_out.into_pyarray(py),
        log_backward_out.into_pyarray(py),
        posterior_out.into_pyarray(py),
        fitted_out.into_pyarray(py),
        ll_out,
        ll_hist_out,
    )
}

#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn ms_arr_e_step_log<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    coeffs: PyReadonlyArray2<'py, f64>,
    stds: PyReadonlyArray1<'py, f64>,
    pi: PyReadonlyArray1<'py, f64>,
    a: PyReadonlyArray2<'py, f64>,
) -> (
    f64,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray2<f64>>,
) {
    let x_view = x.as_array();
    let y_view = y.as_array();
    let coeffs_arr = coeffs.as_array().to_owned();
    let stds_arr = stds.as_array().to_owned();
    let pi_arr = pi.as_array().to_owned();
    let a_arr = a.as_array().to_owned();

    let (est, xi_opt) = py.allow_threads(|| {
        e_step_core(&x_view, &y_view, &coeffs_arr, &stds_arr, &pi_arr, &a_arr, true)
    });

    (
        est.loglik,
        est.log_forward.into_pyarray(py),
        est.log_backward.into_pyarray(py),
        est.gamma.into_pyarray(py),
        xi_opt.unwrap().into_pyarray(py),
        est.fitted.into_pyarray(py),
    )
}

#[pyfunction]
pub fn ms_forecast_forward<'py>(
    py: Python<'py>,
    log_forward_last: PyReadonlyArray1<'py, f64>,
    a: PyReadonlyArray2<'py, f64>,
    h: usize,
) -> Bound<'py, PyArray2<f64>> {
    let lf = log_forward_last.as_array();
    let a_view = a.as_array();
    let n_states = lf.len();

    let probs = py.allow_threads(|| {
        let mut log_a = Array2::<f64>::zeros((n_states, n_states));
        for i in 0..n_states {
            for j in 0..n_states {
                log_a[(i, j)] = (a_view[(i, j)] + 1e-300).ln();
            }
        }
        let mut log_alpha = Array2::<f64>::zeros((n_states, h));
        let mut tmp = vec![0.0_f64; n_states];
        if h > 0 {
            for j in 0..n_states {
                for i in 0..n_states {
                    tmp[i] = lf[i] + log_a[(i, j)];
                }
                log_alpha[(j, 0)] = logsumexp_slice(&tmp);
            }
            for t in 1..h {
                for j in 0..n_states {
                    for i in 0..n_states {
                        tmp[i] = log_alpha[(i, t - 1)] + log_a[(i, j)];
                    }
                    log_alpha[(j, t)] = logsumexp_slice(&tmp);
                }
            }
            for t in 0..h {
                for i in 0..n_states {
                    tmp[i] = log_alpha[(i, t)];
                }
                let lse = logsumexp_slice(&tmp);
                for i in 0..n_states {
                    log_alpha[(i, t)] = (log_alpha[(i, t)] - lse).exp();
                }
            }
        }
        log_alpha
    });

    probs.into_pyarray(py)
}
