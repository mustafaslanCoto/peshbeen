use nalgebra::DMatrix;
use ndarray::{Array1, Array2, Array3, ArrayView2};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3,
};
use pyo3::prelude::*;

use crate::linalg::{logsumexp_slice, solve_spd_or_lstsq, symmetric_eigen_clip};

const LOG_2PI: f64 = 1.8378770664093453;

struct VarEStepOut {
    loglik: f64,
    log_forward: Array2<f64>,
    log_backward: Array2<f64>,
    gamma: Array2<f64>,
    numer: Array2<f64>,
    fitted: Array3<f64>,
}

fn e_step_var_core(
    x: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    coeffs: &Array3<f64>,
    covs: &Array3<f64>,
    pi: &Array1<f64>,
    a: &Array2<f64>,
    collect_xi: bool,
    is_diag: bool,
) -> (VarEStepOut, Option<Array3<f64>>) {
    let t_len = x.nrows();
    let p_len = x.ncols();
    let d_len = y.ncols();
    let n_states = coeffs.shape()[0];

    let mut log_a = Array2::<f64>::zeros((n_states, n_states));
    let mut log_pi = Array1::<f64>::zeros(n_states);
    for i in 0..n_states {
        log_pi[i] = (pi[i] + 1e-300).ln();
        for j in 0..n_states {
            log_a[(i, j)] = (a[(i, j)] + 1e-300).ln();
        }
    }

    let mut log_b = Array2::<f64>::zeros((n_states, t_len));
    let mut fitted = Array3::<f64>::zeros((n_states, t_len, d_len));
    let mut diff_vec = vec![0.0_f64; d_len];
    let mut z_vec = vec![0.0_f64; d_len];
    let mut inv_diag = vec![0.0_f64; d_len];

    for s in 0..n_states {
        if is_diag {
            // O(D) fast path for diagonal covariance
            let mut log_det = 0.0_f64;
            for d in 0..d_len {
                let v = covs[(s, d, d)].max(1e-12);
                log_det += v.ln();
                inv_diag[d] = 1.0 / v;
            }
            let const_term = -0.5 * ((d_len as f64) * LOG_2PI + log_det);
            for t in 0..t_len {
                let mut quad = 0.0_f64;
                for d in 0..d_len {
                    let mut mu = 0.0_f64;
                    for k in 0..p_len {
                        mu += x[(t, k)] * coeffs[(s, k, d)];
                    }
                    fitted[(s, t, d)] = mu;
                    let diff = y[(t, d)] - mu;
                    quad += diff * diff * inv_diag[d];
                }
                log_b[(s, t)] = const_term - 0.5 * quad;
            }
            continue;
        }

        // Factorize covariance once per state using Cholesky (with PSD clip fallback)
        let mut cov_mat = DMatrix::<f64>::zeros(d_len, d_len);
        for i in 0..d_len {
            for j in 0..d_len {
                cov_mat[(i, j)] = covs[(s, i, j)];
            }
        }
        let chol = match cov_mat.clone().cholesky() {
            Some(c) => c,
            None => {
                let clipped = symmetric_eigen_clip(&cov_mat, 1e-12);
                clipped.cholesky().expect("Clipped covariance must be SPD")
            }
        };
        let l_mat = chol.l();
        let mut log_det = 0.0_f64;
        for d in 0..d_len {
            log_det += l_mat[(d, d)].ln();
        }
        log_det *= 2.0;
        let const_term = -0.5 * ((d_len as f64) * LOG_2PI + log_det);

        for t in 0..t_len {
            for d in 0..d_len {
                let mut mu = 0.0_f64;
                for k in 0..p_len {
                    mu += x[(t, k)] * coeffs[(s, k, d)];
                }
                fitted[(s, t, d)] = mu;
                diff_vec[d] = y[(t, d)] - mu;
            }
            // Forward substitution L * z = diff_vec
            let mut quad = 0.0_f64;
            for i in 0..d_len {
                let mut sum = diff_vec[i];
                for j in 0..i {
                    sum -= l_mat[(i, j)] * z_vec[j];
                }
                let zi = sum / l_mat[(i, i)];
                z_vec[i] = zi;
                quad += zi * zi;
            }
            log_b[(s, t)] = const_term - 0.5 * quad;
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

    // Xi & accumulated numer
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
        VarEStepOut {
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
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn ms_var_em_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray2<'py, f64>,
    coeffs_init: PyReadonlyArray3<'py, f64>,
    covs_init: PyReadonlyArray3<'py, f64>,
    pi_init: PyReadonlyArray1<'py, f64>,
    a_init: PyReadonlyArray2<'py, f64>,
    switching_cov: bool,
    cov_type: &str,
    ridge: f64,
    n_iter: usize,
    tol: f64,
    var_floor: f64,
    w_floor: f64,
) -> (
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray3<f64>>,
    f64,
    Vec<f64>,
) {
    let x_view = x.as_array();
    let y_view = y.as_array();
    let mut coeffs = coeffs_init.as_array().to_owned();
    let mut covs = covs_init.as_array().to_owned();
    let mut pi = pi_init.as_array().to_owned();
    let mut a = a_init.as_array().to_owned();
    let is_diag = cov_type == "diag";

    let (
        coeffs_out,
        covs_out,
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
        let d_len = y_view.ncols();
        let n_states = coeffs.shape()[0];

        let mut prev_ll = f64::NEG_INFINITY;
        let mut log_likelihoods = Vec::with_capacity(n_iter);

        let mut last_log_forward = Array2::<f64>::zeros((n_states, t_len));
        let mut last_log_backward = Array2::<f64>::zeros((n_states, t_len));
        let mut last_posterior = Array2::<f64>::zeros((n_states, t_len));
        let mut last_fitted = Array3::<f64>::zeros((n_states, t_len, d_len));
        let mut last_ll = 0.0_f64;

        let mut w_buf = vec![0.0_f64; t_len];
        let mut xtx = DMatrix::<f64>::zeros(p_len, p_len);
        let mut xty = DMatrix::<f64>::zeros(p_len, d_len);
        let mut resid_row = vec![0.0_f64; d_len];
        let mut raw_cov = DMatrix::<f64>::zeros(d_len, d_len);
        let mut state_covs = vec![DMatrix::<f64>::zeros(d_len, d_len); n_states];
        let mut state_w_sums = vec![0.0_f64; n_states];

        for it in 0..n_iter {
            let (est, _) = e_step_var_core(&x_view, &y_view, &coeffs, &covs, &pi, &a, false, is_diag);
            last_ll = est.loglik;
            last_log_forward = est.log_forward;
            last_log_backward = est.log_backward;
            last_posterior = est.gamma;
            last_fitted = est.fitted;

            // M-step: transition matrix A and initial state pi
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

            // M-step: weighted multi-output ridge regression and covariance update
            let mut total_w_sum = 0.0_f64;
            for s in 0..n_states {
                let mut w_sum = 0.0_f64;
                for t in 0..t_len {
                    let w_val = last_posterior[(s, t)] + w_floor;
                    w_buf[t] = w_val;
                    w_sum += w_val;
                }
                state_w_sums[s] = w_sum;
                total_w_sum += w_sum;
                for t in 0..t_len {
                    w_buf[t] /= w_sum;
                }

                xtx.fill(0.0);
                xty.fill(0.0);
                for t in 0..t_len {
                    let wt = w_buf[t];
                    for a_idx in 0..p_len {
                        let wxa = wt * x_view[(t, a_idx)];
                        for d_idx in 0..d_len {
                            xty[(a_idx, d_idx)] += wxa * y_view[(t, d_idx)];
                        }
                        for b_idx in a_idx..p_len {
                            xtx[(a_idx, b_idx)] += wxa * x_view[(t, b_idx)];
                        }
                    }
                }
                for a_idx in 0..p_len {
                    xtx[(a_idx, a_idx)] += ridge;
                    for b_idx in (a_idx + 1)..p_len {
                        xtx[(b_idx, a_idx)] = xtx[(a_idx, b_idx)];
                    }
                }

                let beta_s = solve_spd_or_lstsq(&xtx, &xty);
                for k in 0..p_len {
                    for d_idx in 0..d_len {
                        coeffs[(s, k, d_idx)] = beta_s[(k, d_idx)];
                    }
                }

                raw_cov.fill(0.0);
                if is_diag {
                    // O(T * D) diagonal covariance update (skips O(D^3) eigendecomposition)
                    for t in 0..t_len {
                        let wt = w_buf[t];
                        for d_idx in 0..d_len {
                            let mut mu = 0.0_f64;
                            for k in 0..p_len {
                                mu += x_view[(t, k)] * coeffs[(s, k, d_idx)];
                            }
                            let r = y_view[(t, d_idx)] - mu;
                            raw_cov[(d_idx, d_idx)] += wt * r * r;
                        }
                    }
                    for i in 0..d_len {
                        raw_cov[(i, i)] = raw_cov[(i, i)].max(var_floor);
                    }
                    state_covs[s].copy_from(&raw_cov);
                } else {
                    for t in 0..t_len {
                        let wt = w_buf[t];
                        for d_idx in 0..d_len {
                            let mut mu = 0.0_f64;
                            for k in 0..p_len {
                                mu += x_view[(t, k)] * coeffs[(s, k, d_idx)];
                            }
                            resid_row[d_idx] = y_view[(t, d_idx)] - mu;
                        }
                        for i in 0..d_len {
                            let wri = wt * resid_row[i];
                            for j in i..d_len {
                                raw_cov[(i, j)] += wri * resid_row[j];
                            }
                        }
                    }
                    for i in 0..d_len {
                        for j in (i + 1)..d_len {
                            raw_cov[(j, i)] = raw_cov[(i, j)];
                        }
                    }
                    state_covs[s] = symmetric_eigen_clip(&raw_cov, var_floor);
                }
            }

            if !switching_cov {
                // Occupancy-weighted pooled MLE covariance across regimes
                let mut mean_cov = DMatrix::<f64>::zeros(d_len, d_len);
                let inv_tot = 1.0 / total_w_sum.max(1e-12);
                for s in 0..n_states {
                    let frac = state_w_sums[s] * inv_tot;
                    mean_cov += &state_covs[s] * frac;
                }
                for s in 0..n_states {
                    for i in 0..d_len {
                        for j in 0..d_len {
                            covs[(s, i, j)] = if is_diag && i != j { 0.0 } else { mean_cov[(i, j)] };
                        }
                    }
                }
            } else {
                for s in 0..n_states {
                    for i in 0..d_len {
                        for j in 0..d_len {
                            covs[(s, i, j)] = if is_diag && i != j {
                                0.0
                            } else {
                                state_covs[s][(i, j)]
                            };
                        }
                    }
                }
            }

            log_likelihoods.push(last_ll);
            if it > 10 && (last_ll - prev_ll).abs() < tol {
                break;
            }
            prev_ll = last_ll;
        }

        // Refresh E-step quantities on final converged M-step parameters so outputs are self-consistent
        if n_iter > 0 {
            let (est, _) = e_step_var_core(&x_view, &y_view, &coeffs, &covs, &pi, &a, false, is_diag);
            last_ll = est.loglik;
            last_log_forward = est.log_forward;
            last_log_backward = est.log_backward;
            last_posterior = est.gamma;
            last_fitted = est.fitted;
        }

        (
            coeffs,
            covs,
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
        covs_out.into_pyarray(py),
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
pub fn ms_var_e_step_log<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray2<'py, f64>,
    coeffs: PyReadonlyArray3<'py, f64>,
    covs: PyReadonlyArray3<'py, f64>,
    pi: PyReadonlyArray1<'py, f64>,
    a: PyReadonlyArray2<'py, f64>,
) -> (
    f64,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray3<f64>>,
) {
    let x_view = x.as_array();
    let y_view = y.as_array();
    let coeffs_arr = coeffs.as_array().to_owned();
    let covs_arr = covs.as_array().to_owned();
    let pi_arr = pi.as_array().to_owned();
    let a_arr = a.as_array().to_owned();

    let (est, xi_opt) = py.allow_threads(|| {
        e_step_var_core(&x_view, &y_view, &coeffs_arr, &covs_arr, &pi_arr, &a_arr, true, false)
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
