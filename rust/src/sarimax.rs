use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use crate::linalg::{pinv_sym, solve_spd_or_lstsq};

const LOG_2PI: f64 = 1.8378770664093453;

#[inline]
fn convolve_1d(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; a.len() + b.len() - 1];
    for (i, &ai) in a.iter().enumerate() {
        for (j, &bj) in b.iter().enumerate() {
            out[i + j] += ai * bj;
        }
    }
    out
}

pub fn expand_arma_polynomials(
    arma: &[f64],
    p: usize,
    q: usize,
    big_p: usize,
    big_q: usize,
    s: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut idx = 0_usize;

    let mut ar_nonseas = Vec::with_capacity(p + 1);
    ar_nonseas.push(1.0);
    for i in 0..p {
        ar_nonseas.push(-arma[idx + i]);
    }
    idx += p;

    let mut ma_nonseas = Vec::with_capacity(q + 1);
    ma_nonseas.push(1.0);
    for j in 0..q {
        ma_nonseas.push(arma[idx + j]);
    }
    idx += q;

    let ar_poly = if big_p > 0 && s > 1 {
        let mut poly_p = vec![0.0_f64; big_p * s + 1];
        poly_p[0] = 1.0;
        for i in 0..big_p {
            poly_p[(i + 1) * s] = -arma[idx + i];
        }
        idx += big_p;
        convolve_1d(&ar_nonseas, &poly_p)
    } else {
        idx += big_p;
        ar_nonseas
    };

    let ma_poly = if big_q > 0 && s > 1 {
        let mut poly_q = vec![0.0_f64; big_q * s + 1];
        poly_q[0] = 1.0;
        for j in 0..big_q {
            poly_q[(j + 1) * s] = arma[idx + j];
        }
        convolve_1d(&ma_nonseas, &poly_q)
    } else {
        ma_nonseas
    };

    (ar_poly, ma_poly)
}

/// Direct Form II Transposed IIR filter matching scipy.signal.lfilter(b, a, x) with a[0] == 1.0.
pub fn iir_filter_1d(b: &[f64], a: &[f64], x: &[f64]) -> Option<Vec<f64>> {
    let n = x.len();
    let nb = b.len();
    let na = a.len();
    let a0 = a[0];
    if a0 == 0.0 || !a0.is_finite() {
        return None;
    }
    let inv_a0 = 1.0 / a0;
    let b0 = b[0] * inv_a0;
    let mut y = vec![0.0_f64; n];

    // Compact non-zero taps for O(nnz * n) seasonal SARIMA filtering (10x-50x faster when s is large).
    let mut b_taps: Vec<(usize, f64)> = Vec::new();
    for j in 1..nb {
        let coeff = b[j] * inv_a0;
        if coeff != 0.0 {
            b_taps.push((j, coeff));
        }
    }
    let mut a_taps: Vec<(usize, f64)> = Vec::new();
    for k in 1..na {
        let coeff = a[k] * inv_a0;
        if coeff != 0.0 {
            a_taps.push((k, coeff));
        }
    }

    if b_taps.is_empty() && a_taps.is_empty() {
        for t in 0..n {
            let val = b0 * x[t];
            if !val.is_finite() || val.abs() > 1e100 {
                return None;
            }
            y[t] = val;
        }
        return Some(y);
    }

    for t in 0..n {
        let mut yt = b0 * x[t];
        for &(j, bj) in &b_taps {
            if t >= j {
                yt += bj * x[t - j];
            }
        }
        for &(k, ak) in &a_taps {
            if t >= k {
                yt -= ak * y[t - k];
            }
        }
        if !yt.is_finite() || yt.abs() > 1e100 {
            return None;
        }
        y[t] = yt;
    }

    Some(y)
}

fn solve_concentrated_gls(
    ar_poly: &[f64],
    ma_poly: &[f64],
    w: &[f64],
    z_cols: &[Vec<f64>],
    burn_in: usize,
) -> Option<(Vec<f64>, Vec<f64>, Option<DMatrix<f64>>, f64)> {
    let w_filt = iir_filter_1d(ar_poly, ma_poly, w)?;
    if burn_in >= w_filt.len() {
        return None;
    }
    let w_eff = &w_filt[burn_in..];
    let n_eff = w_eff.len();
    let k_lin = z_cols.len();

    if k_lin == 0 {
        let css: f64 = w_eff.iter().map(|&v| v * v).sum();
        if !css.is_finite() {
            return None;
        }
        return Some((Vec::new(), w_eff.to_vec(), None, css));
    }

    let mut z_eff = DMatrix::<f64>::zeros(n_eff, k_lin);
    for (col_idx, zc) in z_cols.iter().enumerate() {
        let zc_filt = iir_filter_1d(ar_poly, ma_poly, zc)?;
        for r in 0..n_eff {
            z_eff[(r, col_idx)] = zc_filt[burn_in + r];
        }
    }

    let mut ztz = DMatrix::<f64>::zeros(k_lin, k_lin);
    let mut ztw = DMatrix::<f64>::zeros(k_lin, 1);
    for r in 0..n_eff {
        let wr = w_eff[r];
        for a_i in 0..k_lin {
            let za = z_eff[(r, a_i)];
            ztw[(a_i, 0)] += za * wr;
            for b_i in a_i..k_lin {
                ztz[(a_i, b_i)] += za * z_eff[(r, b_i)];
            }
        }
    }
    for a_i in 0..k_lin {
        for b_i in (a_i + 1)..k_lin {
            ztz[(b_i, a_i)] = ztz[(a_i, b_i)];
        }
    }

    let gamma_mat = solve_spd_or_lstsq(&ztz, &ztw);
    let mut gamma = Vec::with_capacity(k_lin);
    for c in 0..k_lin {
        gamma.push(gamma_mat[(c, 0)]);
    }

    let mut eps_eff = Vec::with_capacity(n_eff);
    let mut css = 0.0_f64;
    for r in 0..n_eff {
        let mut pred = 0.0_f64;
        for c in 0..k_lin {
            pred += z_eff[(r, c)] * gamma[c];
        }
        let e = w_eff[r] - pred;
        eps_eff.push(e);
        css += e * e;
    }

    if !css.is_finite() {
        return None;
    }

    Some((gamma, eps_eff, Some(z_eff), css))
}

fn lbfgs_box_optimize<F>(bounds: &[f64], maxiter: usize, tol: f64, eval_theta: F) -> Vec<f64>
where
    F: Fn(&[f64]) -> f64,
{
    let n = bounds.len();
    if n == 0 {
        return Vec::new();
    }

    let map_u_to_theta = |u: &[f64], theta: &mut [f64]| {
        for i in 0..n {
            theta[i] = bounds[i] * u[i].clamp(-12.0, 12.0).tanh();
        }
    };

    let eval_u = |u: &[f64]| -> f64 {
        let mut theta = vec![0.0_f64; n];
        map_u_to_theta(u, &mut theta);
        eval_theta(&theta)
    };

    let grad_u = |u: &[f64], g: &mut [f64]| {
        let h = 1e-6_f64;
        let mut up = u.to_vec();
        let mut um = u.to_vec();
        for i in 0..n {
            up[i] = u[i] + h;
            um[i] = u[i] - h;
            let fp = eval_u(&up);
            let fm = eval_u(&um);
            up[i] = u[i];
            um[i] = u[i];
            let gi = (fp - fm) / (2.0 * h);
            g[i] = if gi.is_finite() { gi } else { 0.0 };
        }
    };

    let mut u = vec![0.0_f64; n];
    let mut f = eval_u(&u);
    let f0 = f;
    let mut best_u = u.clone();
    let mut best_f = f;

    let mut g = vec![0.0_f64; n];
    grad_u(&u, &mut g);

    let m = 10_usize;
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(m);

    for iter in 0..maxiter {
        let g_inf = g.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if g_inf <= 1e-7 {
            break;
        }

        // L-BFGS two-loop recursion
        let mut q = g.clone();
        let k_hist = s_hist.len();
        let mut alpha_hist = vec![0.0_f64; k_hist];
        for idx in (0..k_hist).rev() {
            let dot_sq: f64 = s_hist[idx].iter().zip(q.iter()).map(|(si, qi)| si * qi).sum();
            let a = rho_hist[idx] * dot_sq;
            alpha_hist[idx] = a;
            for j in 0..n {
                q[j] -= a * y_hist[idx][j];
            }
        }

        let gamma_scale = if k_hist > 0 {
            let sy: f64 = s_hist[k_hist - 1]
                .iter()
                .zip(y_hist[k_hist - 1].iter())
                .map(|(si, yi)| si * yi)
                .sum();
            let yy: f64 = y_hist[k_hist - 1].iter().map(|yi| yi * yi).sum();
            if yy > 1e-16 && sy > 0.0 {
                (sy / yy).clamp(1e-6, 1e6)
            } else {
                1.0
            }
        } else {
            let g_norm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
            if g_norm > 1.0 {
                1.0 / g_norm
            } else {
                1.0
            }
        };

        let mut r: Vec<f64> = q.iter().map(|&qi| gamma_scale * qi).collect();
        for idx in 0..k_hist {
            let dot_yr: f64 = y_hist[idx].iter().zip(r.iter()).map(|(yi, ri)| yi * ri).sum();
            let beta = rho_hist[idx] * dot_yr;
            let diff = alpha_hist[idx] - beta;
            for j in 0..n {
                r[j] += diff * s_hist[idx][j];
            }
        }

        let mut dir: Vec<f64> = r.into_iter().map(|v| -v).collect();
        let mut dg: f64 = dir.iter().zip(g.iter()).map(|(di, gi)| di * gi).sum();
        if !dg.is_finite() || dg >= 0.0 {
            dir = g.iter().map(|&gi| -gi).collect();
            dg = dir.iter().map(|&di| -di * di).sum();
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
        }

        // Clamp step direction to avoid jumping far into flat tanh saturation on one step
        let max_dir = dir.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let mut step = if max_dir > 2.0 { 2.0 / max_dir } else { 1.0 };

        let c1 = 1e-4_f64;
        let mut accepted = false;
        let mut u_new = u.clone();
        let mut f_new = f;

        for _ls in 0..30 {
            for j in 0..n {
                u_new[j] = (u[j] + step * dir[j]).clamp(-12.0, 12.0);
            }
            f_new = eval_u(&u_new);
            if f_new.is_finite() && f_new <= f + c1 * step * dg {
                accepted = true;
                break;
            }
            step *= 0.5;
        }

        if !accepted {
            // Try tiny steepest-descent nudge before giving up
            let g_norm = g.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
            let tiny = 1e-4 / g_norm;
            for j in 0..n {
                u_new[j] = (u[j] - tiny * g[j]).clamp(-12.0, 12.0);
            }
            f_new = eval_u(&u_new);
            if !(f_new.is_finite() && f_new < f) {
                break;
            }
        }

        if f_new < best_f {
            best_f = f_new;
            best_u.copy_from_slice(&u_new);
        }

        let rel_impr = (f - f_new).abs() / f.abs().max(f_new.abs()).max(1.0);
        let mut g_new = vec![0.0_f64; n];
        grad_u(&u_new, &mut g_new);

        let mut s_vec = vec![0.0_f64; n];
        let mut y_vec = vec![0.0_f64; n];
        let mut sy = 0.0_f64;
        for j in 0..n {
            s_vec[j] = u_new[j] - u[j];
            y_vec[j] = g_new[j] - g[j];
            sy += s_vec[j] * y_vec[j];
        }

        if sy > 1e-12 {
            if s_hist.len() == m {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / sy);
        }

        u = u_new;
        f = f_new;
        g = g_new;

        if iter > 2 && rel_impr <= tol {
            break;
        }
    }

    let mut out = vec![0.0_f64; n];
    if best_f <= f0 {
        map_u_to_theta(&best_u, &mut out);
    }
    out
}

pub struct SarimaxFitOutput {
    pub params: Vec<f64>,
    pub residuals: Vec<f64>,
    pub intercept: f64,
    pub beta: Vec<f64>,
    pub sigma2: f64,
    pub llf: f64,
    pub aic: f64,
    pub aicc: f64,
    pub bic: f64,
    pub se: Vec<f64>,
    pub t_stats: Vec<f64>,
    pub p_values: Vec<f64>,
    pub cov_params: Array2<f64>,
    pub ok: bool,
}

#[allow(clippy::too_many_arguments)]
fn sarimax_fit_with_zcols(
    w: &[f64],
    x_diff: Option<&ArrayView2<f64>>,
    z_cols: &[Vec<f64>],
    p: usize,
    q: usize,
    big_p: usize,
    big_q: usize,
    s: usize,
    include_constant: bool,
    maxiter: usize,
    tol: f64,
) -> SarimaxFitOutput {
    let n_obs = w.len();
    let n_exog = x_diff.map_or(0, |x| x.ncols());
    let n_ar_ma = p + q + big_p + big_q;
    let p_star = p + big_p * s;
    let q_star = q + big_q * s;
    let burn_in = p_star.max(q_star);

    let mut bounds = Vec::with_capacity(n_ar_ma);
    for _ in 0..p {
        bounds.push(0.99999);
    }
    for _ in 0..q {
        bounds.push(0.999);
    }
    for _ in 0..big_p {
        bounds.push(0.99999);
    }
    for _ in 0..big_q {
        bounds.push(0.999);
    }

    let arma_opt = if n_ar_ma > 0 {
        lbfgs_box_optimize(&bounds, maxiter, tol, |arma| {
            let (ar_poly, ma_poly) = expand_arma_polynomials(arma, p, q, big_p, big_q, s);
            match solve_concentrated_gls(&ar_poly, &ma_poly, w, z_cols, burn_in) {
                Some((_, _, _, css)) => css,
                None => 1e12,
            }
        })
    } else {
        Vec::new()
    };

    let (ar_poly, ma_poly) = expand_arma_polynomials(&arma_opt, p, q, big_p, big_q, s);
    let gls_res = solve_concentrated_gls(&ar_poly, &ma_poly, w, z_cols, burn_in);
    let (gamma_opt, z_eff_opt) = match gls_res {
        Some((g, _, z, _)) => (g, z),
        None => {
            return SarimaxFitOutput {
                params: Vec::new(),
                residuals: vec![0.0; n_obs],
                intercept: 0.0,
                beta: Vec::new(),
                sigma2: f64::NAN,
                llf: f64::NAN,
                aic: f64::INFINITY,
                aicc: f64::INFINITY,
                bic: f64::INFINITY,
                se: Vec::new(),
                t_stats: Vec::new(),
                p_values: Vec::new(),
                cov_params: Array2::zeros((0, 0)),
                ok: false,
            };
        }
    };

    let mut params = Vec::with_capacity(n_ar_ma + gamma_opt.len());
    params.extend_from_slice(&arma_opt);
    params.extend_from_slice(&gamma_opt);

    let intercept = if include_constant && !gamma_opt.is_empty() {
        gamma_opt[0]
    } else {
        0.0
    };
    let beta_start = if include_constant { 1 } else { 0 };
    let beta = if gamma_opt.len() > beta_start {
        gamma_opt[beta_start..].to_vec()
    } else {
        Vec::new()
    };

    let mut dist_opt = Vec::with_capacity(n_obs);
    if !beta.is_empty() {
        if let Some(xd) = x_diff {
            for r in 0..n_obs {
                let mut xb = 0.0_f64;
                for c in 0..n_exog {
                    xb += xd[(r, c)] * beta[c];
                }
                dist_opt.push(w[r] - xb - intercept);
            }
        }
    } else {
        for &wr in w {
            dist_opt.push(wr - intercept);
        }
    }

    let residuals = iir_filter_1d(&ar_poly, &ma_poly, &dist_opt).unwrap_or_else(|| vec![0.0; n_obs]);
    let eff_eps = if burn_in < residuals.len() {
        &residuals[burn_in..]
    } else {
        &residuals[..]
    };
    let n_eff = eff_eps.len().max(1);
    let sum_sq: f64 = eff_eps.iter().map(|&e| e * e).sum();
    let sigma2 = sum_sq / (n_eff as f64);

    let llf = -0.5 * (n_obs as f64) * (LOG_2PI + sigma2.max(1e-12).ln() + 1.0);
    let k_params = (params.len() + 1) as f64;
    let aic = 2.0 * k_params - 2.0 * llf;
    let bic = k_params * (n_obs.max(1) as f64).ln() - 2.0 * llf;
    let aicc_denom = ((n_obs as f64) - k_params - 1.0).max(1.0);
    let aicc = aic + (2.0 * k_params * (k_params + 1.0)) / aicc_denom;

    let k_est = params.len();
    let (se, t_stats, p_values, cov_params) = if k_est > 0 {
        let len_eff = eff_eps.len();
        let mut j_mat = DMatrix::<f64>::zeros(len_eff, k_est);
        let h_step = 1e-5_f64;
        for i in 0..n_ar_ma {
            let bnd = bounds[i];
            let mut th_p = arma_opt.clone();
            let mut th_m = arma_opt.clone();
            // Keep finite-difference perturbations strictly inside box bounds so IIR remains stable
            let step_p = if arma_opt[i] + h_step < bnd { h_step } else { 0.0 };
            let step_m = if arma_opt[i] - h_step > -bnd { h_step } else { 0.0 };
            th_p[i] += step_p;
            th_m[i] -= step_m;
            let denom = step_p + step_m;
            if denom > 0.0 {
                let (ap_p, mp_p) = expand_arma_polynomials(&th_p, p, q, big_p, big_q, s);
                let (ap_m, mp_m) = expand_arma_polynomials(&th_m, p, q, big_p, big_q, s);
                if let (Some(ep_p), Some(ep_m)) = (
                    iir_filter_1d(&ap_p, &mp_p, &dist_opt),
                    iir_filter_1d(&ap_m, &mp_m, &dist_opt),
                ) {
                    for r in 0..len_eff {
                        j_mat[(r, i)] = (ep_p[burn_in + r] - ep_m[burn_in + r]) / denom;
                    }
                }
            }
        }
        if let Some(ref ze) = z_eff_opt {
            for c in 0..(k_est - n_ar_ma) {
                for r in 0..len_eff {
                    j_mat[(r, n_ar_ma + c)] = -ze[(r, c)];
                }
            }
        }

        let jtj = j_mat.transpose() * &j_mat;
        let inv_jtj = pinv_sym(&jtj, 1e-15);
        let cov_d = inv_jtj * sigma2;
        let mut cov_arr = Array2::<f64>::zeros((k_est, k_est));
        let mut se_vec = Vec::with_capacity(k_est);
        let mut t_vec = Vec::with_capacity(k_est);
        let mut p_vec = Vec::with_capacity(k_est);
        for i in 0..k_est {
            for j in 0..k_est {
                cov_arr[(i, j)] = cov_d[(i, j)];
            }
            let se_i = cov_d[(i, i)].max(1e-12).sqrt();
            let t_i = params[i] / se_i;
            let p_i = libm::erfc(t_i.abs() / std::f64::consts::SQRT_2);
            se_vec.push(se_i);
            t_vec.push(t_i);
            p_vec.push(p_i);
        }
        (se_vec, t_vec, p_vec, cov_arr)
    } else {
        (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Array2::<f64>::zeros((0, 0)),
        )
    };

    SarimaxFitOutput {
        params,
        residuals,
        intercept,
        beta,
        sigma2,
        llf,
        aic,
        aicc,
        bic,
        se,
        t_stats,
        p_values,
        cov_params,
        ok: true,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sarimax_fit_core(
    w: &[f64],
    x_diff: Option<&ArrayView2<f64>>,
    p: usize,
    q: usize,
    big_p: usize,
    big_q: usize,
    s: usize,
    include_constant: bool,
    maxiter: usize,
    tol: f64,
) -> SarimaxFitOutput {
    let n_obs = w.len();
    let n_exog = x_diff.map_or(0, |x| x.ncols());
    let mut z_cols: Vec<Vec<f64>> = Vec::with_capacity(n_exog + usize::from(include_constant));
    if include_constant {
        z_cols.push(vec![1.0_f64; n_obs]);
    }
    if let Some(xd) = x_diff {
        for c in 0..n_exog {
            let mut col = Vec::with_capacity(n_obs);
            for r in 0..n_obs {
                col.push(xd[(r, c)]);
            }
            z_cols.push(col);
        }
    }
    sarimax_fit_with_zcols(w, x_diff, &z_cols, p, q, big_p, big_q, s, include_constant, maxiter, tol)
}

fn sarimax_out_to_pydict<'py>(
    py: Python<'py>,
    out: SarimaxFitOutput,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("ok", out.ok)?;
    d.set_item("params", Array1::from(out.params).into_pyarray(py))?;
    d.set_item("residuals", Array1::from(out.residuals).into_pyarray(py))?;
    d.set_item("intercept", out.intercept)?;
    d.set_item("beta", Array1::from(out.beta).into_pyarray(py))?;
    d.set_item("sigma2", out.sigma2)?;
    d.set_item("llf", out.llf)?;
    d.set_item("aic", out.aic)?;
    d.set_item("aicc", out.aicc)?;
    d.set_item("bic", out.bic)?;
    d.set_item("se", Array1::from(out.se).into_pyarray(py))?;
    d.set_item("t_stats", Array1::from(out.t_stats).into_pyarray(py))?;
    d.set_item("p_values", Array1::from(out.p_values).into_pyarray(py))?;
    d.set_item("cov_params", out.cov_params.into_pyarray(py))?;
    Ok(d)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn sarimax_fit<'py>(
    py: Python<'py>,
    w: PyReadonlyArray1<'py, f64>,
    x_diff: Option<PyReadonlyArray2<'py, f64>>,
    p: usize,
    q: usize,
    big_p: usize,
    big_q: usize,
    s: usize,
    include_constant: bool,
    maxiter: usize,
    tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let w_slice = w.as_array().to_owned();
    let x_owned = x_diff.map(|x| x.as_array().to_owned());

    let out = py.allow_threads(|| {
        let w_s = w_slice.as_slice().unwrap();
        let x_v = x_owned.as_ref().map(|a| a.view());
        sarimax_fit_core(
            w_s,
            x_v.as_ref(),
            p,
            q,
            big_p,
            big_q,
            s,
            include_constant,
            maxiter,
            tol,
        )
    });

    sarimax_out_to_pydict(py, out)
}

#[pyfunction]
pub fn sarimax_batch_fit<'py>(
    py: Python<'py>,
    w: PyReadonlyArray1<'py, f64>,
    x_diff: Option<PyReadonlyArray2<'py, f64>>,
    candidates: Vec<(usize, usize, usize, usize, bool)>,
    s: usize,
    maxiter: usize,
    tol: f64,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let w_owned = w.as_array().to_owned();
    let x_owned = x_diff.map(|x| x.as_array().to_owned());

    let results: Vec<SarimaxFitOutput> = py.allow_threads(|| {
        let w_s = w_owned.as_slice().unwrap();
        let x_v = x_owned.as_ref().map(|a| a.view());
        let n_obs = w_s.len();
        let n_exog = x_v.as_ref().map_or(0, |x| x.ncols());
        // Prebuild shared z_cols once for both include_constant=true and include_constant=false
        let mut z_with_const: Vec<Vec<f64>> = Vec::with_capacity(n_exog + 1);
        z_with_const.push(vec![1.0_f64; n_obs]);
        if let Some(xd) = x_v.as_ref() {
            for c in 0..n_exog {
                let mut col = Vec::with_capacity(n_obs);
                for r in 0..n_obs {
                    col.push(xd[(r, c)]);
                }
                z_with_const.push(col);
            }
        }
        candidates
            .par_iter()
            .map(|&(p, q, big_p, big_q, inc_c)| {
                let z_slice = if inc_c {
                    &z_with_const[..]
                } else {
                    &z_with_const[1..]
                };
                sarimax_fit_with_zcols(w_s, x_v.as_ref(), z_slice, p, q, big_p, big_q, s, inc_c, maxiter, tol)
            })
            .collect()
    });

    results
        .into_iter()
        .map(|out| sarimax_out_to_pydict(py, out))
        .collect()
}

#[pyfunction]
pub fn sarimax_iir_filter<'py>(
    py: Python<'py>,
    b: PyReadonlyArray1<'py, f64>,
    a: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray1<'py, f64>,
) -> Bound<'py, PyArray1<f64>> {
    let b_vec = b.as_array().to_vec();
    let a_vec = a.as_array().to_vec();
    let x_vec = x.as_array().to_vec();
    let res = py.allow_threads(|| {
        iir_filter_1d(&b_vec, &a_vec, &x_vec).unwrap_or_else(|| vec![f64::NAN; x_vec.len()])
    });
    Array1::from(res).into_pyarray(py)
}

#[pyfunction]
pub fn sarimax_forecast_disturbance<'py>(
    py: Python<'py>,
    dist_hist: PyReadonlyArray1<'py, f64>,
    eps_hist: PyReadonlyArray1<'py, f64>,
    ar_coeffs: PyReadonlyArray1<'py, f64>,
    ma_coeffs: PyReadonlyArray1<'py, f64>,
    intercept: f64,
    h: usize,
) -> Bound<'py, PyArray1<f64>> {
    let dh = dist_hist.as_array();
    let eh = eps_hist.as_array();
    let ar = ar_coeffs.as_array();
    let ma = ma_coeffs.as_array();

    let out = py.allow_threads(|| {
        let mut d_buf = dh.to_vec();
        let mut e_buf = eh.to_vec();
        let p_star = ar.len();
        let q_star = ma.len();
        let mut preds = Vec::with_capacity(h);

        for _ in 0..h {
            let d_len = d_buf.len();
            let e_len = e_buf.len();
            let mut u_hat = 0.0_f64;
            for i in 0..p_star {
                if i + 1 <= d_len {
                    u_hat += ar[i] * d_buf[d_len - 1 - i];
                }
            }
            for j in 0..q_star {
                if j + 1 <= e_len {
                    u_hat += ma[j] * e_buf[e_len - 1 - j];
                }
            }
            preds.push(u_hat + intercept);
            d_buf.push(u_hat);
            e_buf.push(0.0);
        }
        preds
    });

    Array1::from(out).into_pyarray(py)
}
