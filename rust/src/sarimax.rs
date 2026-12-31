use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use crate::linalg::{pinv_sym, solve_spd_or_lstsq};

const LOG_2PI: f64 = 1.8378770664093453;
const U_CLAMP: f64 = 5.5;
const RHO_CSS: f64 = 0.998;
const RHO_ML: f64 = 0.999;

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

/// Jones (1980) / Monahan (1984) Levinson-Durbin map from unconstrained coordinates
/// to strictly stationary AR coefficients for phi(B) = 1 - a_1 B - ... - a_m B^m.
fn pacf_to_ar(u: &[f64], rho_max: f64, out: &mut [f64]) {
    let m = u.len();
    for k in 0..m {
        let pi_k = rho_max * u[k].clamp(-U_CLAMP, U_CLAMP).tanh();
        out[k] = pi_k;
        if k > 0 {
            let mut i = 0;
            let mut j = k - 1;
            while i < j {
                let ai = out[i];
                let aj = out[j];
                out[i] = ai - pi_k * aj;
                out[j] = aj - pi_k * ai;
                i += 1;
                j -= 1;
            }
            if i == j {
                out[i] -= pi_k * out[i];
            }
        }
    }
}

/// Jones (1980) / Monahan (1984) Levinson-Durbin map from unconstrained coordinates
/// to strictly invertible MA coefficients for theta(B) = 1 + b_1 B + ... + b_m B^m.
fn pacf_to_ma(u: &[f64], rho_max: f64, out: &mut [f64]) {
    let m = u.len();
    for k in 0..m {
        let pi_k = rho_max * u[k].clamp(-U_CLAMP, U_CLAMP).tanh();
        out[k] = pi_k;
        if k > 0 {
            let mut i = 0;
            let mut j = k - 1;
            while i < j {
                let bi = out[i];
                let bj = out[j];
                out[i] = bi + pi_k * bj;
                out[j] = bj + pi_k * bi;
                i += 1;
                j -= 1;
            }
            if i == j {
                out[i] += pi_k * out[i];
            }
        }
    }
}

fn pacf_u_to_arma(
    u: &[f64],
    p: usize,
    q: usize,
    big_p: usize,
    big_q: usize,
    rho_ar: f64,
    rho_ma: f64,
    out: &mut [f64],
) {
    let mut off = 0_usize;
    if p > 0 {
        pacf_to_ar(&u[off..off + p], rho_ar, &mut out[off..off + p]);
        off += p;
    }
    if q > 0 {
        pacf_to_ma(&u[off..off + q], rho_ma, &mut out[off..off + q]);
        off += q;
    }
    if big_p > 0 {
        pacf_to_ar(&u[off..off + big_p], rho_ar, &mut out[off..off + big_p]);
        off += big_p;
    }
    if big_q > 0 {
        pacf_to_ma(&u[off..off + big_q], rho_ma, &mut out[off..off + big_q]);
    }
}

/// Minimum root modulus |B| of P(B) = 1 + c_1 B + ... + c_k B^k.
fn min_poly_root_mod(coeffs: &[f64]) -> f64 {
    let mut k = coeffs.len();
    while k > 0 && coeffs[k - 1].abs() <= 1e-12 {
        k -= 1;
    }
    if k == 0 {
        return f64::INFINITY;
    }
    if k == 1 {
        return 1.0 / coeffs[0].abs();
    }
    if k == 2 {
        let c1 = coeffs[0];
        let c2 = coeffs[1];
        if c2.abs() <= 1e-12 {
            return if c1.abs() <= 1e-12 {
                f64::INFINITY
            } else {
                1.0 / c1.abs()
            };
        }
        let disc = c1 * c1 - 4.0 * c2;
        let max_inv_mod = if disc < 0.0 {
            c2.abs().sqrt()
        } else {
            0.5 * (c1.abs() + disc.sqrt())
        };
        return if max_inv_mod > 0.0 && max_inv_mod.is_finite() {
            1.0 / max_inv_mod
        } else {
            f64::INFINITY
        };
    }
    // Companion matrix of monic reversed polynomial z^k + c_1 z^{k-1} + ... + c_k = 0
    let mut comp = DMatrix::<f64>::zeros(k, k);
    for j in 0..k {
        comp[(0, j)] = -coeffs[j];
    }
    for i in 1..k {
        comp[(i, i - 1)] = 1.0;
    }
    let eigs = comp.complex_eigenvalues();
    let max_mod = eigs
        .iter()
        .map(|z| z.norm())
        .fold(0.0_f64, f64::max);
    if max_mod > 0.0 && max_mod.is_finite() {
        1.0 / max_mod
    } else {
        f64::INFINITY
    }
}

/// Minimum AR and MA lag-polynomial root moduli for a multiplicative SARIMA model.
fn compute_sarima_min_roots(
    arma: &[f64],
    p: usize,
    q: usize,
    big_p: usize,
    big_q: usize,
    s: usize,
) -> (f64, f64) {
    let mut off = 0_usize;
    let ar_c: Vec<f64> = arma[off..off + p].iter().map(|&v| -v).collect();
    off += p;
    let ma_c: Vec<f64> = arma[off..off + q].to_vec();
    off += q;
    let sar_c: Vec<f64> = arma[off..off + big_p].iter().map(|&v| -v).collect();
    off += big_p;
    let sma_c: Vec<f64> = arma[off..off + big_q].to_vec();

    let mut min_ar = min_poly_root_mod(&ar_c);
    if big_p > 0 && s > 1 {
        let r_sar = min_poly_root_mod(&sar_c);
        if r_sar.is_finite() {
            min_ar = min_ar.min(r_sar.powf(1.0 / (s as f64)));
        }
    }

    let mut min_ma = min_poly_root_mod(&ma_c);
    if big_q > 0 && s > 1 {
        let r_sma = min_poly_root_mod(&sma_c);
        if r_sma.is_finite() {
            min_ma = min_ma.min(r_sma.powf(1.0 / (s as f64)));
        }
    }

    (min_ar, min_ma)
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

    // Compact non-zero taps for O(nnz * n) seasonal SARIMA filtering.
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

/// Exact stationary initial state covariance P_0 = T P_0 T' + R R' for Harvey's minimal
/// ARMA state-space representation of dimension r = max(p*, q* + 1, 1).
fn compute_initial_p0(
    phi: &[f64],
    r_vec: &[f64],
    p_star: usize,
    q_star: usize,
) -> Option<Vec<f64>> {
    let r = phi.len();
    let mut p0 = vec![0.0_f64; r * r];

    if p_star == 0 {
        for i in 0..r {
            for j in i..r {
                let max_ij = i.max(j);
                let mut val = 0.0_f64;
                if max_ij <= q_star {
                    for m in 0..=(q_star - max_ij) {
                        val += r_vec[i + m] * r_vec[j + m];
                    }
                }
                if !val.is_finite() {
                    return None;
                }
                p0[i * r + j] = val;
                p0[j * r + i] = val;
            }
        }
        return if p0[0] > 1e-12 { Some(p0) } else { None };
    }

    // MA(infinity) impulse response weights psi_0..psi_{q*}
    let mut psi = vec![0.0_f64; q_star + 1];
    psi[0] = 1.0;
    for k in 1..=q_star {
        let mut s = r_vec[k];
        let lim = k.min(p_star);
        for i in 1..=lim {
            s += phi[i - 1] * psi[k - i];
        }
        if !s.is_finite() {
            return None;
        }
        psi[k] = s;
    }

    // Yule-Walker system for autocovariances gamma_0..gamma_{p*}
    let dim = p_star + 1;
    let mut a_mat = DMatrix::<f64>::zeros(dim, dim);
    let mut b_vec = DMatrix::<f64>::zeros(dim, 1);
    for k in 0..dim {
        a_mat[(k, k)] += 1.0;
        for i in 1..=p_star {
            let idx = if k >= i { k - i } else { i - k };
            a_mat[(k, idx)] -= phi[i - 1];
        }
        let mut rhs = 0.0_f64;
        if k <= q_star {
            for j in k..=q_star {
                rhs += r_vec[j] * psi[j - k];
            }
        }
        b_vec[(k, 0)] = rhs;
    }

    let g_mat = a_mat
        .clone()
        .lu()
        .solve(&b_vec)
        .unwrap_or_else(|| solve_spd_or_lstsq(&a_mat, &b_vec));

    let mut gamma = vec![0.0_f64; r.max(dim)];
    for k in 0..dim {
        let gk = g_mat[(k, 0)];
        if !gk.is_finite() {
            return None;
        }
        gamma[k] = gk;
    }
    if gamma[0] <= 1e-12 {
        return None;
    }
    for k in dim..r {
        let mut gk = 0.0_f64;
        for i in 1..=p_star {
            gk += phi[i - 1] * gamma[k - i];
        }
        if k <= q_star {
            for j in k..=q_star {
                gk += r_vec[j] * psi[j - k];
            }
        }
        if !gk.is_finite() {
            return None;
        }
        gamma[k] = gk;
    }

    // Row/column 0 of P_0
    p0[0] = gamma[0];
    for j in 1..r {
        let mut val = 0.0_f64;
        if j + 1 <= p_star {
            for k in (j + 1)..=p_star {
                val += phi[k - 1] * gamma[k - j];
            }
        }
        if j <= q_star {
            for k in j..=q_star {
                val += r_vec[k] * psi[k - j];
            }
        }
        if !val.is_finite() {
            return None;
        }
        p0[j] = val;
        p0[j * r] = val;
    }

    // Backward recurrence for remaining sub-block i, j >= 1
    for i in (1..r).rev() {
        let phi_i = phi[i];
        let ri = r_vec[i];
        let p_i1_0 = if i + 1 < r { p0[(i + 1) * r] } else { 0.0 };
        for j in (i..r).rev() {
            let phi_j = phi[j];
            let p_0_j1 = if j + 1 < r { p0[j + 1] } else { 0.0 };
            let p_i1_j1 = if i + 1 < r && j + 1 < r {
                p0[(i + 1) * r + (j + 1)]
            } else {
                0.0
            };
            let val = phi_i * phi_j * p0[0]
                + phi_i * p_0_j1
                + phi_j * p_i1_0
                + p_i1_j1
                + ri * r_vec[j];
            if !val.is_finite() {
                return None;
            }
            p0[i * r + j] = val;
            p0[j * r + i] = val;
        }
    }

    if p0[0] > 1e-12 && p0[0].is_finite() {
        Some(p0)
    } else {
        None
    }
}

struct KalmanOutput {
    gamma: Vec<f64>,
    raw_v: Vec<f64>,
    std_e: Vec<f64>,
    z_std: Vec<f64>,
    kalman_state: Vec<f64>,
    sigma2: f64,
    sum_log_f: f64,
    obj: f64,
}

/// Steady-state companion Kalman filter with exact concentrated GLS for linear covariates.
fn solve_concentrated_kalman(
    ar_poly: &[f64],
    ma_poly: &[f64],
    w: &[f64],
    z_cols: &[Vec<f64>],
    need_extras: bool,
) -> Option<KalmanOutput> {
    let n = w.len();
    if n == 0 {
        return None;
    }
    let p_star = ar_poly.len().saturating_sub(1);
    let q_star = ma_poly.len().saturating_sub(1);
    let r = p_star.max(q_star + 1).max(1);
    let k_lin = z_cols.len();

    // Fast exact white-noise path when p* = q* = 0 (r = 1)
    if p_star == 0 && q_star == 0 {
        let mut z_std = if need_extras && k_lin > 0 {
            vec![0.0_f64; k_lin * n]
        } else {
            Vec::new()
        };
        let gamma = if k_lin == 0 {
            Vec::new()
        } else {
            let mut ztz = DMatrix::<f64>::zeros(k_lin, k_lin);
            let mut ztw = DMatrix::<f64>::zeros(k_lin, 1);
            for t in 0..n {
                let wt = w[t];
                for c in 0..k_lin {
                    let zct = z_cols[c][t];
                    if need_extras {
                        z_std[c * n + t] = zct;
                    }
                    ztw[(c, 0)] += zct * wt;
                    for d in c..k_lin {
                        ztz[(c, d)] += zct * z_cols[d][t];
                    }
                }
            }
            for c in 0..k_lin {
                for d in (c + 1)..k_lin {
                    ztz[(d, c)] = ztz[(c, d)];
                }
            }
            let gm = solve_spd_or_lstsq(&ztz, &ztw);
            (0..k_lin).map(|c| gm[(c, 0)]).collect()
        };
        let mut std_e = if need_extras {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        let mut ssq = 0.0_f64;
        for t in 0..n {
            let mut pred = 0.0_f64;
            for c in 0..k_lin {
                pred += z_cols[c][t] * gamma[c];
            }
            let e = w[t] - pred;
            ssq += e * e;
            if need_extras {
                std_e.push(e);
            }
        }
        if !ssq.is_finite() {
            return None;
        }
        let sigma2 = ssq / (n as f64);
        let obj = (n as f64) * sigma2.max(1e-12).ln();
        let raw_v = if need_extras { std_e.clone() } else { Vec::new() };
        let kalman_state = if need_extras { vec![0.0_f64] } else { Vec::new() };
        return Some(KalmanOutput {
            gamma,
            raw_v,
            std_e,
            z_std,
            kalman_state,
            sigma2,
            sum_log_f: 0.0,
            obj,
        });
    }

    let mut phi = vec![0.0_f64; r];
    for i in 0..p_star {
        phi[i] = -ar_poly[i + 1];
    }
    let mut r_vec = vec![0.0_f64; r];
    r_vec[0] = 1.0;
    for j in 1..=q_star {
        r_vec[j] = ma_poly[j];
    }

    let mut p = compute_initial_p0(&phi, &r_vec, p_star, q_star)?;
    let mut p_next = vec![0.0_f64; r * r];
    let mut tp0 = vec![0.0_f64; r];
    let mut k_gain = vec![0.0_f64; r];

    let mut a_w = vec![0.0_f64; r];
    let mut a_z = vec![0.0_f64; k_lin * r];
    let mut w_std = vec![0.0_f64; n];
    let mut z_std = vec![0.0_f64; k_lin * n];
    let mut sqrt_f = if need_extras {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };

    let mut sum_log_f = 0.0_f64;
    let mut steady = false;
    let mut log_f_t = 0.0_f64;
    let mut inv_sqrt_f = 1.0_f64;
    let mut sqrt_f_t = 1.0_f64;

    for t in 0..n {
        if !steady {
            let f_t = p[0];
            if !f_t.is_finite() || f_t <= 1e-12 {
                return None;
            }
            log_f_t = f_t.ln();
            sqrt_f_t = f_t.sqrt();
            inv_sqrt_f = 1.0 / sqrt_f_t;
            let inv_f = 1.0 / f_t;

            // T P_t e_0 in O(r)
            for i in 0..r {
                let p_i1_0 = if i + 1 < r { p[(i + 1) * r] } else { 0.0 };
                let val = phi[i] * p[0] + p_i1_0;
                tp0[i] = val;
                k_gain[i] = val * inv_f;
            }

            // P_{t+1} = T P_t T' + R R' - K_t (T P_t e_0)' in O(r^2)
            let mut max_diff = 0.0_f64;
            let p00 = p[0];
            for i in 0..r {
                let phi_i = phi[i];
                let ri = r_vec[i];
                let ki = k_gain[i];
                let p_i1_0 = if i + 1 < r { p[(i + 1) * r] } else { 0.0 };
                let row_off = i * r;
                for j in i..r {
                    let phi_j = phi[j];
                    let p_0_j1 = if j + 1 < r { p[j + 1] } else { 0.0 };
                    let p_i1_j1 = if i + 1 < r && j + 1 < r {
                        p[(i + 1) * r + (j + 1)]
                    } else {
                        0.0
                    };
                    let val = phi_i * phi_j * p00
                        + phi_i * p_0_j1
                        + phi_j * p_i1_0
                        + p_i1_j1
                        + ri * r_vec[j]
                        - ki * tp0[j];
                    if !val.is_finite() {
                        return None;
                    }
                    let d = (val - p[row_off + j]).abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                    p_next[row_off + j] = val;
                    p_next[j * r + i] = val;
                }
            }

            std::mem::swap(&mut p, &mut p_next);
            if t >= r && (f_t - 1.0).abs() < 1e-7 && max_diff < 1e-9 {
                steady = true;
            }
        }

        sum_log_f += log_f_t;
        if need_extras {
            sqrt_f.push(sqrt_f_t);
        }

        // Update state for target w in O(r)
        let aw0 = a_w[0];
        let vw = w[t] - aw0;
        if !vw.is_finite() || vw.abs() > 1e100 {
            return None;
        }
        w_std[t] = vw * inv_sqrt_f;
        for i in 0..r {
            let next_a = if i + 1 < r { a_w[i + 1] } else { 0.0 };
            a_w[i] = phi[i] * aw0 + next_a + k_gain[i] * vw;
        }

        // Update states for each linear regressor column z_c in O(r)
        for c in 0..k_lin {
            let a_off = c * r;
            let az0 = a_z[a_off];
            let vz = z_cols[c][t] - az0;
            if !vz.is_finite() || vz.abs() > 1e100 {
                return None;
            }
            z_std[c * n + t] = vz * inv_sqrt_f;
            for i in 0..r {
                let next_a = if i + 1 < r { a_z[a_off + i + 1] } else { 0.0 };
                a_z[a_off + i] = phi[i] * az0 + next_a + k_gain[i] * vz;
            }
        }
    }

    let gamma = if k_lin == 0 {
        Vec::new()
    } else {
        let mut ztz = DMatrix::<f64>::zeros(k_lin, k_lin);
        let mut ztw = DMatrix::<f64>::zeros(k_lin, 1);
        for c in 0..k_lin {
            let zc = &z_std[c * n..(c + 1) * n];
            let mut zw = 0.0_f64;
            for t in 0..n {
                zw += zc[t] * w_std[t];
            }
            ztw[(c, 0)] = zw;
            for d in c..k_lin {
                let zd = &z_std[d * n..(d + 1) * n];
                let mut dot = 0.0_f64;
                for t in 0..n {
                    dot += zc[t] * zd[t];
                }
                ztz[(c, d)] = dot;
                ztz[(d, c)] = dot;
            }
        }
        let gm = solve_spd_or_lstsq(&ztz, &ztw);
        (0..k_lin).map(|c| gm[(c, 0)]).collect()
    };

    let mut std_e = Vec::with_capacity(n);
    let mut ssq = 0.0_f64;
    for t in 0..n {
        let mut pred = 0.0_f64;
        for c in 0..k_lin {
            pred += z_std[c * n + t] * gamma[c];
        }
        let e = w_std[t] - pred;
        ssq += e * e;
        std_e.push(e);
    }
    if !ssq.is_finite() || !sum_log_f.is_finite() {
        return None;
    }

    let sigma2 = ssq / (n as f64);
    let obj = (n as f64) * sigma2.max(1e-12).ln() + sum_log_f;
    if !obj.is_finite() {
        return None;
    }

    let (raw_v, kalman_state) = if need_extras {
        let mut rv = Vec::with_capacity(n);
        for t in 0..n {
            rv.push(sqrt_f[t] * std_e[t]);
        }
        let mut ks = Vec::with_capacity(r);
        for i in 0..r {
            let mut val = a_w[i];
            for c in 0..k_lin {
                val -= gamma[c] * a_z[c * r + i];
            }
            ks.push(val);
        }
        (rv, ks)
    } else {
        (Vec::new(), Vec::new())
    };

    Some(KalmanOutput {
        gamma,
        raw_v,
        std_e,
        z_std,
        kalman_state,
        sigma2,
        sum_log_f,
        obj,
    })
}

fn lbfgs_optimize<F>(u_init: &[f64], maxiter: usize, tol: f64, eval_u: F) -> (Vec<f64>, f64)
where
    F: Fn(&[f64]) -> f64,
{
    let n = u_init.len();
    if n == 0 {
        return (Vec::new(), eval_u(&[]));
    }

    let grad_u = |u: &[f64], g: &mut [f64]| {
        let h = 1e-5_f64;
        let mut up = u.to_vec();
        let mut um = u.to_vec();
        for i in 0..n {
            let step_p = if u[i] + h <= U_CLAMP { h } else { 0.0 };
            let step_m = if u[i] - h >= -U_CLAMP { h } else { 0.0 };
            let denom = step_p + step_m;
            if denom <= 0.0 {
                g[i] = 0.0;
                continue;
            }
            up[i] = u[i] + step_p;
            um[i] = u[i] - step_m;
            let fp = eval_u(&up);
            let fm = eval_u(&um);
            up[i] = u[i];
            um[i] = u[i];
            let gi = (fp - fm) / denom;
            g[i] = if gi.is_finite() { gi } else { 0.0 };
        }
    };

    let mut u: Vec<f64> = u_init.iter().map(|&v| v.clamp(-U_CLAMP, U_CLAMP)).collect();
    let mut f = eval_u(&u);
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

        let max_dir = dir.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let mut step = if max_dir > 2.0 { 2.0 / max_dir } else { 1.0 };

        let c1 = 1e-4_f64;
        let mut accepted = false;
        let mut u_new = u.clone();
        let mut f_new = f;

        for _ls in 0..30 {
            for j in 0..n {
                u_new[j] = (u[j] + step * dir[j]).clamp(-U_CLAMP, U_CLAMP);
            }
            f_new = eval_u(&u_new);
            if f_new.is_finite() && f_new <= f + c1 * step * dg {
                accepted = true;
                break;
            }
            step *= 0.5;
        }

        if !accepted {
            let g_norm = g.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
            let tiny = 1e-4 / g_norm;
            for j in 0..n {
                u_new[j] = (u[j] - tiny * g[j]).clamp(-U_CLAMP, U_CLAMP);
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

    (best_u, best_f)
}

fn acf_at_lag(w: &[f64], lag: usize) -> f64 {
    let n = w.len();
    if lag == 0 || n <= lag + 2 {
        return 0.0;
    }
    let mean: f64 = w.iter().sum::<f64>() / (n as f64);
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..n {
        let di = w[i] - mean;
        den += di * di;
        if i >= lag {
            num += di * (w[i - lag] - mean);
        }
    }
    if den > 1e-15 {
        (num / den).clamp(-0.95, 0.95)
    } else {
        0.0
    }
}

fn build_cov_stats(
    j_mat: &DMatrix<f64>,
    params: &[f64],
    sigma2: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Array2<f64>) {
    let k_est = params.len();
    let jtj = j_mat.transpose() * j_mat;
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
    pub kalman_state: Vec<f64>,
    pub min_ar_root: f64,
    pub min_ma_root: f64,
    pub n_eff: usize,
    pub ok: bool,
}

fn failed_output(n_obs: usize) -> SarimaxFitOutput {
    SarimaxFitOutput {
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
        kalman_state: Vec::new(),
        min_ar_root: f64::INFINITY,
        min_ma_root: f64::INFINITY,
        n_eff: 0,
        ok: false,
    }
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
    use_ml: bool,
    css_burn_in: Option<usize>,
    compute_se: bool,
) -> SarimaxFitOutput {
    let n_obs = w.len();
    let n_exog = x_diff.map_or(0, |x| x.ncols());
    let n_ar_ma = p + q + big_p + big_q;
    let eff_bp = if s > 1 { big_p } else { 0 };
    let eff_bq = if s > 1 { big_q } else { 0 };
    let p_star = p + eff_bp * s;
    let q_star = q + eff_bq * s;
    let r = p_star.max(q_star + 1).max(1);
    let use_kalman = use_ml && (r <= 64);

    let css_burn = css_burn_in
        .unwrap_or(p_star)
        .min(n_obs.saturating_sub(1));

    // Stage 1: PACF-constrained CSS (warm start for Kalman ML, or final estimator for method="css")
    let eval_css_u = |u: &[f64]| -> f64 {
        let mut arma = vec![0.0_f64; n_ar_ma];
        pacf_u_to_arma(u, p, q, big_p, big_q, RHO_CSS, RHO_CSS, &mut arma);
        let (ar_poly, ma_poly) = expand_arma_polynomials(&arma, p, q, big_p, big_q, s);
        match solve_concentrated_gls(&ar_poly, &ma_poly, w, z_cols, css_burn) {
            Some((_, _, _, css)) => css,
            None => 1e30,
        }
    };

    let u_init = if n_ar_ma > 0 {
        let u_zero = vec![0.0_f64; n_ar_ma];
        let mut u_ac = vec![0.0_f64; n_ar_ma];
        let r1 = acf_at_lag(w, 1);
        let rs = if s > 1 { acf_at_lag(w, s) } else { 0.0 };
        let r1_s = (r1 * 0.7).clamp(-0.7, 0.7);
        let rs_s = (rs * 0.7).clamp(-0.7, 0.7);
        if p > 0 && q == 0 {
            u_ac[0] = (r1_s / RHO_CSS).atanh();
        } else if q > 0 && p == 0 {
            u_ac[0] = (r1_s.clamp(-0.6, 0.6) / RHO_CSS).atanh();
        } else if p > 0 && q > 0 {
            u_ac[0] = (0.4 * r1_s / RHO_CSS).atanh();
            u_ac[p] = (0.4 * r1_s / RHO_CSS).atanh();
        }
        let s_off = p + q;
        if big_p > 0 && big_q == 0 {
            u_ac[s_off] = (rs_s / RHO_CSS).atanh();
        } else if big_q > 0 && big_p == 0 {
            u_ac[s_off] = (rs_s.clamp(-0.6, 0.6) / RHO_CSS).atanh();
        } else if big_p > 0 && big_q > 0 {
            u_ac[s_off] = (0.4 * rs_s / RHO_CSS).atanh();
            u_ac[s_off + big_p] = (0.4 * rs_s / RHO_CSS).atanh();
        }

        let f_zero = eval_css_u(&u_zero);
        let f_ac = eval_css_u(&u_ac);
        if f_ac < f_zero {
            u_ac
        } else {
            u_zero
        }
    } else {
        Vec::new()
    };

    let u_css = if n_ar_ma > 0 {
        let css_maxiter = if use_kalman {
            (maxiter / 2).clamp(40, 80)
        } else {
            maxiter
        };
        let css_tol = if use_kalman {
            (tol * 10.0).max(1e-6)
        } else {
            tol
        };
        let (u_best, _) = lbfgs_optimize(&u_init, css_maxiter, css_tol, eval_css_u);
        u_best
    } else {
        Vec::new()
    };

    // Stage 2: Exact steady-state Kalman MLE (when method="css-ml" and r <= 64)
    if use_kalman {
        let eval_ml_u = |u: &[f64]| -> f64 {
            let mut arma = vec![0.0_f64; n_ar_ma];
            pacf_u_to_arma(u, p, q, big_p, big_q, RHO_ML, RHO_ML, &mut arma);
            let (ar_poly, ma_poly) = expand_arma_polynomials(&arma, p, q, big_p, big_q, s);
            match solve_concentrated_kalman(&ar_poly, &ma_poly, w, z_cols, false) {
                Some(ko) => ko.obj,
                None => 1e30,
            }
        };

        let u_opt = if n_ar_ma > 0 {
            let (u_ml, f_ml) = lbfgs_optimize(&u_css, maxiter, tol, eval_ml_u);
            if f_ml.is_finite() && f_ml < 1e29 {
                u_ml
            } else {
                u_css
            }
        } else {
            Vec::new()
        };

        let mut arma_opt = vec![0.0_f64; n_ar_ma];
        pacf_u_to_arma(&u_opt, p, q, big_p, big_q, RHO_ML, RHO_ML, &mut arma_opt);
        let (ar_poly, ma_poly) = expand_arma_polynomials(&arma_opt, p, q, big_p, big_q, s);
        let (min_ar_root, min_ma_root) =
            compute_sarima_min_roots(&arma_opt, p, q, big_p, big_q, s);

        let ko = match solve_concentrated_kalman(&ar_poly, &ma_poly, w, z_cols, true) {
            Some(k) => k,
            None => return failed_output(n_obs),
        };

        let mut params = Vec::with_capacity(n_ar_ma + ko.gamma.len());
        params.extend_from_slice(&arma_opt);
        params.extend_from_slice(&ko.gamma);

        let intercept = if include_constant && !ko.gamma.is_empty() {
            ko.gamma[0]
        } else {
            0.0
        };
        let beta_start = if include_constant { 1 } else { 0 };
        let beta = if ko.gamma.len() > beta_start {
            ko.gamma[beta_start..].to_vec()
        } else {
            Vec::new()
        };

        let n_eff = n_obs;
        let sigma2 = ko.sigma2;
        let llf = -0.5 * (n_eff as f64) * (LOG_2PI + sigma2.max(1e-12).ln() + 1.0)
            - 0.5 * ko.sum_log_f;
        let k_params = (params.len() + 1) as f64;
        let aic = 2.0 * k_params - 2.0 * llf;
        let bic = k_params * (n_eff.max(1) as f64).ln() - 2.0 * llf;
        let aicc_denom = (n_eff as f64) - k_params - 1.0;
        let aicc = if aicc_denom > 0.0 {
            aic + (2.0 * k_params * (k_params + 1.0)) / aicc_denom
        } else {
            f64::INFINITY
        };

        let k_est = params.len();
        let (se, t_stats, p_values, cov_params) = if compute_se && k_est > 0 {
            let mut dist_opt = Vec::with_capacity(n_obs);
            if !beta.is_empty() {
                if let Some(xd) = x_diff {
                    for row in 0..n_obs {
                        let mut xb = 0.0_f64;
                        for c in 0..n_exog {
                            xb += xd[(row, c)] * beta[c];
                        }
                        dist_opt.push(w[row] - xb - intercept);
                    }
                }
            } else {
                for &wr in w {
                    dist_opt.push(wr - intercept);
                }
            }

            let empty_z: &[Vec<f64>] = &[];
            let mut j_mat = DMatrix::<f64>::zeros(n_obs, k_est);
            let h_step = 1e-5_f64;
            for i in 0..n_ar_ma {
                let mut th_p = arma_opt.clone();
                let mut th_m = arma_opt.clone();
                th_p[i] += h_step;
                th_m[i] -= h_step;
                let (min_ar_p, min_ma_p) =
                    compute_sarima_min_roots(&th_p, p, q, big_p, big_q, s);
                let (min_ar_m, min_ma_m) =
                    compute_sarima_min_roots(&th_m, p, q, big_p, big_q, s);
                let ok_p = min_ar_p > 1.0 + 1e-4 && min_ma_p > 1.0 + 1e-4;
                let ok_m = min_ar_m > 1.0 + 1e-4 && min_ma_m > 1.0 + 1e-4;

                let (e_p, step_p) = if ok_p {
                    let (ap, mp) = expand_arma_polynomials(&th_p, p, q, big_p, big_q, s);
                    match solve_concentrated_kalman(&ap, &mp, &dist_opt, empty_z, true) {
                        Some(kp) => (Some(kp.std_e), h_step),
                        None => (None, 0.0),
                    }
                } else {
                    (None, 0.0)
                };
                let (e_m, step_m) = if ok_m {
                    let (ap, mp) = expand_arma_polynomials(&th_m, p, q, big_p, big_q, s);
                    match solve_concentrated_kalman(&ap, &mp, &dist_opt, empty_z, true) {
                        Some(km) => (Some(km.std_e), h_step),
                        None => (None, 0.0),
                    }
                } else {
                    (None, 0.0)
                };

                match (e_p, e_m) {
                    (Some(ep), Some(em)) => {
                        let inv_d = 1.0 / (step_p + step_m);
                        for row in 0..n_obs {
                            j_mat[(row, i)] = (ep[row] - em[row]) * inv_d;
                        }
                    }
                    (Some(ep), None) => {
                        let inv_d = 1.0 / step_p;
                        for row in 0..n_obs {
                            j_mat[(row, i)] = (ep[row] - ko.std_e[row]) * inv_d;
                        }
                    }
                    (None, Some(em)) => {
                        let inv_d = 1.0 / step_m;
                        for row in 0..n_obs {
                            j_mat[(row, i)] = (ko.std_e[row] - em[row]) * inv_d;
                        }
                    }
                    (None, None) => {}
                }
            }
            for c in 0..(k_est - n_ar_ma) {
                let zc = &ko.z_std[c * n_obs..(c + 1) * n_obs];
                for row in 0..n_obs {
                    j_mat[(row, n_ar_ma + c)] = -zc[row];
                }
            }
            build_cov_stats(&j_mat, &params, sigma2)
        } else {
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Array2::<f64>::zeros((0, 0)),
            )
        };

        return SarimaxFitOutput {
            params,
            residuals: ko.raw_v,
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
            kalman_state: ko.kalman_state,
            min_ar_root,
            min_ma_root,
            n_eff,
            ok: true,
        };
    }

    // Pure PACF-constrained CSS output (method="css" or r > 64 fallback)
    let mut arma_opt = vec![0.0_f64; n_ar_ma];
    pacf_u_to_arma(&u_css, p, q, big_p, big_q, RHO_CSS, RHO_CSS, &mut arma_opt);
    let (ar_poly, ma_poly) = expand_arma_polynomials(&arma_opt, p, q, big_p, big_q, s);
    let (min_ar_root, min_ma_root) =
        compute_sarima_min_roots(&arma_opt, p, q, big_p, big_q, s);

    let (gamma_opt, z_eff_opt) = match solve_concentrated_gls(&ar_poly, &ma_poly, w, z_cols, css_burn) {
        Some((g, _, z, _)) => (g, z),
        None => return failed_output(n_obs),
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
            for row in 0..n_obs {
                let mut xb = 0.0_f64;
                for c in 0..n_exog {
                    xb += xd[(row, c)] * beta[c];
                }
                dist_opt.push(w[row] - xb - intercept);
            }
        }
    } else {
        for &wr in w {
            dist_opt.push(wr - intercept);
        }
    }

    let residuals = iir_filter_1d(&ar_poly, &ma_poly, &dist_opt).unwrap_or_else(|| vec![0.0; n_obs]);
    let eff_eps = if css_burn < residuals.len() {
        &residuals[css_burn..]
    } else {
        &residuals[..]
    };
    let n_eff = eff_eps.len().max(1);
    let sum_sq: f64 = eff_eps.iter().map(|&e| e * e).sum();
    let sigma2 = sum_sq / (n_eff as f64);

    let llf = -0.5 * (n_eff as f64) * (LOG_2PI + sigma2.max(1e-12).ln() + 1.0);
    let k_params = (params.len() + 1) as f64;
    let aic = 2.0 * k_params - 2.0 * llf;
    let bic = k_params * (n_eff as f64).ln() - 2.0 * llf;
    let aicc_denom = (n_eff as f64) - k_params - 1.0;
    let aicc = if aicc_denom > 0.0 {
        aic + (2.0 * k_params * (k_params + 1.0)) / aicc_denom
    } else {
        f64::INFINITY
    };

    let k_est = params.len();
    let (se, t_stats, p_values, cov_params) = if compute_se && k_est > 0 {
        let len_eff = eff_eps.len();
        let mut j_mat = DMatrix::<f64>::zeros(len_eff, k_est);
        let h_step = 1e-5_f64;
        for i in 0..n_ar_ma {
            let mut th_p = arma_opt.clone();
            let mut th_m = arma_opt.clone();
            th_p[i] += h_step;
            th_m[i] -= h_step;
            let (min_ar_p, min_ma_p) =
                compute_sarima_min_roots(&th_p, p, q, big_p, big_q, s);
            let (min_ar_m, min_ma_m) =
                compute_sarima_min_roots(&th_m, p, q, big_p, big_q, s);
            let ok_p = min_ar_p > 1.0 + 1e-4 && min_ma_p > 1.0 + 1e-4;
            let ok_m = min_ar_m > 1.0 + 1e-4 && min_ma_m > 1.0 + 1e-4;

            let e_p = if ok_p {
                let (ap, mp) = expand_arma_polynomials(&th_p, p, q, big_p, big_q, s);
                iir_filter_1d(&ap, &mp, &dist_opt)
            } else {
                None
            };
            let e_m = if ok_m {
                let (ap, mp) = expand_arma_polynomials(&th_m, p, q, big_p, big_q, s);
                iir_filter_1d(&ap, &mp, &dist_opt)
            } else {
                None
            };

            match (e_p, e_m) {
                (Some(ep), Some(em)) => {
                    let inv_d = 1.0 / (2.0 * h_step);
                    for row in 0..len_eff {
                        j_mat[(row, i)] = (ep[css_burn + row] - em[css_burn + row]) * inv_d;
                    }
                }
                (Some(ep), None) => {
                    let inv_d = 1.0 / h_step;
                    for row in 0..len_eff {
                        j_mat[(row, i)] = (ep[css_burn + row] - eff_eps[row]) * inv_d;
                    }
                }
                (None, Some(em)) => {
                    let inv_d = 1.0 / h_step;
                    for row in 0..len_eff {
                        j_mat[(row, i)] = (eff_eps[row] - em[css_burn + row]) * inv_d;
                    }
                }
                (None, None) => {}
            }
        }
        if let Some(ref ze) = z_eff_opt {
            for c in 0..(k_est - n_ar_ma) {
                for row in 0..len_eff {
                    j_mat[(row, n_ar_ma + c)] = -ze[(row, c)];
                }
            }
        }
        build_cov_stats(&j_mat, &params, sigma2)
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
        kalman_state: Vec::new(),
        min_ar_root,
        min_ma_root,
        n_eff,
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
    use_ml: bool,
    css_burn_in: Option<usize>,
    compute_se: bool,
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
            for row in 0..n_obs {
                col.push(xd[(row, c)]);
            }
            z_cols.push(col);
        }
    }
    sarimax_fit_with_zcols(
        w,
        x_diff,
        &z_cols,
        p,
        q,
        big_p,
        big_q,
        s,
        include_constant,
        maxiter,
        tol,
        use_ml,
        css_burn_in,
        compute_se,
    )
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
    d.set_item("kalman_state", Array1::from(out.kalman_state).into_pyarray(py))?;
    d.set_item("min_ar_root", out.min_ar_root)?;
    d.set_item("min_ma_root", out.min_ma_root)?;
    d.set_item("n_eff", out.n_eff)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (w, x_diff, p, q, big_p, big_q, s, include_constant, maxiter, tol, method="css-ml", css_burn_in=None, compute_se=true))]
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
    method: &str,
    css_burn_in: Option<usize>,
    compute_se: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let use_ml = match method.to_ascii_lowercase().as_str() {
        "css-ml" | "ml" => true,
        "css" => false,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unknown method '{other}'. Use 'css-ml' or 'css'."
            )));
        }
    };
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
            use_ml,
            css_burn_in,
            compute_se,
        )
    });

    sarimax_out_to_pydict(py, out)
}

#[pyfunction]
#[pyo3(signature = (w, x_diff, candidates, s, maxiter, tol, method="css-ml", css_burn_in=None, compute_se=false))]
#[allow(clippy::too_many_arguments)]
pub fn sarimax_batch_fit<'py>(
    py: Python<'py>,
    w: PyReadonlyArray1<'py, f64>,
    x_diff: Option<PyReadonlyArray2<'py, f64>>,
    candidates: Vec<(usize, usize, usize, usize, bool)>,
    s: usize,
    maxiter: usize,
    tol: f64,
    method: &str,
    css_burn_in: Option<usize>,
    compute_se: bool,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let use_ml = match method.to_ascii_lowercase().as_str() {
        "css-ml" | "ml" => true,
        "css" => false,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unknown method '{other}'. Use 'css-ml' or 'css'."
            )));
        }
    };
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
                for row in 0..n_obs {
                    col.push(xd[(row, c)]);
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
                sarimax_fit_with_zcols(
                    w_s,
                    x_v.as_ref(),
                    z_slice,
                    p,
                    q,
                    big_p,
                    big_q,
                    s,
                    inc_c,
                    maxiter,
                    tol,
                    use_ml,
                    css_burn_in,
                    compute_se,
                )
            })
            .collect()
    });

    results
        .into_iter()
        .map(|out| sarimax_out_to_pydict(py, out))
        .collect()
}

#[pyfunction]
pub fn sarimax_forecast_kalman<'py>(
    py: Python<'py>,
    kalman_state: PyReadonlyArray1<'py, f64>,
    ar_coeffs: PyReadonlyArray1<'py, f64>,
    intercept: f64,
    h: usize,
) -> Bound<'py, PyArray1<f64>> {
    let mut state = kalman_state.as_array().to_vec();
    let ar = ar_coeffs.as_array().to_vec();

    let out = py.allow_threads(|| {
        let r = state.len();
        let mut next_state = vec![0.0_f64; r];
        let mut preds = Vec::with_capacity(h);
        if r == 0 {
            preds.resize(h, intercept);
            return preds;
        }
        let p_star = ar.len();
        for _ in 0..h {
            let s0 = state[0];
            preds.push(s0 + intercept);
            for i in 0..r {
                let phi_i = if i < p_star { ar[i] } else { 0.0 };
                let tail = if i + 1 < r { state[i + 1] } else { 0.0 };
                next_state[i] = phi_i * s0 + tail;
            }
            std::mem::swap(&mut state, &mut next_state);
        }
        preds
    });

    Array1::from(out).into_pyarray(py)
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
