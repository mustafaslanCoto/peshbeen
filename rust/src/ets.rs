use ndarray::Array1;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Trend / seasonal component encoding shared with Python wrapper.
/// 0 = None, 1 = Additive ("add"), 2 = Multiplicative ("mul")
const COMP_NONE: u8 = 0;
const COMP_ADD: u8 = 1;
const COMP_MUL: u8 = 2;

/// Initialization mode encoding:
/// 0 = estimated, 1 = heuristic, 2 = legacy-heuristic / simple, 3 = known
const INIT_ESTIMATED: u8 = 0;
const INIT_SIMPLE: u8 = 2;
const INIT_KNOWN: u8 = 3;

#[inline]
fn apply_dampen(b: f64, phi: f64, damped: bool, trend_code: u8) -> f64 {
    match trend_code {
        COMP_ADD => {
            if damped { b * phi } else { b }
        }
        COMP_MUL => {
            if b <= 0.0 {
                f64::NAN
            } else if damped {
                b.powf(phi)
            } else {
                b
            }
        }
        _ => 0.0,
    }
}

#[inline]
fn apply_trend(lvl: f64, bd: f64, trend_code: u8) -> f64 {
    match trend_code {
        COMP_ADD => lvl + bd,
        COMP_MUL => lvl * bd,
        _ => lvl,
    }
}

/// Hyndman & Athanasopoulos (FPP3 Section 7.6) simple initialization.
fn init_simple(
    y: &[f64],
    trend_code: u8,
    seasonal_code: u8,
    m: usize,
) -> (f64, f64, Vec<f64>) {
    let n = y.len();
    if n == 0 {
        return (0.0, if trend_code == COMP_MUL { 1.0 } else { 0.0 }, vec![]);
    }
    if seasonal_code == COMP_NONE || m <= 1 {
        let l0 = y[0];
        let b0 = if trend_code == COMP_ADD {
            if n >= 2 { y[1] - y[0] } else { 0.0 }
        } else if trend_code == COMP_MUL {
            if n >= 2 && y[0].abs() > 1e-12 {
                (y[1] / y[0]).clamp(0.5, 2.0)
            } else {
                1.0
            }
        } else {
            0.0
        };
        return (l0, b0, Vec::new());
    }

    let first_m = m.min(n);
    let l0 = y[..first_m].iter().sum::<f64>() / (first_m as f64);
    let b0 = if trend_code == COMP_ADD {
        if n >= 2 * m {
            let mut sum = 0.0;
            for i in 0..m {
                sum += (y[i + m] - y[i]) / (m as f64);
            }
            sum / (m as f64)
        } else if n >= 2 {
            (y[n - 1] - y[0]) / ((n - 1) as f64)
        } else {
            0.0
        }
    } else if trend_code == COMP_MUL {
        if n >= 2 * m {
            let s1: f64 = y[..m].iter().sum();
            let s2: f64 = y[m..2 * m].iter().sum();
            if s1.abs() > 1e-12 && s2 / s1 > 0.0 {
                (s2 / s1).powf(1.0 / (m as f64)).clamp(0.5, 2.0)
            } else {
                1.0
            }
        } else {
            1.0
        }
    } else {
        0.0
    };

    let mut s0 = vec![if seasonal_code == COMP_MUL { 1.0 } else { 0.0 }; m];
    if seasonal_code == COMP_ADD {
        for i in 0..first_m {
            s0[i] = y[i] - l0;
        }
        let mean_s = s0.iter().sum::<f64>() / (m as f64);
        for v in &mut s0 {
            *v -= mean_s;
        }
    } else {
        let denom = if l0.abs() > 1e-12 { l0 } else { 1.0 };
        for i in 0..first_m {
            let r = y[i] / denom;
            s0[i] = if r.is_finite() && r > 1e-6 { r } else { 1.0 };
        }
        let mean_s = s0.iter().sum::<f64>() / (m as f64);
        if mean_s.abs() > 1e-12 {
            for v in &mut s0 {
                *v /= mean_s;
            }
        }
    }

    (l0, b0, s0)
}

/// Hyndman et al. (FPP3 Section 2.6) heuristic initialization (matches statsmodels).
/// Automatically falls back to `init_simple` when `n` is too short.
fn init_heuristic(
    y: &[f64],
    trend_code: u8,
    seasonal_code: u8,
    m: usize,
) -> (f64, f64, Vec<f64>) {
    let n = y.len();
    if n < 10 {
        return init_simple(y, trend_code, seasonal_code, m);
    }

    let mut s0 = Vec::new();
    let trend_series: Vec<f64>;

    if seasonal_code != COMP_NONE && m > 1 {
        let half = m / 2;
        let min_obs = 10 + 2 * half;
        if n < 2 * m || n < min_obs {
            return init_simple(y, trend_code, seasonal_code, m);
        }
        let mut k_cycles = (n / m).min(5);
        let min_cycles = (min_obs + m - 1) / m;
        if k_cycles < min_cycles {
            k_cycles = min_cycles;
        }
        let len_sub = (k_cycles * m).min(n);
        let sub = &y[..len_sub];

        let mut ma = vec![f64::NAN; len_sub];
        if m % 2 == 1 {
            let mut acc: f64 = sub[..m].iter().sum();
            ma[half] = acc / (m as f64);
            for t in (half + 1)..(len_sub - half) {
                acc += sub[t + half] - sub[t - half - 1];
                ma[t] = acc / (m as f64);
            }
        } else {
            for t in half..(len_sub - half) {
                let mut acc = 0.5 * sub[t - half] + 0.5 * sub[t + half];
                for j in (t - half + 1)..(t + half) {
                    acc += sub[j];
                }
                ma[t] = acc / (m as f64);
            }
        }

        let mut phase_sum = vec![0.0_f64; m];
        let mut phase_cnt = vec![0_usize; m];
        for t in 0..len_sub {
            let mt = ma[t];
            if mt.is_finite() {
                let det = if seasonal_code == COMP_ADD {
                    sub[t] - mt
                } else if mt.abs() > 1e-12 {
                    sub[t] / mt
                } else {
                    f64::NAN
                };
                if det.is_finite() {
                    phase_sum[t % m] += det;
                    phase_cnt[t % m] += 1;
                }
            }
        }

        s0 = vec![if seasonal_code == COMP_MUL { 1.0 } else { 0.0 }; m];
        for p in 0..m {
            if phase_cnt[p] > 0 {
                s0[p] = phase_sum[p] / (phase_cnt[p] as f64);
            }
        }
        if seasonal_code == COMP_ADD {
            let mean_s = s0.iter().sum::<f64>() / (m as f64);
            for v in &mut s0 {
                *v -= mean_s;
            }
        } else {
            for v in &mut s0 {
                if !v.is_finite() || *v <= 1e-6 {
                    *v = 1.0;
                }
            }
            let mean_s = s0.iter().sum::<f64>() / (m as f64);
            if mean_s.abs() > 1e-12 {
                for v in &mut s0 {
                    *v /= mean_s;
                }
            }
        }

        trend_series = ma.into_iter().filter(|v| v.is_finite()).collect();
        if trend_series.len() < 10 {
            return init_simple(y, trend_code, seasonal_code, m);
        }
    } else {
        trend_series = y[..10].to_vec();
    }

    // OLS of first 10 points on [1, x], x = 1..=10
    let mut sy = 0.0_f64;
    let mut sxy = 0.0_f64;
    for k in 0..10 {
        let xk = (k + 1) as f64;
        let yk = trend_series[k];
        sy += yk;
        sxy += xk * yk;
    }
    let beta0 = (385.0 * sy - 55.0 * sxy) / 825.0;
    let beta1 = (10.0 * sxy - 55.0 * sy) / 825.0;

    let l0 = beta0;
    let b0 = match trend_code {
        COMP_ADD => beta1,
        COMP_MUL => {
            if beta0.abs() > 1e-12 {
                let r = 1.0 + beta1 / beta0;
                if r > 0.1 && r.is_finite() { r } else { 1.0 }
            } else {
                1.0
            }
        }
        _ => 0.0,
    };

    (l0, b0, s0)
}

/// Zero-allocation inner SSE evaluation using a ring buffer of length `m` for seasonals.
#[inline]
#[allow(clippy::too_many_arguments)]
fn ets_smooth_sse(
    y: &[f64],
    trend_code: u8,
    damped: bool,
    seasonal_code: u8,
    m: usize,
    alpha: f64,
    beta: f64,
    gamma: f64,
    phi: f64,
    l0: f64,
    b0: f64,
    s0: &[f64],
    s_ring: &mut [f64],
) -> f64 {
    let alphac = 1.0 - alpha;
    let betac = 1.0 - beta;
    let gammac = 1.0 - gamma;

    let mut lvl = l0;
    let mut trd = b0;
    let has_trend = trend_code != COMP_NONE;
    let has_seasonal = seasonal_code != COMP_NONE && m > 1;
    if has_seasonal {
        s_ring[..m].copy_from_slice(&s0[..m]);
    }

    let mut sse = 0.0_f64;

    if seasonal_code == COMP_NONE {
        if trend_code == COMP_NONE {
            for &yt in y {
                let err = yt - lvl;
                sse += err * err;
                lvl = alpha * yt + alphac * lvl;
            }
        } else if trend_code == COMP_ADD {
            for &yt in y {
                let bd = if damped { trd * phi } else { trd };
                let pred = lvl + bd;
                let err = yt - pred;
                sse += err * err;
                let next_lvl = alpha * yt + alphac * pred;
                trd = beta * (next_lvl - lvl) + betac * bd;
                lvl = next_lvl;
            }
        } else {
            for &yt in y {
                if trd <= 0.0 || lvl.abs() < 1e-12 {
                    return 1e300;
                }
                let bd = if damped { trd.powf(phi) } else { trd };
                let pred = lvl * bd;
                let err = yt - pred;
                sse += err * err;
                let next_lvl = alpha * yt + alphac * pred;
                let next_trd = beta * (next_lvl / lvl) + betac * bd;
                if !next_lvl.is_finite() || !next_trd.is_finite() || next_trd <= 0.0 {
                    return 1e300;
                }
                lvl = next_lvl;
                trd = next_trd;
            }
        }
    } else if seasonal_code == COMP_ADD {
        let mut idx = 0_usize;
        for &yt in y {
            let bd = if has_trend {
                apply_dampen(trd, phi, damped, trend_code)
            } else {
                0.0
            };
            let t_prev = apply_trend(lvl, bd, trend_code);
            let st = s_ring[idx];
            let pred = t_prev + st;
            let err = yt - pred;
            sse += err * err;

            let next_lvl = alpha * (yt - st) + alphac * t_prev;
            if has_trend {
                let next_trd = if trend_code == COMP_ADD {
                    beta * (next_lvl - lvl) + betac * bd
                } else {
                    if lvl.abs() < 1e-12 {
                        return 1e300;
                    }
                    beta * (next_lvl / lvl) + betac * bd
                };
                if !next_trd.is_finite() || (trend_code == COMP_MUL && next_trd <= 0.0) {
                    return 1e300;
                }
                trd = next_trd;
            }
            s_ring[idx] = gamma * (yt - t_prev) + gammac * st;
            lvl = next_lvl;

            idx += 1;
            if idx == m {
                idx = 0;
            }
        }
    } else {
        let mut idx = 0_usize;
        for &yt in y {
            let bd = if has_trend {
                apply_dampen(trd, phi, damped, trend_code)
            } else {
                0.0
            };
            let t_prev = apply_trend(lvl, bd, trend_code);
            let st = s_ring[idx];
            if st.abs() < 1e-12 || t_prev.abs() < 1e-12 {
                return 1e300;
            }
            let pred = t_prev * st;
            let err = yt - pred;
            sse += err * err;

            let next_lvl = alpha * (yt / st) + alphac * t_prev;
            if has_trend {
                let next_trd = if trend_code == COMP_ADD {
                    beta * (next_lvl - lvl) + betac * bd
                } else {
                    if lvl.abs() < 1e-12 {
                        return 1e300;
                    }
                    beta * (next_lvl / lvl) + betac * bd
                };
                if !next_trd.is_finite() || (trend_code == COMP_MUL && next_trd <= 0.0) {
                    return 1e300;
                }
                trd = next_trd;
            }
            let next_s = gamma * (yt / t_prev) + gammac * st;
            if !next_lvl.is_finite() || !next_s.is_finite() {
                return 1e300;
            }
            s_ring[idx] = next_s;
            lvl = next_lvl;

            idx += 1;
            if idx == m {
                idx = 0;
            }
        }
    }

    if sse.is_finite() { sse } else { 1e300 }
}

/// Reusable scratch buffers for exact O(n) reverse-mode adjoint evaluation of SSE & gradients.
struct AdjointScratch {
    lvl: Vec<f64>,
    trd: Vec<f64>,
    bd: Vec<f64>,
    p: Vec<f64>,
    s_used: Vec<f64>,
    yhat: Vec<f64>,
    s_ring: Vec<f64>,
    ds_ring: Vec<f64>,
}

impl AdjointScratch {
    fn new(n: usize, m: usize) -> Self {
        Self {
            lvl: vec![0.0; n + 1],
            trd: vec![0.0; n + 1],
            bd: vec![0.0; n],
            p: vec![0.0; n],
            s_used: vec![0.0; n],
            yhat: vec![0.0; n],
            s_ring: vec![0.0; m.max(1)],
            ds_ring: vec![0.0; m.max(1)],
        }
    }
}

/// Exact reverse-mode adjoint returning `(sse, d_alpha, d_beta, d_gamma, d_phi, d_l0, d_b0)`
/// and populating `scratch.ds_ring[..m]` with `d_s0[0..m]` in a single forward + backward pass.
#[allow(clippy::too_many_arguments)]
fn ets_sse_and_grad(
    y: &[f64],
    trend_code: u8,
    damped: bool,
    seasonal_code: u8,
    m: usize,
    alpha: f64,
    beta: f64,
    gamma: f64,
    phi: f64,
    l0: f64,
    b0: f64,
    s0: &[f64],
    sc: &mut AdjointScratch,
) -> (f64, f64, f64, f64, f64, f64, f64) {
    let n = y.len();
    let has_trend = trend_code != COMP_NONE;
    let has_seasonal = seasonal_code != COMP_NONE && m > 1;
    let alphac = 1.0 - alpha;
    let betac = 1.0 - beta;
    let gammac = 1.0 - gamma;

    sc.lvl[0] = l0;
    sc.trd[0] = b0;
    if has_seasonal {
        sc.s_ring[..m].copy_from_slice(&s0[..m]);
    }

    let mut sse = 0.0_f64;
    let mut idx = 0_usize;

    // ── Forward pass ──────────────────────────────────────────────────────────
    for t in 0..n {
        let yt = y[t];
        let l = sc.lvl[t];
        let b = sc.trd[t];
        let bd = if has_trend {
            if trend_code == COMP_MUL && b <= 0.0 {
                return (1e300, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            }
            apply_dampen(b, phi, damped, trend_code)
        } else {
            0.0
        };
        let p = apply_trend(l, bd, trend_code);
        let st = if has_seasonal { sc.s_ring[idx] } else { 0.0 };

        if seasonal_code == COMP_MUL && (st.abs() < 1e-12 || p.abs() < 1e-12) {
            return (1e300, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let yhat = match seasonal_code {
            COMP_ADD => p + st,
            COMP_MUL => p * st,
            _ => p,
        };
        let err = yt - yhat;
        sse += err * err;

        let l_next = match seasonal_code {
            COMP_ADD => alpha * (yt - st) + alphac * p,
            COMP_MUL => alpha * (yt / st) + alphac * p,
            _ => alpha * yt + alphac * p,
        };
        let b_next = if has_trend {
            if trend_code == COMP_ADD {
                beta * (l_next - l) + betac * bd
            } else {
                if l.abs() < 1e-12 {
                    return (1e300, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                }
                let bn = beta * (l_next / l) + betac * bd;
                if bn <= 0.0 || !bn.is_finite() {
                    return (1e300, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                }
                bn
            }
        } else {
            0.0
        };

        if has_seasonal {
            let s_next = if seasonal_code == COMP_ADD {
                gamma * (yt - p) + gammac * st
            } else {
                gamma * (yt / p) + gammac * st
            };
            if !s_next.is_finite() {
                return (1e300, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            }
            sc.s_used[t] = st;
            sc.s_ring[idx] = s_next;
            idx += 1;
            if idx == m {
                idx = 0;
            }
        }
        if !l_next.is_finite() {
            return (1e300, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        }

        sc.bd[t] = bd;
        sc.p[t] = p;
        sc.yhat[t] = yhat;
        sc.lvl[t + 1] = l_next;
        sc.trd[t + 1] = b_next;
    }

    if !sse.is_finite() {
        return (1e300, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }

    // ── Backward adjoint pass ─────────────────────────────────────────────────
    let mut adj_l = 0.0_f64;
    let mut adj_b = 0.0_f64;
    if has_seasonal {
        sc.ds_ring[..m].fill(0.0);
    }
    let mut g_alpha = 0.0_f64;
    let mut g_beta = 0.0_f64;
    let mut g_gamma = 0.0_f64;
    let mut g_phi = 0.0_f64;

    for t in (0..n).rev() {
        let yt = y[t];
        let l = sc.lvl[t];
        let l_next = sc.lvl[t + 1];
        let b = sc.trd[t];
        let bd = sc.bd[t];
        let p = sc.p[t];
        let st = if has_seasonal { sc.s_used[t] } else { 0.0 };
        let yhat = sc.yhat[t];
        let s_idx = if has_seasonal { t % m } else { 0 };

        let mut g_l_next = adj_l;
        let mut g_l = 0.0_f64;
        let mut g_bd = 0.0_f64;
        let mut g_p = 0.0_f64;
        let mut g_s = 0.0_f64;

        // Reverse Step 6: s_{t+m}
        if has_seasonal {
            let adj_s_out = sc.ds_ring[s_idx];
            if adj_s_out != 0.0 {
                if seasonal_code == COMP_ADD {
                    g_gamma += adj_s_out * ((yt - p) - st);
                    g_p += adj_s_out * (-gamma);
                    g_s += adj_s_out * gammac;
                } else {
                    g_gamma += adj_s_out * ((yt / p) - st);
                    g_p += adj_s_out * (-gamma * yt / (p * p));
                    g_s += adj_s_out * gammac;
                }
            }
        }

        // Reverse Step 5: b_{t+1}
        if has_trend && adj_b != 0.0 {
            if trend_code == COMP_ADD {
                g_beta += adj_b * ((l_next - l) - bd);
                g_l_next += adj_b * beta;
                g_l += adj_b * (-beta);
                g_bd += adj_b * betac;
            } else {
                g_beta += adj_b * ((l_next / l) - bd);
                g_l_next += adj_b * (beta / l);
                g_l += adj_b * (-beta * l_next / (l * l));
                g_bd += adj_b * betac;
            }
        }

        // Reverse Step 4: l_{t+1}
        if g_l_next != 0.0 {
            match seasonal_code {
                COMP_ADD => {
                    g_alpha += g_l_next * ((yt - st) - p);
                    g_p += g_l_next * alphac;
                    g_s += g_l_next * (-alpha);
                }
                COMP_MUL => {
                    g_alpha += g_l_next * ((yt / st) - p);
                    g_p += g_l_next * alphac;
                    g_s += g_l_next * (-alpha * yt / (st * st));
                }
                _ => {
                    g_alpha += g_l_next * (yt - p);
                    g_p += g_l_next * alphac;
                }
            }
        }

        // Reverse Step 3: yhat and squared error loss
        let g_yhat = 2.0 * (yhat - yt);
        match seasonal_code {
            COMP_ADD => {
                g_p += g_yhat;
                g_s += g_yhat;
            }
            COMP_MUL => {
                g_p += g_yhat * st;
                g_s += g_yhat * p;
            }
            _ => {
                g_p += g_yhat;
            }
        }

        // Reverse Step 2: p = apply_trend(l, bd)
        match trend_code {
            COMP_ADD => {
                g_l += g_p;
                g_bd += g_p;
            }
            COMP_MUL => {
                g_l += g_p * bd;
                g_bd += g_p * l;
            }
            _ => {
                g_l += g_p;
            }
        }

        // Reverse Step 1: bd = apply_dampen(b, phi)
        let g_b = match trend_code {
            COMP_ADD => {
                if damped {
                    g_phi += g_bd * b;
                    g_bd * phi
                } else {
                    g_bd
                }
            }
            COMP_MUL => {
                if damped {
                    g_phi += g_bd * bd * b.ln();
                    g_bd * (phi * bd / b)
                } else {
                    g_bd
                }
            }
            _ => 0.0,
        };

        adj_l = g_l;
        adj_b = g_b;
        if has_seasonal {
            sc.ds_ring[s_idx] = g_s;
        }
    }

    (sse, g_alpha, g_beta, g_gamma, g_phi, adj_l, adj_b)
}

/// Full forward pass returning fitted values, states, final states, and SSE.
struct EtsSmoothFull {
    fitted: Vec<f64>,
    level: Vec<f64>,
    trend: Vec<f64>,
    season: Vec<f64>,
    last_level: f64,
    last_trend: f64,
    last_season: Vec<f64>,
    sse: f64,
}

#[allow(clippy::too_many_arguments)]
fn ets_smooth_full(
    y: &[f64],
    trend_code: u8,
    damped: bool,
    seasonal_code: u8,
    m: usize,
    alpha: f64,
    beta: f64,
    gamma: f64,
    phi: f64,
    l0: f64,
    b0: f64,
    s0: &[f64],
) -> EtsSmoothFull {
    let n = y.len();
    let alphac = 1.0 - alpha;
    let betac = 1.0 - beta;
    let gammac = 1.0 - gamma;

    let has_trend = trend_code != COMP_NONE;
    let has_seasonal = seasonal_code != COMP_NONE && m > 1;

    let mut fitted = vec![0.0_f64; n];
    let mut level = vec![0.0_f64; n];
    let mut trend = vec![0.0_f64; n];
    let mut season = vec![0.0_f64; n];

    let mut s_all = if has_seasonal {
        let mut v = vec![0.0_f64; n + m];
        v[..m].copy_from_slice(&s0[..m]);
        v
    } else {
        Vec::new()
    };

    let mut lvl = l0;
    let mut trd = b0;
    let mut sse = 0.0_f64;

    for t in 0..n {
        let yt = y[t];
        let bd = if has_trend {
            apply_dampen(trd, phi, damped, trend_code)
        } else {
            0.0
        };
        let t_prev = apply_trend(lvl, bd, trend_code);

        let pred = match seasonal_code {
            COMP_ADD => t_prev + s_all[t],
            COMP_MUL => t_prev * s_all[t],
            _ => t_prev,
        };
        fitted[t] = pred;
        let err = yt - pred;
        sse += err * err;

        let next_lvl = match seasonal_code {
            COMP_ADD => alpha * (yt - s_all[t]) + alphac * t_prev,
            COMP_MUL => alpha * (yt / s_all[t]) + alphac * t_prev,
            _ => alpha * yt + alphac * t_prev,
        };

        if has_trend {
            trd = if trend_code == COMP_ADD {
                beta * (next_lvl - lvl) + betac * bd
            } else {
                beta * (next_lvl / lvl) + betac * bd
            };
            trend[t] = trd;
        }

        if has_seasonal {
            let next_s = if seasonal_code == COMP_ADD {
                gamma * (yt - t_prev) + gammac * s_all[t]
            } else {
                gamma * (yt / t_prev) + gammac * s_all[t]
            };
            s_all[t + m] = next_s;
            season[t] = next_s;
        }

        lvl = next_lvl;
        level[t] = lvl;
    }

    let last_season = if has_seasonal {
        s_all[n..(n + m)].to_vec()
    } else {
        Vec::new()
    };

    EtsSmoothFull {
        fitted,
        level,
        trend,
        season,
        last_level: lvl,
        last_trend: trd,
        last_season,
        sse,
    }
}

/// Projected box-constrained L-BFGS optimizer using exact analytical gradients,
/// with optional ETS coupled-constraint projection (`beta <= alpha`, `gamma <= 1 - alpha`).
#[allow(clippy::too_many_arguments)]
fn projected_lbfgs_exact<F>(
    x0: &[f64],
    lo: &[f64],
    hi: &[f64],
    coupled_idx: Option<(Option<usize>, Option<usize>, Option<usize>, f64)>,
    maxiter: usize,
    tol: f64,
    mut eval: F,
) -> (Vec<f64>, f64)
where
    F: FnMut(&[f64], Option<&mut [f64]>) -> f64,
{
    let d = x0.len();
    if d == 0 {
        return (Vec::new(), eval(x0, None));
    }

    let project_vec = |v: &mut [f64]| {
        for i in 0..d {
            v[i] = v[i].clamp(lo[i], hi[i]);
        }
        if let Some((a_idx, b_idx, g_idx, fixed_a)) = coupled_idx {
            let a_val = match a_idx {
                Some(ai) => v[ai],
                None => fixed_a,
            };
            if let Some(bi) = b_idx {
                if v[bi] > a_val {
                    if let Some(ai) = a_idx {
                        // Exact orthogonal projection onto beta <= alpha
                        let mid = 0.5 * (v[ai] + v[bi]);
                        v[ai] = mid.clamp(lo[ai], hi[ai]);
                        v[bi] = mid.clamp(lo[bi], v[ai].min(hi[bi]));
                    } else {
                        v[bi] = a_val.clamp(lo[bi], hi[bi]);
                    }
                }
            }
            let a_val2 = match a_idx {
                Some(ai) => v[ai],
                None => fixed_a,
            };
            if let Some(gi) = g_idx {
                if a_val2 + v[gi] > 1.0 {
                    if let Some(ai) = a_idx {
                        // Exact orthogonal projection onto alpha + gamma <= 1
                        let excess = 0.5 * (v[ai] + v[gi] - 1.0);
                        v[ai] = (v[ai] - excess).clamp(lo[ai], hi[ai]);
                        v[gi] = (1.0 - v[ai]).clamp(lo[gi], hi[gi]);
                        if let Some(bi) = b_idx {
                            if v[bi] > v[ai] {
                                v[bi] = v[ai].clamp(lo[bi], hi[bi]);
                            }
                        }
                    } else {
                        v[gi] = (1.0 - a_val2).clamp(lo[gi], hi[gi]);
                    }
                }
            }
        }
    };

    let mut x = x0.to_vec();
    project_vec(&mut x);
    let mut grad = vec![0.0_f64; d];
    let mut f = eval(&x, Some(&mut grad));
    let mut best_x = x.clone();
    let mut best_f = f;

    let m_mem = 12_usize;
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m_mem);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m_mem);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(m_mem);

    let mut x_new = vec![0.0_f64; d];
    let mut g_new = vec![0.0_f64; d];
    let mut active = vec![false; d];
    let mut q = vec![0.0_f64; d];
    let mut r = vec![0.0_f64; d];
    let mut dir = vec![0.0_f64; d];
    let mut alpha_hist = vec![0.0_f64; m_mem];

    for iter in 0..maxiter {
        let mut pg_inf = 0.0_f64;
        for i in 0..d {
            let at_lo = x[i] <= lo[i] + 1e-12 && grad[i] > 0.0;
            let at_hi = x[i] >= hi[i] - 1e-12 && grad[i] < 0.0;
            active[i] = at_lo || at_hi;
            if !active[i] {
                pg_inf = pg_inf.max(grad[i].abs());
            }
        }
        if pg_inf <= 1e-9 * f.abs().max(1.0).sqrt() {
            break;
        }

        // L-BFGS two-loop recursion restricted to free variables
        for i in 0..d {
            q[i] = if active[i] { 0.0 } else { grad[i] };
        }
        let k_hist = s_hist.len();
        for idx in (0..k_hist).rev() {
            let mut dot_sq = 0.0;
            for j in 0..d {
                if !active[j] {
                    dot_sq += s_hist[idx][j] * q[j];
                }
            }
            let a = rho_hist[idx] * dot_sq;
            alpha_hist[idx] = a;
            for j in 0..d {
                if !active[j] {
                    q[j] -= a * y_hist[idx][j];
                }
            }
        }

        let gamma_scale = if k_hist > 0 {
            let mut sy = 0.0;
            let mut yy = 0.0;
            for j in 0..d {
                if !active[j] {
                    sy += s_hist[k_hist - 1][j] * y_hist[k_hist - 1][j];
                    yy += y_hist[k_hist - 1][j] * y_hist[k_hist - 1][j];
                }
            }
            if yy > 1e-22 && sy > 0.0 {
                (sy / yy).clamp(1e-8, 1e6)
            } else {
                let g_norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
                if g_norm > 1.0 { 1.0 / g_norm } else { 1.0 }
            }
        } else {
            let g_norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
            if g_norm > 1.0 { 1.0 / g_norm } else { 1.0 }
        };

        for j in 0..d {
            r[j] = if active[j] { 0.0 } else { gamma_scale * q[j] };
        }
        for idx in 0..k_hist {
            let mut dot_yr = 0.0;
            for j in 0..d {
                if !active[j] {
                    dot_yr += y_hist[idx][j] * r[j];
                }
            }
            let b_val = rho_hist[idx] * dot_yr;
            let diff = alpha_hist[idx] - b_val;
            for j in 0..d {
                if !active[j] {
                    r[j] += diff * s_hist[idx][j];
                }
            }
        }

        let mut dg = 0.0;
        for j in 0..d {
            dir[j] = if active[j] { 0.0 } else { -r[j] };
            dg += dir[j] * grad[j];
        }
        if !dg.is_finite() || dg >= 0.0 {
            let mut pg_norm = 0.0;
            for j in 0..d {
                dir[j] = if active[j] { 0.0 } else { -grad[j] };
                pg_norm += dir[j] * dir[j];
            }
            pg_norm = pg_norm.sqrt();
            if pg_norm > 1.0 {
                for j in 0..d {
                    dir[j] /= pg_norm;
                }
            }
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
        }

        let max_dir = dir.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
        let mut step = if max_dir > 3.0 { 3.0 / max_dir } else { 1.0 };

        let c1 = 1e-4_f64;
        let mut accepted = false;
        let mut f_new = f;
        for _ in 0..32 {
            for j in 0..d {
                x_new[j] = x[j] + step * dir[j];
            }
            project_vec(&mut x_new);
            let mut actual_dg = 0.0;
            for j in 0..d {
                actual_dg += (x_new[j] - x[j]) * grad[j];
            }
            f_new = eval(&x_new, None);
            if f_new.is_finite() && f_new <= f + c1 * actual_dg.min(0.0) {
                accepted = true;
                break;
            }
            step *= 0.5;
        }

        if !accepted {
            let mut pg_norm = 0.0;
            for j in 0..d {
                dir[j] = if active[j] { 0.0 } else { -grad[j] };
                pg_norm += dir[j] * dir[j];
            }
            pg_norm = pg_norm.sqrt();
            if pg_norm > 0.0 {
                let mut sd_step = (1.0 / pg_norm).min(0.5);
                for _ in 0..25 {
                    for j in 0..d {
                        x_new[j] = x[j] + sd_step * dir[j];
                    }
                    project_vec(&mut x_new);
                    f_new = eval(&x_new, None);
                    if f_new.is_finite() && f_new < f {
                        accepted = true;
                        break;
                    }
                    sd_step *= 0.5;
                }
            }
            if !accepted {
                break;
            }
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
        }

        if f_new < best_f {
            best_f = f_new;
            best_x.copy_from_slice(&x_new);
        }

        let rel_impr = (f - f_new).abs() / f.abs().max(f_new.abs()).max(1.0);
        let _ = eval(&x_new, Some(&mut g_new));

        let mut s_vec = vec![0.0_f64; d];
        let mut y_vec = vec![0.0_f64; d];
        let mut sy = 0.0;
        for j in 0..d {
            s_vec[j] = x_new[j] - x[j];
            y_vec[j] = g_new[j] - grad[j];
            sy += s_vec[j] * y_vec[j];
        }

        if sy > 1e-18 {
            if s_hist.len() == m_mem {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / sy);
        }

        x.copy_from_slice(&x_new);
        f = f_new;
        grad.copy_from_slice(&g_new);

        if iter > 4 && rel_impr <= tol {
            break;
        }
    }

    (best_x, best_f)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub fn ets_fit_rs<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    trend_code: u8,
    damped: bool,
    seasonal_code: u8,
    seasonal_periods: usize,
    init_code: u8,
    optimized: bool,
    use_brute: bool,
    remove_bias: bool,
    fixed_alpha: Option<f64>,
    fixed_beta: Option<f64>,
    fixed_gamma: Option<f64>,
    fixed_phi: Option<f64>,
    known_l0: Option<f64>,
    known_b0: Option<f64>,
    known_s0: Option<Vec<f64>>,
    alpha_bounds: (f64, f64),
    beta_bounds: (f64, f64),
    gamma_bounds: (f64, f64),
    phi_bounds: (f64, f64),
    enforce_coupled_bounds: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let y_vec = y.as_array().to_vec();
    let n = y_vec.len();
    let has_trend = trend_code != COMP_NONE;
    let has_seasonal = seasonal_code != COMP_NONE && seasonal_periods > 1;
    let m = if has_seasonal { seasonal_periods } else { 0 };
    let eff_damped = has_trend && damped;

    let result = py.allow_threads(|| {
        // 1. Initial states
        let (init_l0, init_b0, init_s0) = match init_code {
            INIT_KNOWN => {
                let (hl0, hb0, hs0) = init_heuristic(&y_vec, trend_code, seasonal_code, m);
                let l0_v = known_l0.unwrap_or(hl0);
                let b0_v = if has_trend { known_b0.unwrap_or(hb0) } else { 0.0 };
                let s0_v = if has_seasonal {
                    if let Some(ref ks) = known_s0 {
                        if ks.len() == m {
                            ks.clone()
                        } else if ks.len() + 1 == m {
                            let mut full = ks.clone();
                            let sum_k: f64 = ks.iter().sum();
                            if seasonal_code == COMP_ADD {
                                full.push(-sum_k);
                            } else {
                                full.push(((m as f64) - sum_k).max(1e-6));
                            }
                            full
                        } else {
                            hs0
                        }
                    } else {
                        hs0
                    }
                } else {
                    Vec::new()
                };
                (l0_v, b0_v, s0_v)
            }
            INIT_SIMPLE => init_simple(&y_vec, trend_code, seasonal_code, m),
            _ => init_heuristic(&y_vec, trend_code, seasonal_code, m),
        };

        // Scale factors for initial state conditioning
        let y_mean = if n > 0 {
            y_vec.iter().sum::<f64>() / (n as f64)
        } else {
            0.0
        };
        let y_var = if n > 1 {
            y_vec.iter().map(|&v| (v - y_mean) * (v - y_mean)).sum::<f64>() / (n as f64)
        } else {
            1.0
        };
        let l_scale = y_var.sqrt().max(y_mean.abs() * 0.1).max(1.0);
        let b_scale = if trend_code == COMP_MUL {
            0.1
        } else {
            (l_scale / 5.0).max(1e-3)
        };
        let s_scale = if seasonal_code == COMP_MUL {
            0.2
        } else {
            l_scale
        };

        let def_alpha = fixed_alpha.unwrap_or(0.5_f64.clamp(alpha_bounds.0, alpha_bounds.1));
        let def_beta = if has_trend {
            fixed_beta.unwrap_or(0.1_f64.clamp(beta_bounds.0, beta_bounds.1.min(def_alpha)))
        } else {
            0.0
        };
        let def_gamma = if has_seasonal {
            fixed_gamma.unwrap_or(0.1_f64.clamp(gamma_bounds.0, gamma_bounds.1.min(1.0 - def_alpha)))
        } else {
            0.0
        };
        let def_phi = if eff_damped {
            fixed_phi.unwrap_or(0.98_f64.clamp(phi_bounds.0, phi_bounds.1))
        } else {
            1.0
        };

        let mut best_alpha = def_alpha;
        let mut best_beta = def_beta;
        let mut best_gamma = def_gamma;
        let mut best_phi = def_phi;
        let mut best_l0 = init_l0;
        let mut best_b0 = init_b0;
        let mut best_s0 = init_s0.clone();

        if optimized && n > 0 {
            let opt_alpha = fixed_alpha.is_none();
            let opt_beta = has_trend && fixed_beta.is_none();
            let opt_gamma = has_seasonal && fixed_gamma.is_none();
            let opt_phi = eff_damped && fixed_phi.is_none();
            let opt_init = init_code == INIT_ESTIMATED;

            let unpack = |v: &[f64], s0_buf: &mut [f64]| -> (f64, f64, f64, f64, f64, f64) {
                let mut idx = 0_usize;
                let a = if opt_alpha {
                    let val = v[idx];
                    idx += 1;
                    val
                } else {
                    fixed_alpha.unwrap()
                };
                let b = if !has_trend {
                    0.0
                } else if opt_beta {
                    let val = v[idx];
                    idx += 1;
                    val
                } else {
                    fixed_beta.unwrap()
                };
                let g = if !has_seasonal {
                    0.0
                } else if opt_gamma {
                    let val = v[idx];
                    idx += 1;
                    val
                } else {
                    fixed_gamma.unwrap()
                };
                let p = if !eff_damped {
                    1.0
                } else if opt_phi {
                    let val = v[idx];
                    idx += 1;
                    val
                } else {
                    fixed_phi.unwrap()
                };

                let l0_v;
                let b0_v;
                if opt_init {
                    l0_v = init_l0 + v[idx] * l_scale;
                    idx += 1;
                    if has_trend {
                        b0_v = init_b0 + v[idx] * b_scale;
                        idx += 1;
                    } else {
                        b0_v = 0.0;
                    }
                    if has_seasonal {
                        for j in 0..m {
                            s0_buf[j] = init_s0[j] + v[idx + j] * s_scale;
                        }
                    }
                } else {
                    l0_v = init_l0;
                    b0_v = init_b0;
                    if has_seasonal {
                        s0_buf[..m].copy_from_slice(&init_s0[..m]);
                    }
                }

                (a, b, g, p, l0_v, b0_v)
            };

            let mut lo = Vec::new();
            let mut hi = Vec::new();
            let mut alpha_opt_idx = None;
            let mut beta_opt_idx = None;
            let mut gamma_opt_idx = None;
            if opt_alpha {
                alpha_opt_idx = Some(lo.len());
                lo.push(alpha_bounds.0);
                hi.push(alpha_bounds.1);
            }
            if opt_beta {
                beta_opt_idx = Some(lo.len());
                lo.push(beta_bounds.0);
                hi.push(beta_bounds.1);
            }
            if opt_gamma {
                gamma_opt_idx = Some(lo.len());
                lo.push(gamma_bounds.0);
                hi.push(gamma_bounds.1);
            }
            if opt_phi {
                lo.push(phi_bounds.0);
                hi.push(phi_bounds.1);
            }
            if opt_init {
                lo.push(-25.0);
                hi.push(25.0);
                if has_trend {
                    if trend_code == COMP_MUL {
                        lo.push(((0.05 - init_b0) / b_scale).max(-25.0));
                        hi.push(25.0);
                    } else {
                        lo.push(-25.0);
                        hi.push(25.0);
                    }
                }
                if has_seasonal {
                    for j in 0..m {
                        if seasonal_code == COMP_MUL {
                            lo.push(((1e-4 - init_s0[j]) / s_scale).max(-25.0));
                            hi.push(25.0);
                        } else {
                            lo.push(-25.0);
                            hi.push(25.0);
                        }
                    }
                }
            }

            let coupled_idx = if enforce_coupled_bounds && (opt_beta || opt_gamma) {
                Some((alpha_opt_idx, beta_opt_idx, gamma_opt_idx, fixed_alpha.unwrap_or(0.5)))
            } else {
                None
            };

            let mut s_ring = vec![0.0_f64; m.max(1)];
            let mut top_seeds: Vec<(f64, Vec<f64>)> = Vec::new();
            if use_brute && (opt_alpha || opt_beta || opt_gamma || opt_phi) {
                let a_grid: &[f64] = if opt_alpha {
                    &[0.05, 0.2, 0.45, 0.7, 0.9, 0.98]
                } else {
                    &[fixed_alpha.unwrap_or(0.5)]
                };
                let b_grid: &[f64] = if opt_beta {
                    &[0.0, 0.05, 0.2, 0.5]
                } else {
                    &[0.0]
                };
                let g_grid: &[f64] = if opt_gamma {
                    &[0.0, 0.05, 0.2, 0.5]
                } else {
                    &[0.0]
                };
                let p_grid: &[f64] = if opt_phi {
                    &[0.85, 0.95, 0.99]
                } else {
                    &[0.98]
                };

                let mut s0_buf = init_s0.clone();
                let mut cand = vec![0.0_f64; lo.len()];
                for &ag in a_grid {
                    let a_clamped = ag.clamp(alpha_bounds.0, alpha_bounds.1);
                    for &bg in b_grid {
                        let b_val = if enforce_coupled_bounds {
                            (bg * a_clamped).clamp(beta_bounds.0, beta_bounds.1.min(a_clamped))
                        } else {
                            bg.clamp(beta_bounds.0, beta_bounds.1)
                        };
                        for &gg in g_grid {
                            let g_val = if enforce_coupled_bounds {
                                let g_max = gamma_bounds.1.min((1.0 - a_clamped).max(0.0));
                                (gg * (1.0 - a_clamped)).clamp(gamma_bounds.0.min(g_max), g_max)
                            } else {
                                gg.clamp(gamma_bounds.0, gamma_bounds.1)
                            };
                            for &pg in p_grid {
                                let mut idx = 0;
                                if opt_alpha {
                                    cand[idx] = a_clamped;
                                    idx += 1;
                                }
                                if opt_beta {
                                    cand[idx] = b_val;
                                    idx += 1;
                                }
                                if opt_gamma {
                                    cand[idx] = g_val;
                                    idx += 1;
                                }
                                if opt_phi {
                                    cand[idx] = pg.clamp(phi_bounds.0, phi_bounds.1);
                                    idx += 1;
                                }
                                for k in idx..cand.len() {
                                    cand[k] = 0.0;
                                }
                                let (a, b, g, p, l0_v, b0_v) = unpack(&cand, &mut s0_buf);
                                let sse = ets_smooth_sse(
                                    &y_vec,
                                    trend_code,
                                    eff_damped,
                                    seasonal_code,
                                    m,
                                    a,
                                    b,
                                    g,
                                    p,
                                    l0_v,
                                    b0_v,
                                    &s0_buf,
                                    &mut s_ring,
                                );
                                if sse.is_finite() && sse < 1e200 {
                                    if top_seeds.len() < 3 {
                                        top_seeds.push((sse, cand.clone()));
                                        top_seeds.sort_by(|x, y| x.0.total_cmp(&y.0));
                                    } else if sse < top_seeds[2].0 {
                                        top_seeds[2] = (sse, cand.clone());
                                        top_seeds.sort_by(|x, y| x.0.total_cmp(&y.0));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if top_seeds.is_empty() {
                let mut seed = vec![0.0_f64; lo.len()];
                let mut idx = 0;
                if opt_alpha {
                    seed[idx] = 0.3_f64.clamp(alpha_bounds.0, alpha_bounds.1);
                    idx += 1;
                }
                if opt_beta {
                    seed[idx] = 0.05_f64.clamp(beta_bounds.0, beta_bounds.1);
                    idx += 1;
                }
                if opt_gamma {
                    seed[idx] = 0.1_f64.clamp(gamma_bounds.0, gamma_bounds.1);
                    idx += 1;
                }
                if opt_phi {
                    seed[idx] = 0.95_f64.clamp(phi_bounds.0, phi_bounds.1);
                }
                top_seeds.push((f64::INFINITY, seed));
            }

            let sse_scale = ((n.max(1) as f64) * l_scale * l_scale).max(1.0);
            let inv_sse_scale = 1.0 / sse_scale;
            let mut best_obj = f64::INFINITY;
            let mut best_vec = top_seeds[0].1.clone();
            let mut s0_buf = init_s0.clone();
            let mut scratch = AdjointScratch::new(n, m);

            let run_opt = |x0: &[f64],
                           maxiter: usize,
                           tol: f64,
                           s0_b: &mut Vec<f64>,
                           sr: &mut Vec<f64>,
                           sc: &mut AdjointScratch|
             -> (Vec<f64>, f64) {
                projected_lbfgs_exact(
                    x0,
                    &lo,
                    &hi,
                    coupled_idx,
                    maxiter,
                    tol,
                    |v, g_opt| {
                        let (a, b, g, p, l0_v, b0_v) = unpack(v, s0_b);
                        if let Some(g_out) = g_opt {
                            let (sse, ga, gb, gg, gp, gl0, gb0) = ets_sse_and_grad(
                                &y_vec,
                                trend_code,
                                eff_damped,
                                seasonal_code,
                                m,
                                a,
                                b,
                                g,
                                p,
                                l0_v,
                                b0_v,
                                s0_b,
                                sc,
                            );
                            if sse >= 1e200 {
                                g_out.fill(0.0);
                                return 1e200;
                            }

                            let mut idx = 0_usize;
                            if opt_alpha {
                                g_out[idx] = ga * inv_sse_scale;
                                idx += 1;
                            }
                            if opt_beta {
                                g_out[idx] = gb * inv_sse_scale;
                                idx += 1;
                            }
                            if opt_gamma {
                                g_out[idx] = gg * inv_sse_scale;
                                idx += 1;
                            }
                            if opt_phi {
                                g_out[idx] = gp * inv_sse_scale;
                                idx += 1;
                            }
                            if opt_init {
                                g_out[idx] = gl0 * l_scale * inv_sse_scale;
                                idx += 1;
                                if has_trend {
                                    g_out[idx] = gb0 * b_scale * inv_sse_scale;
                                    idx += 1;
                                }
                                if has_seasonal {
                                    for j in 0..m {
                                        g_out[idx + j] = sc.ds_ring[j] * s_scale * inv_sse_scale;
                                    }
                                }
                            }
                            sse * inv_sse_scale
                        } else {
                            let sse = ets_smooth_sse(
                                &y_vec,
                                trend_code,
                                eff_damped,
                                seasonal_code,
                                m,
                                a,
                                b,
                                g,
                                p,
                                l0_v,
                                b0_v,
                                s0_b,
                                sr,
                            );
                            if sse >= 1e200 { 1e200 } else { sse * inv_sse_scale }
                        }
                    },
                )
            };

            let n_starts = if use_brute { top_seeds.len().min(3) } else { 1 };
            for seed_idx in 0..n_starts {
                let (opt_v, opt_f) = run_opt(
                    &top_seeds[seed_idx].1,
                    200,
                    1e-12,
                    &mut s0_buf,
                    &mut s_ring,
                    &mut scratch,
                );
                if opt_f < best_obj {
                    best_obj = opt_f;
                    best_vec = opt_v;
                }
            }

            let mut final_s0 = init_s0.clone();
            let (a, b, g, p, l0_v, b0_v) = unpack(&best_vec, &mut final_s0);
            best_alpha = a;
            best_beta = b;
            best_gamma = g;
            best_phi = p;
            best_l0 = l0_v;
            best_b0 = b0_v;
            best_s0 = final_s0;
        }

        let mut full = ets_smooth_full(
            &y_vec,
            trend_code,
            eff_damped,
            seasonal_code,
            m,
            best_alpha,
            best_beta,
            best_gamma,
            best_phi,
            best_l0,
            best_b0,
            &best_s0,
        );

        let mut resid = vec![0.0_f64; n];
        let mut mean_resid = 0.0_f64;
        for t in 0..n {
            let r = y_vec[t] - full.fitted[t];
            resid[t] = r;
            mean_resid += r;
        }
        if n > 0 {
            mean_resid /= n as f64;
        }

        let bias = if remove_bias && mean_resid.is_finite() {
            for t in 0..n {
                full.fitted[t] += mean_resid;
                resid[t] -= mean_resid;
            }
            mean_resid
        } else {
            0.0
        };

        let k = (if has_seasonal { m } else { 0 })
            + (if has_trend { 2 } else { 0 })
            + 2
            + (if eff_damped { 1 } else { 0 });
        let n_f = n as f64;
        let k_f = k as f64;
        let (aic, aicc, bic) = if n > 0 && full.sse.is_finite() {
            let mse = (full.sse / n_f).max(1e-300);
            let aic_v = n_f * mse.ln() + 2.0 * k_f;
            let bic_v = n_f * mse.ln() + k_f * n_f.ln();
            let dof_eff = n_f - k_f - 3.0;
            let aicc_v = if dof_eff > 0.0 {
                aic_v + (2.0 * (k_f + 2.0) * (k_f + 3.0)) / dof_eff
            } else {
                f64::INFINITY
            };
            (aic_v, aicc_v, bic_v)
        } else {
            (f64::NAN, f64::NAN, f64::NAN)
        };

        let ok = full.sse.is_finite() && full.last_level.is_finite();
        (
            full,
            resid,
            bias,
            best_alpha,
            best_beta,
            best_gamma,
            best_phi,
            best_l0,
            best_b0,
            best_s0,
            aic,
            aicc,
            bic,
            k,
            ok,
        )
    });

    let (
        full,
        resid,
        bias,
        alpha,
        beta,
        gamma,
        phi,
        l0,
        b0,
        s0,
        aic,
        aicc,
        bic,
        k,
        ok,
    ) = result;

    let d = PyDict::new(py);
    d.set_item("fittedvalues", Array1::from(full.fitted).into_pyarray(py))?;
    d.set_item("resid", Array1::from(resid).into_pyarray(py))?;
    d.set_item("level", Array1::from(full.level).into_pyarray(py))?;
    d.set_item("trend", Array1::from(full.trend).into_pyarray(py))?;
    d.set_item("season", Array1::from(full.season).into_pyarray(py))?;
    d.set_item("last_level", full.last_level)?;
    d.set_item("last_trend", full.last_trend)?;
    d.set_item("last_season", Array1::from(full.last_season).into_pyarray(py))?;
    d.set_item("smoothing_level", alpha)?;
    d.set_item("smoothing_trend", if has_trend { Some(beta) } else { None })?;
    d.set_item("smoothing_seasonal", if has_seasonal { Some(gamma) } else { None })?;
    d.set_item("damping_trend", if eff_damped { Some(phi) } else { None })?;
    d.set_item("initial_level", l0)?;
    d.set_item("initial_trend", if has_trend { Some(b0) } else { None })?;
    d.set_item("initial_seasons", Array1::from(s0).into_pyarray(py))?;
    d.set_item("sse", full.sse)?;
    d.set_item("aic", aic)?;
    d.set_item("aicc", aicc)?;
    d.set_item("bic", bic)?;
    d.set_item("k", k)?;
    d.set_item("bias", bias)?;
    d.set_item("ok", ok)?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub fn ets_forecast_rs<'py>(
    py: Python<'py>,
    last_level: f64,
    last_trend: f64,
    last_season: PyReadonlyArray1<'py, f64>,
    trend_code: u8,
    seasonal_code: u8,
    damped: bool,
    phi: f64,
    bias: f64,
    h: usize,
) -> Bound<'py, PyArray1<f64>> {
    let s_tail = last_season.as_array().to_vec();
    let m = s_tail.len();
    let has_trend = trend_code != COMP_NONE;
    let has_seasonal = seasonal_code != COMP_NONE && m > 0;
    let eff_damped = has_trend && damped;

    let out = py.allow_threads(|| {
        let mut fc = vec![0.0_f64; h];
        let mut phi_pow = 1.0_f64;
        let mut phi_sum = 0.0_f64;

        for j in 0..h {
            let ph = if eff_damped {
                phi_pow *= phi;
                phi_sum += phi_pow;
                phi_sum
            } else {
                (j + 1) as f64
            };

            let t_val = match trend_code {
                COMP_ADD => last_level + ph * last_trend,
                COMP_MUL => last_level * last_trend.powf(ph),
                _ => last_level,
            };

            let mut val = if has_seasonal {
                let sj = s_tail[j % m];
                if seasonal_code == COMP_ADD {
                    t_val + sj
                } else {
                    t_val * sj
                }
            } else {
                t_val
            };
            val += bias;
            fc[j] = val;
        }
        fc
    });

    Array1::from(out).into_pyarray(py)
}
