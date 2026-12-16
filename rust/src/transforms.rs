use ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;

#[inline]
fn linear_quantile(sorted: &[f64], q: f64) -> f64 {
    let k = sorted.len();
    if k == 0 {
        return f64::NAN;
    }
    if k == 1 {
        return sorted[0];
    }
    let idx = q.clamp(0.0, 1.0) * ((k - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

#[inline]
fn shift_slice_bounds(n: usize, t: usize, shift: isize) -> Option<usize> {
    let src = (t as isize) - shift;
    if src < 0 || (src as usize) >= n {
        None
    } else {
        Some(src as usize)
    }
}

#[inline]
fn window_stat(slice: &[f64], kind: u8, min_periods: usize, quantile: f64) -> f64 {
    match kind {
        0 => {
            // mean
            let mut sum = 0.0_f64;
            let mut cnt = 0_usize;
            for &v in slice {
                if !v.is_nan() {
                    sum += v;
                    cnt += 1;
                }
            }
            if cnt >= min_periods && cnt > 0 {
                sum / (cnt as f64)
            } else {
                f64::NAN
            }
        }
        1 => {
            // sample std (ddof=1)
            let mut sum = 0.0_f64;
            let mut cnt = 0_usize;
            for &v in slice {
                if !v.is_nan() {
                    sum += v;
                    cnt += 1;
                }
            }
            let req = min_periods.max(2);
            if cnt < req {
                return f64::NAN;
            }
            let mean = sum / (cnt as f64);
            let mut ss = 0.0_f64;
            for &v in slice {
                if !v.is_nan() {
                    let d = v - mean;
                    ss += d * d;
                }
            }
            (ss / ((cnt - 1) as f64)).sqrt()
        }
        2 => {
            // min
            let mut mn = f64::INFINITY;
            let mut cnt = 0_usize;
            for &v in slice {
                if !v.is_nan() {
                    if v < mn {
                        mn = v;
                    }
                    cnt += 1;
                }
            }
            if cnt >= min_periods && cnt > 0 {
                mn
            } else {
                f64::NAN
            }
        }
        3 => {
            // max
            let mut mx = f64::NEG_INFINITY;
            let mut cnt = 0_usize;
            for &v in slice {
                if !v.is_nan() {
                    if v > mx {
                        mx = v;
                    }
                    cnt += 1;
                }
            }
            if cnt >= min_periods && cnt > 0 {
                mx
            } else {
                f64::NAN
            }
        }
        4 => {
            // quantile
            let mut vals: Vec<f64> = slice.iter().copied().filter(|v| !v.is_nan()).collect();
            if vals.len() < min_periods || vals.is_empty() {
                return f64::NAN;
            }
            vals.sort_by(|a, b| a.total_cmp(b));
            linear_quantile(&vals, quantile)
        }
        _ => f64::NAN,
    }
}

fn build_shifted(data: &[f64], shift: isize) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    for t in 0..n {
        if let Some(src) = shift_slice_bounds(n, t, shift) {
            out[t] = data[src];
        }
    }
    out
}

fn rolling_series_core(
    data: &[f64],
    kind: u8,
    window: usize,
    shift: usize,
    min_periods: usize,
    quantile: f64,
    is_forecast: bool,
) -> Vec<f64> {
    let n = data.len();
    if window == 0 || n == 0 {
        return vec![f64::NAN; n];
    }
    let eff_shift = if is_forecast {
        (shift as isize) - 1
    } else {
        shift as isize
    };
    let shifted = build_shifted(data, eff_shift);
    let mut out = vec![f64::NAN; n];
    for t in 0..n {
        let start = (t + 1).saturating_sub(window);
        out[t] = window_stat(&shifted[start..=t], kind, min_periods, quantile);
    }
    out
}

fn expanding_series_core(
    data: &[f64],
    kind: u8,
    shift: usize,
    quantile: f64,
    is_forecast: bool,
) -> Vec<f64> {
    let n = data.len();
    if n == 0 {
        return Vec::new();
    }
    let eff_shift = if is_forecast {
        (shift as isize) - 1
    } else {
        shift as isize
    };
    let shifted = build_shifted(data, eff_shift);
    let mut out = vec![f64::NAN; n];

    match kind {
        0 => {
            // expanding mean
            let mut sum = 0.0_f64;
            let mut cnt = 0_usize;
            for t in 0..n {
                let v = shifted[t];
                if !v.is_nan() {
                    sum += v;
                    cnt += 1;
                }
                if cnt >= 1 {
                    out[t] = sum / (cnt as f64);
                }
            }
        }
        1 => {
            // expanding std (Welford, ddof=1)
            let mut cnt = 0_usize;
            let mut mean = 0.0_f64;
            let mut m2 = 0.0_f64;
            for t in 0..n {
                let v = shifted[t];
                if !v.is_nan() {
                    cnt += 1;
                    let delta = v - mean;
                    mean += delta / (cnt as f64);
                    let delta2 = v - mean;
                    m2 += delta * delta2;
                }
                if cnt >= 2 {
                    out[t] = (m2 / ((cnt - 1) as f64)).sqrt();
                }
            }
        }
        2 => {
            // expanding quantile (sorted insertion)
            let mut sorted: Vec<f64> = Vec::with_capacity(n);
            for t in 0..n {
                let v = shifted[t];
                if !v.is_nan() {
                    let pos = sorted.partition_point(|x| x < &v);
                    sorted.insert(pos, v);
                }
                if !sorted.is_empty() {
                    out[t] = linear_quantile(&sorted, quantile);
                }
            }
        }
        _ => {}
    }
    out
}

#[inline]
pub fn rolling_last_core(
    data: &[f64],
    kind: u8,
    window: usize,
    shift: usize,
    min_periods: usize,
    quantile: f64,
    is_forecast: bool,
) -> f64 {
    let n = data.len();
    if window == 0 || n == 0 {
        return f64::NAN;
    }
    let eff_shift = if is_forecast {
        (shift as isize) - 1
    } else {
        shift as isize
    };
    if eff_shift < 0 {
        // Negative shift shifts future values backward, so the last element is NaN
        return f64::NAN;
    }
    let end = n.saturating_sub(eff_shift as usize);
    if end == 0 {
        return f64::NAN;
    }
    let start = end.saturating_sub(window);
    window_stat(&data[start..end], kind, min_periods, quantile)
}

#[inline]
pub fn expanding_last_core(
    data: &[f64],
    kind: u8,
    shift: usize,
    quantile: f64,
    is_forecast: bool,
) -> f64 {
    let n = data.len();
    if n == 0 {
        return f64::NAN;
    }
    let eff_shift = if is_forecast {
        (shift as isize) - 1
    } else {
        shift as isize
    };
    if eff_shift < 0 {
        return f64::NAN;
    }
    let end = n.saturating_sub(eff_shift as usize);
    if end == 0 {
        return f64::NAN;
    }
    let slice = &data[..end];
    match kind {
        0 => window_stat(slice, 0, 1, 0.0),
        1 => window_stat(slice, 1, 2, 0.0),
        2 => window_stat(slice, 4, 1, quantile),
        _ => f64::NAN,
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn rolling_series_rs<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
    kind: u8,
    window: usize,
    shift: usize,
    min_periods: usize,
    quantile: f64,
    is_forecast: bool,
) -> Bound<'py, PyArray1<f64>> {
    let d_vec = data.as_array().to_vec();
    let res = py.allow_threads(|| {
        rolling_series_core(&d_vec, kind, window, shift, min_periods, quantile, is_forecast)
    });
    Array1::from(res).into_pyarray(py)
}

#[pyfunction]
pub fn expanding_series_rs<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
    kind: u8,
    shift: usize,
    quantile: f64,
    is_forecast: bool,
) -> Bound<'py, PyArray1<f64>> {
    let d_vec = data.as_array().to_vec();
    let res = py.allow_threads(|| expanding_series_core(&d_vec, kind, shift, quantile, is_forecast));
    Array1::from(res).into_pyarray(py)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn rolling_last_rs(
    data: PyReadonlyArray1<'_, f64>,
    kind: u8,
    window: usize,
    shift: usize,
    min_periods: usize,
    quantile: f64,
    is_forecast: bool,
) -> f64 {
    let arr = data.as_array();
    if let Some(sl) = arr.as_slice() {
        rolling_last_core(sl, kind, window, shift, min_periods, quantile, is_forecast)
    } else {
        let v = arr.to_vec();
        rolling_last_core(&v, kind, window, shift, min_periods, quantile, is_forecast)
    }
}

#[pyfunction]
pub fn expanding_last_rs(
    data: PyReadonlyArray1<'_, f64>,
    kind: u8,
    shift: usize,
    quantile: f64,
    is_forecast: bool,
) -> f64 {
    let arr = data.as_array();
    if let Some(sl) = arr.as_slice() {
        expanding_last_core(sl, kind, shift, quantile, is_forecast)
    } else {
        let v = arr.to_vec();
        expanding_last_core(&v, kind, shift, quantile, is_forecast)
    }
}

/// Evaluate per-series lag and lag-transform features across N series in parallel.
/// specs: Vec<(kind_code, window_size, shift, min_samples, quantile)>
/// kind_code: 0=rolling_mean, 1=rolling_std, 2=rolling_min, 3=rolling_max, 4=rolling_quantile,
///            5=expanding_mean, 6=expanding_std, 7=expanding_quantile
#[pyfunction]
pub fn panel_step_features_rs<'py>(
    py: Python<'py>,
    history_2d: PyReadonlyArray2<'py, f64>,
    lags: Vec<usize>,
    specs: Vec<(u8, usize, usize, usize, f64)>,
) -> Bound<'py, PyArray2<f64>> {
    let hist = history_2d.as_array().to_owned();

    let out = py.allow_threads(|| {
        let n_series = hist.nrows();
        let t_curr = hist.ncols();
        let n_lags = lags.len();
        let n_tf = specs.len();
        let n_cols = n_lags + n_tf;

        let rows: Vec<Vec<f64>> = (0..n_series)
            .into_par_iter()
            .map(|s| {
                let row_view = hist.row(s);
                let row_slice = row_view.as_slice();
                let owned;
                let sl = match row_slice {
                    Some(sl) => sl,
                    None => {
                        owned = row_view.to_vec();
                        &owned
                    }
                };
                let mut r_out = Vec::with_capacity(n_cols);
                for &lg in &lags {
                    if lg > 0 && lg <= t_curr {
                        r_out.push(sl[t_curr - lg]);
                    } else {
                        r_out.push(f64::NAN);
                    }
                }
                for &(kind_code, win, shift, min_s, q) in &specs {
                    let val = if kind_code < 5 {
                        rolling_last_core(sl, kind_code, win, shift, min_s, q, true)
                    } else {
                        expanding_last_core(sl, kind_code - 5, shift, q, true)
                    };
                    r_out.push(val);
                }
                r_out
            })
            .collect();

        let mut flat = Vec::with_capacity(n_series * n_cols);
        for r in rows {
            flat.extend_from_slice(&r);
        }
        Array2::from_shape_vec((n_series, n_cols), flat).unwrap()
    });

    out.into_pyarray(py)
}

/// Zero-copy variant of `panel_step_features_rs` that operates on the prefix `&row[..t_curr]`
/// of a preallocated contiguous `(N, T_max)` history buffer without cloning `history_2d`.
#[pyfunction]
pub fn panel_step_features_window_rs<'py>(
    py: Python<'py>,
    history_2d: PyReadonlyArray2<'py, f64>,
    t_curr: usize,
    lags: Vec<usize>,
    specs: Vec<(u8, usize, usize, usize, f64)>,
) -> Bound<'py, PyArray2<f64>> {
    let view = history_2d.as_array();
    let n_series = view.nrows();
    let stride_cols = view.ncols();
    let eff_t = t_curr.min(stride_cols);
    let n_lags = lags.len();
    let n_tf = specs.len();
    let n_cols = n_lags + n_tf;

    if let Some(flat_hist) = view.as_slice() {
        let mut flat_out = vec![0.0_f64; n_series * n_cols];
        if n_cols > 0 && n_series > 0 {
            py.allow_threads(|| {
                flat_out
                    .par_chunks_mut(n_cols)
                    .enumerate()
                    .for_each(|(s, r_out)| {
                        let row_start = s * stride_cols;
                        let sl = &flat_hist[row_start..(row_start + eff_t)];
                        for (idx, &lg) in lags.iter().enumerate() {
                            r_out[idx] = if lg > 0 && lg <= eff_t {
                                sl[eff_t - lg]
                            } else {
                                f64::NAN
                            };
                        }
                        for (idx, &(kind_code, win, shift, min_s, q)) in specs.iter().enumerate() {
                            r_out[n_lags + idx] = if kind_code < 5 {
                                rolling_last_core(sl, kind_code, win, shift, min_s, q, true)
                            } else {
                                expanding_last_core(sl, kind_code - 5, shift, q, true)
                            };
                        }
                    });
            });
        }
        return Array2::from_shape_vec((n_series, n_cols), flat_out)
            .unwrap()
            .into_pyarray(py);
    }

    // Fallback for non-contiguous arrays
    let owned = view.to_owned();
    let mut flat_out = vec![0.0_f64; n_series * n_cols];
    if n_cols > 0 && n_series > 0 {
        py.allow_threads(|| {
            let flat_hist = owned.as_slice().unwrap();
            flat_out
                .par_chunks_mut(n_cols)
                .enumerate()
                .for_each(|(s, r_out)| {
                    let row_start = s * stride_cols;
                    let sl = &flat_hist[row_start..(row_start + eff_t)];
                    for (idx, &lg) in lags.iter().enumerate() {
                        r_out[idx] = if lg > 0 && lg <= eff_t {
                            sl[eff_t - lg]
                        } else {
                            f64::NAN
                        };
                    }
                    for (idx, &(kind_code, win, shift, min_s, q)) in specs.iter().enumerate() {
                        r_out[n_lags + idx] = if kind_code < 5 {
                            rolling_last_core(sl, kind_code, win, shift, min_s, q, true)
                        } else {
                            expanding_last_core(sl, kind_code - 5, shift, q, true)
                        };
                    }
                });
        });
    }
    Array2::from_shape_vec((n_series, n_cols), flat_out)
        .unwrap()
        .into_pyarray(py)
}

/// Evaluate cross-series lag and lag-transform features for a single forecast step across all series
/// in one zero-copy Rust call (used by `ml_multi_forecaster` and `ml_multi_output_forecaster`).
/// `lag_pairs`: Vec<(series_idx, lag)>
/// `tf_specs`: Vec<(series_idx, kind_code, window_size, shift, min_samples, quantile)>
#[pyfunction]
pub fn multi_step_features_rs<'py>(
    py: Python<'py>,
    history_2d: PyReadonlyArray2<'py, f64>,
    t_curr: usize,
    lag_pairs: Vec<(usize, usize)>,
    tf_specs: Vec<(usize, u8, usize, usize, usize, f64)>,
) -> Bound<'py, PyArray1<f64>> {
    let view = history_2d.as_array();
    let n_series = view.nrows();
    let stride_cols = view.ncols();
    let eff_t = t_curr.min(stride_cols);
    let n_lags = lag_pairs.len();
    let n_tf = tf_specs.len();

    let compute = |flat_hist: &[f64]| -> Vec<f64> {
        let mut out = vec![f64::NAN; n_lags + n_tf];
        for (idx, &(s_idx, lg)) in lag_pairs.iter().enumerate() {
            if s_idx < n_series && lg > 0 && lg <= eff_t {
                out[idx] = flat_hist[s_idx * stride_cols + (eff_t - lg)];
            }
        }
        for (idx, &(s_idx, kind_code, win, shift, min_s, q)) in tf_specs.iter().enumerate() {
            if s_idx < n_series {
                let row_start = s_idx * stride_cols;
                let sl = &flat_hist[row_start..(row_start + eff_t)];
                out[n_lags + idx] = if kind_code < 5 {
                    rolling_last_core(sl, kind_code, win, shift, min_s, q, true)
                } else {
                    expanding_last_core(sl, kind_code - 5, shift, q, true)
                };
            }
        }
        out
    };

    let out = if let Some(flat_hist) = view.as_slice() {
        py.allow_threads(|| compute(flat_hist))
    } else {
        let owned = view.to_owned();
        py.allow_threads(|| compute(owned.as_slice().unwrap()))
    };

    Array1::from(out).into_pyarray(py)
}

/// Batch-compute full training lag and lag-transform feature tensors across `N` series in parallel.
/// Input `series_2d`: shape `(N, T)` (each row is one series).
/// Output: shape `(N, T, n_lags + n_tf)`.
#[pyfunction]
pub fn panel_build_features_rs<'py>(
    py: Python<'py>,
    series_2d: PyReadonlyArray2<'py, f64>,
    lags: Vec<usize>,
    specs: Vec<(u8, usize, usize, usize, f64)>,
) -> Bound<'py, PyArray3<f64>> {
    let owned = series_2d.as_array().to_owned();
    let n_series = owned.nrows();
    let t_len = owned.ncols();
    let n_lags = lags.len();
    let n_tf = specs.len();
    let n_cols = n_lags + n_tf;

    let mut flat_out = vec![f64::NAN; n_series * t_len * n_cols];
    if n_cols > 0 && t_len > 0 && n_series > 0 {
        py.allow_threads(|| {
            let flat_in = owned.as_slice().unwrap();
            flat_out
                .par_chunks_mut(t_len * n_cols)
                .enumerate()
                .for_each(|(s, s_out)| {
                    let row = &flat_in[(s * t_len)..((s + 1) * t_len)];
                    for (j, &lg) in lags.iter().enumerate() {
                        if lg > 0 && lg < t_len {
                            for t in lg..t_len {
                                s_out[t * n_cols + j] = row[t - lg];
                            }
                        }
                    }
                    for (j, &(kind_code, win, shift, min_s, q)) in specs.iter().enumerate() {
                        let col_vals = if kind_code < 5 {
                            rolling_series_core(row, kind_code, win, shift, min_s, q, false)
                        } else {
                            expanding_series_core(row, kind_code - 5, shift, q, false)
                        };
                        let col_idx = n_lags + j;
                        for (t, &v) in col_vals.iter().enumerate() {
                            s_out[t * n_cols + col_idx] = v;
                        }
                    }
                });
        });
    }

    Array3::from_shape_vec((n_series, t_len, n_cols), flat_out)
        .unwrap()
        .into_pyarray(py)
}

#[pyfunction]
pub fn seasonal_diff_rs<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
    seasonal_period: usize,
) -> Bound<'py, PyArray1<f64>> {
    let arr = data.as_array().to_vec();
    let res = py.allow_threads(|| {
        if seasonal_period == 0 {
            return arr;
        }
        let n = arr.len();
        let mut out = vec![f64::NAN; n];
        for i in seasonal_period..n {
            out[i] = arr[i] - arr[i - seasonal_period];
        }
        out
    });
    Array1::from(res).into_pyarray(py)
}

#[pyfunction]
pub fn invert_seasonal_diff_rs<'py>(
    py: Python<'py>,
    orig_data: PyReadonlyArray1<'py, f64>,
    diff_data: PyReadonlyArray1<'py, f64>,
    seasonal_period: usize,
) -> Bound<'py, PyArray1<f64>> {
    let orig = orig_data.as_array().to_vec();
    let diff = diff_data.as_array().to_vec();
    let res = py.allow_threads(|| {
        if seasonal_period == 0 || orig.is_empty() {
            return diff;
        }
        let start = orig.len().saturating_sub(seasonal_period);
        let mut buf = orig[start..].to_vec();
        let m = buf.len();
        for (i, &dv) in diff.iter().enumerate() {
            let val = dv + buf[i];
            buf.push(val);
        }
        buf[m..].to_vec()
    });
    Array1::from(res).into_pyarray(py)
}

#[pyfunction]
pub fn undiff_ts_rs<'py>(
    py: Python<'py>,
    original_data: PyReadonlyArray1<'py, f64>,
    differenced_data: PyReadonlyArray1<'py, f64>,
    n: usize,
) -> Bound<'py, PyArray1<f64>> {
    let orig = original_data.as_array().to_vec();
    let diff = differenced_data.as_array().to_vec();
    let res = py.allow_threads(|| {
        if n == 0 {
            return diff;
        }
        let mut curr = diff;
        if n > 1 {
            for i in (1..n).rev() {
                // compute np.diff(orig, i)[-1]
                let mut d_orig = orig.clone();
                for _ in 0..i {
                    let mut nxt = Vec::with_capacity(d_orig.len().saturating_sub(1));
                    for k in 1..d_orig.len() {
                        nxt.push(d_orig[k] - d_orig[k - 1]);
                    }
                    d_orig = nxt;
                }
                let anchor = *d_orig.last().unwrap_or(&0.0);
                let mut acc = 0.0_f64;
                for v in &mut curr {
                    acc += *v;
                    *v = anchor + acc;
                }
            }
        }
        let anchor = *orig.last().unwrap_or(&0.0);
        let mut acc = 0.0_f64;
        for v in &mut curr {
            acc += *v;
            *v = anchor + acc;
        }
        curr
    });
    Array1::from(res).into_pyarray(py)
}
