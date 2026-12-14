use ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

/// Exact replication of numpy.quantile(arr, q, method="higher")
#[inline]
fn quantile_higher(sorted: &[f64], q: f64) -> f64 {
    let m = sorted.len();
    if m == 0 {
        return f64::NAN;
    }
    if m == 1 {
        return sorted[0];
    }
    let q_clamped = q.clamp(0.0, 1.0);
    let idx = (q_clamped * ((m - 1) as f64)).ceil() as usize;
    sorted[idx.min(m - 1)]
}

#[pyfunction]
pub fn conformal_quantiles_2d_rs<'py>(
    py: Python<'py>,
    non_conform: PyReadonlyArray2<'py, f64>,
    n_calib: usize,
    quantiles: Vec<f64>,
    y_forecast: PyReadonlyArray1<'py, f64>,
) -> Bound<'py, PyArray2<f64>> {
    let nc = non_conform.as_array().to_owned();
    let yf = y_forecast.as_array().to_vec();

    let out = py.allow_threads(|| {
        let h_len = nc.nrows();
        let n_q = quantiles.len();
        let mut mat = Array2::<f64>::zeros((h_len, 1 + n_q));

        for h in 0..h_len {
            mat[(h, 0)] = yf[h];
        }

        let mut sorted_rows: Vec<Vec<f64>> = Vec::with_capacity(h_len);
        for h in 0..h_len {
            let mut row: Vec<f64> = nc.row(h).iter().copied().collect();
            row.sort_by(|a, b| a.total_cmp(b));
            sorted_rows.push(row);
        }

        for (j, &q) in quantiles.iter().enumerate() {
            if (q - 0.5).abs() < 1e-15 {
                for h in 0..h_len {
                    mat[(h, 1 + j)] = yf[h];
                }
            } else if q < 0.5 {
                let q_which = ((1.0 - 2.0 * q) * ((n_calib + 1) as f64)).ceil() / (n_calib as f64);
                for h in 0..h_len {
                    mat[(h, 1 + j)] = yf[h] - quantile_higher(&sorted_rows[h], q_which);
                }
            } else {
                let q_which = ((2.0 * q - 1.0) * ((n_calib + 1) as f64)).ceil() / (n_calib as f64);
                for h in 0..h_len {
                    mat[(h, 1 + j)] = yf[h] + quantile_higher(&sorted_rows[h], q_which);
                }
            }
        }
        mat
    });

    out.into_pyarray(py)
}

#[pyfunction]
pub fn conformal_quantiles_1d_rs<'py>(
    py: Python<'py>,
    non_conform: PyReadonlyArray1<'py, f64>,
    n_calib: usize,
    quantiles: Vec<f64>,
    y_forecast: PyReadonlyArray1<'py, f64>,
) -> Bound<'py, PyArray2<f64>> {
    let mut nc = non_conform.as_array().to_vec();
    let yf = y_forecast.as_array().to_vec();

    let out = py.allow_threads(|| {
        nc.sort_by(|a, b| a.total_cmp(b));
        let h_len = yf.len();
        let n_q = quantiles.len();
        let mut mat = Array2::<f64>::zeros((h_len, 1 + n_q));

        for h in 0..h_len {
            mat[(h, 0)] = yf[h];
        }
        for (j, &q) in quantiles.iter().enumerate() {
            if (q - 0.5).abs() < 1e-15 {
                for h in 0..h_len {
                    mat[(h, 1 + j)] = yf[h];
                }
            } else if q < 0.5 {
                let q_which = ((1.0 - 2.0 * q) * ((n_calib + 1) as f64)).ceil() / (n_calib as f64);
                let qv = quantile_higher(&nc, q_which);
                for h in 0..h_len {
                    mat[(h, 1 + j)] = yf[h] - qv;
                }
            } else {
                let q_which = ((2.0 * q - 1.0) * ((n_calib + 1) as f64)).ceil() / (n_calib as f64);
                let qv = quantile_higher(&nc, q_which);
                for h in 0..h_len {
                    mat[(h, 1 + j)] = yf[h] + qv;
                }
            }
        }
        mat
    });

    out.into_pyarray(py)
}

#[pyfunction]
pub fn bootstrap_quantiles_rs<'py>(
    py: Python<'py>,
    samples: PyReadonlyArray2<'py, f64>,
    n_calib: usize,
    quantiles: Vec<f64>,
    y_forecast: PyReadonlyArray1<'py, f64>,
) -> Bound<'py, PyArray2<f64>> {
    let samp = samples.as_array().to_owned();
    let yf = y_forecast.as_array().to_vec();

    let out = py.allow_threads(|| {
        let h_len = samp.ncols();
        let n_q = quantiles.len();
        let mut mat = Array2::<f64>::zeros((h_len, 1 + n_q));

        for h in 0..h_len {
            mat[(h, 0)] = yf[h];
            let mut col: Vec<f64> = samp.column(h).iter().copied().collect();
            col.sort_by(|a, b| a.total_cmp(b));
            for (j, &q) in quantiles.iter().enumerate() {
                let q_which = (q * ((n_calib + 1) as f64)).ceil() / (n_calib as f64);
                mat[(h, 1 + j)] = quantile_higher(&col, q_which);
            }
        }
        mat
    });

    out.into_pyarray(py)
}
