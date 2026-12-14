use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[inline]
fn check_len(a: usize, b: usize) -> PyResult<()> {
    if a != b {
        Err(PyValueError::new_err(
            "Input arrays must have the same length.",
        ))
    } else {
        Ok(())
    }
}

#[pyfunction]
pub fn mape_rs(y_true: PyReadonlyArray1<'_, f64>, y_pred: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let yt = y_true.as_array();
    let yp = y_pred.as_array();
    check_len(yt.len(), yp.len())?;
    let mut sum = 0.0_f64;
    for (&a, &f) in yt.iter().zip(yp.iter()) {
        sum += ((a - f) / a).abs();
    }
    let val = sum / (yt.len() as f64);
    Ok((val * 100.0).round() / 100.0)
}

#[pyfunction]
pub fn smape_rs(y_true: PyReadonlyArray1<'_, f64>, y_pred: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let yt = y_true.as_array();
    let yp = y_pred.as_array();
    check_len(yt.len(), yp.len())?;
    let mut sum = 0.0_f64;
    for (&a, &f) in yt.iter().zip(yp.iter()) {
        sum += 2.0 * (f - a).abs() / (a.abs() + f.abs()) * 100.0;
    }
    Ok(sum / (yt.len() as f64))
}

#[pyfunction]
pub fn wmape_rs(y_true: PyReadonlyArray1<'_, f64>, y_pred: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let yt = y_true.as_array();
    let yp = y_pred.as_array();
    check_len(yt.len(), yp.len())?;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&a, &f) in yt.iter().zip(yp.iter()) {
        num += (a - f).abs();
        den += a;
    }
    Ok(num / den)
}

#[pyfunction]
pub fn mae_rs(y_true: PyReadonlyArray1<'_, f64>, y_pred: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let yt = y_true.as_array();
    let yp = y_pred.as_array();
    check_len(yt.len(), yp.len())?;
    let mut sum = 0.0_f64;
    for (&a, &f) in yt.iter().zip(yp.iter()) {
        sum += (a - f).abs();
    }
    Ok(sum / (yt.len() as f64))
}

#[pyfunction]
pub fn mse_rs(y_true: PyReadonlyArray1<'_, f64>, y_pred: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let yt = y_true.as_array();
    let yp = y_pred.as_array();
    check_len(yt.len(), yp.len())?;
    let mut sum = 0.0_f64;
    for (&a, &f) in yt.iter().zip(yp.iter()) {
        let d = a - f;
        sum += d * d;
    }
    Ok(sum / (yt.len() as f64))
}

#[pyfunction]
pub fn rmse_rs(y_true: PyReadonlyArray1<'_, f64>, y_pred: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    Ok(mse_rs(y_true, y_pred)?.sqrt())
}

#[pyfunction]
pub fn srmse_rs(
    y_true: PyReadonlyArray1<'_, f64>,
    y_pred: PyReadonlyArray1<'_, f64>,
    y_train: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let rmse = rmse_rs(y_true, y_pred)?;
    let ytr = y_train.as_array();
    let mean_train = ytr.iter().sum::<f64>() / (ytr.len() as f64);
    Ok(rmse / mean_train)
}

#[pyfunction]
pub fn rmsse_rs(
    y_true: PyReadonlyArray1<'_, f64>,
    y_pred: PyReadonlyArray1<'_, f64>,
    y_train: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let mse = mse_rs(y_true, y_pred)?;
    let ytr = y_train.as_array();
    let mut diff_sq = 0.0_f64;
    for i in 1..ytr.len() {
        let d = ytr[i] - ytr[i - 1];
        diff_sq += d * d;
    }
    let scale = diff_sq / ((ytr.len() - 1) as f64);
    Ok((mse / scale).sqrt())
}

#[pyfunction]
pub fn mase_rs(
    y_true: PyReadonlyArray1<'_, f64>,
    y_pred: PyReadonlyArray1<'_, f64>,
    y_train: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let mae = mae_rs(y_true, y_pred)?;
    let ytr = y_train.as_array();
    let mut diff_abs = 0.0_f64;
    for i in 1..ytr.len() {
        diff_abs += (ytr[i] - ytr[i - 1]).abs();
    }
    let scale = diff_abs / ((ytr.len() - 1) as f64);
    Ok(mae / scale)
}

#[pyfunction]
pub fn cfe_rs(y_true: PyReadonlyArray1<'_, f64>, y_pred: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let yt = y_true.as_array();
    let yp = y_pred.as_array();
    check_len(yt.len(), yp.len())?;
    let mut sum = 0.0_f64;
    for (&a, &f) in yt.iter().zip(yp.iter()) {
        sum += a - f;
    }
    Ok(sum)
}

#[pyfunction]
pub fn cfe_abs_rs(y_true: PyReadonlyArray1<'_, f64>, y_pred: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    Ok(cfe_rs(y_true, y_pred)?.abs())
}
