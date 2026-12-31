mod ets;
mod linalg;
mod metrics;
mod ms_arr;
mod ms_var;
mod sarimax;
mod transforms;

use pyo3::prelude::*;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // MS-ARR & MS-VAR
    m.add_function(wrap_pyfunction!(ms_arr::ms_arr_em_fit, m)?)?;
    m.add_function(wrap_pyfunction!(ms_arr::ms_arr_e_step_log, m)?)?;
    m.add_function(wrap_pyfunction!(ms_arr::ms_forecast_forward, m)?)?;
    m.add_function(wrap_pyfunction!(ms_var::ms_var_em_fit, m)?)?;
    m.add_function(wrap_pyfunction!(ms_var::ms_var_e_step_log, m)?)?;

    // SARIMAX & Auto-ARIMA
    m.add_function(wrap_pyfunction!(sarimax::sarimax_fit, m)?)?;
    m.add_function(wrap_pyfunction!(sarimax::sarimax_batch_fit, m)?)?;
    m.add_function(wrap_pyfunction!(sarimax::sarimax_forecast_kalman, m)?)?;
    m.add_function(wrap_pyfunction!(sarimax::sarimax_forecast_disturbance, m)?)?;

    // Exponential Smoothing (ETS / Holt-Winters)
    m.add_function(wrap_pyfunction!(ets::ets_fit_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ets::ets_forecast_rs, m)?)?;

    // Transforms, Panel step features & Differencing
    m.add_function(wrap_pyfunction!(transforms::rolling_series_rs, m)?)?;
    m.add_function(wrap_pyfunction!(transforms::expanding_series_rs, m)?)?;
    m.add_function(wrap_pyfunction!(transforms::rolling_last_rs, m)?)?;
    m.add_function(wrap_pyfunction!(transforms::expanding_last_rs, m)?)?;
    m.add_function(wrap_pyfunction!(transforms::panel_step_features_rs, m)?)?;
    m.add_function(wrap_pyfunction!(transforms::panel_step_features_window_rs, m)?)?;
    m.add_function(wrap_pyfunction!(transforms::multi_step_features_rs, m)?)?;
    m.add_function(wrap_pyfunction!(transforms::panel_build_features_rs, m)?)?;
    m.add_function(wrap_pyfunction!(transforms::seasonal_diff_rs, m)?)?;
    m.add_function(wrap_pyfunction!(transforms::invert_seasonal_diff_rs, m)?)?;
    m.add_function(wrap_pyfunction!(transforms::undiff_ts_rs, m)?)?;

    // Metrics
    m.add_function(wrap_pyfunction!(metrics::mape_rs, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::smape_rs, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::wmape_rs, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::mae_rs, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::mse_rs, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::rmse_rs, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::srmse_rs, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::rmsse_rs, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::mase_rs, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::cfe_rs, m)?)?;
    m.add_function(wrap_pyfunction!(metrics::cfe_abs_rs, m)?)?;

    Ok(())
}
