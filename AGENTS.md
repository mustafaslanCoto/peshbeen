# AGENTS.md — `peshbeen` Engineering & Research Guide

This repository hosts **`peshbeen`**, a high-performance, model-agnostic time series forecasting package combining Python/scikit-learn/GBDT ergonomics, a **`fastship`** literate codebase (`ship/` ↔ `peshbeen/`), and a **native Rust extension (`rust/src/` → `peshbeen._core`)**.

Every change in this repository must follow the strict priority hierarchy and engineering standards below.

---

## 1. Engineering Priority Order

1. **Statistical, ML & Forecasting Rigor *(Non-Negotiable)***
   - **Zero data leakage**: Every lag, rolling/expanding transform, scaler, detrender, and categorical encoder must be strictly causal inside `fit()` and every CV/calibration fold (`shift >= 1` or `is_forecast=True`; in direct multi-step models, row $t$ uses `shift(lag - 1)` so $h=1$ predicts $y_T$ from $y_{T-1}$).
   - **Strict fold isolation**: Every CV fold (`cross_validate`, Optuna tuning/selection) and conformal calibration fold (`prob_forecasts`, `mv_prob_forecasts`, `multi_prob_forecasts`) **must** operate on a `copy.deepcopy(template)` clone—even when `n_jobs == 1`. Never pre-fit `self.model` on full data before CV folds (e.g. `ms_arr`/`ms_var`), and always run a final full-data `self.model.fit(df)` after conformal CV calibration so downstream forecasts use all $T$ observations.
   - **Exact finite-sample math & invariances**:
     - Invert transformations in exact reverse pipeline order: `seasonal_diff → difference → trend → Box-Cox → conditional clip`.
     - Clamp Box-Cox inverse inputs inside valid domain bounds for **both** $\lambda > 0$ (`> -1/λ + ε`) and $\lambda < 0$ (`< -1/λ - ε`).
     - Clip predictions at `>= 0.0` **only** when training targets are non-negative (`has_neg=False`); never truncate valid negative targets (e.g., inflation, returns, temperature anomalies).
     - `predict_in_sample()` must store NaN-free `self.in_samp_resids = actual - fitted` on the original target scale.
     - Use exact order-statistic quantiles $k^* = \lceil p(n + 1) \rceil$ (never biased `np.quantile(..., method="higher")`) and Barber et al. (2023) Nex-CP / Gibbs & Candès (2021) ACI boundary guarantees for conformal prediction.
   - **Unbalanced panels & real-world edge cases**: Handle late-starting series, early-ending series, calendar gaps, missing values, unseen test categories (pass raw values to explicit sklearn encoders like `OneHotEncoder(handle_unknown="ignore")`), and estimator quirks (e.g., writable-buffer copies for CatBoost).
   - **Correctness proof required**: Every optimization or Rust port must be verified against an independent reference implementation (or naive pandas baseline) and achieve machine-precision / exact statistical equivalence unless an intentional bugfix shifts predictions (in which case document the improvement clearly).

2. **Speed & Memory Efficiency *(Vectorized Python First → Rust When Impactful)***
   - **Python/NumPy first**: Vectorize array ops, eliminate $O(N^2 T)$ scans and per-step DataFrame copies inside `H`-step forecast loops, sort once and cache lookup tables (e.g., `_conformal_cache`), pre-group by `id_col`, and slice contiguous sorted arrays.
   - **When to write Rust (`rust/src/*.rs`)**:
     - **YES** when Python/SciPy loops, iterative optimizers, matrix filters, or high-frequency panel/rolling feature builders are the bottleneck and Rust yields a **meaningful (`5×–100×`) speedup** or enables **GIL-free multi-core execution** (`py.allow_threads` + `rayon`), e.g.:
       - State-space / EM / MLE solvers (`ets.rs`, `sarimax.rs`, `ms_arr.rs`, `ms_var.rs`)
       - Batched panel transforms & zero-copy recursive step windows (`transforms.rs`)
     - **NO** when existing native engines (`lightgbm`, `xgboost`, `catboost`, `numpy`/LAPACK) already dominate >90% of runtime or a tiny helper adds ~1–2 µs PyO3 FFI overhead for negligible end-to-end gain.
   - **Thread hygiene**: Release the GIL in compute-heavy Rust functions (`py.allow_threads`). In Python parallel workers (`_run_parallel` in [helpers.py](file:///Users/aslanm/Desktop/desktop/peshbeen/peshbeen/helpers.py)), cap inner OpenMP/BLAS threads to 1 (`_cap_model_inner_threads`) so outer fold parallelism never oversubscribes cores. *(Tip: On ~500–2,000-row series, `LGBMRegressor(n_jobs=1)` is ~3× faster than `n_jobs=10/-1`; parallelize across folds instead.)*

3. **Clarity, Readability & Package Hygiene**
   - Keep code idiomatic to `peshbeen`: concise functions, shallow nesting, shared helpers placed cleanly in [helpers.py](file:///Users/aslanm/Desktop/desktop/peshbeen/peshbeen/helpers.py) (`ship/modules/08_helpers.ipynb`), and short inline comments explaining the *why* on subtle math.
   - **Complete NumPy-style docstrings *(Non-Negotiable)***: Every public class (class summary + `__init__`), function, and user-facing method (`fit`, `forecast`, `predict`, `predict_in_sample`, `cross_validate`, `set_params`, `predict_states`, `predict_proba`, `get_param_spec`, `copy`, `calibrate`, `sample`, `prediction_intervals`, `init_aci`, `update_aci`, tuning/selection functions, dataset loaders) **must** include a complete NumPy-style docstring documenting every non-internal parameter (type, default, valid values/constraints), `Returns` (or `Yields`), and `Raises`. **Never** strip, shorten, or collapse existing docstrings into one-liners during refactors—when adding new parameters or methods, update the docstring simultaneously.
   - **Never mutate caller inputs** (`df`, `exog`, estimators) and **never add global side effects** (no `warnings.filterwarnings("ignore")` at module scope).

---

## 2. Repository Map & Build Workflow

| Path | Role |
|---|---|
| `ship/modules/*.ipynb`, `ship/modules/02_models/*.ipynb` | Source notebooks for `fastship` |
| `peshbeen/` | Auto-exported Python package (must stay 100% in sync with `ship/`) |
| `rust/src/*.rs` (`ets.rs`, `sarimax.rs`, `ms_arr.rs`, `ms_var.rs`, `transforms.rs`, `metrics.rs`, `linalg.rs`, `lib.rs`) | Native Rust `_core` extension compiled with PyO3 + maturin (`abi3-py310`) |
| `pyproject.toml`, `Cargo.toml`, `peshbeen/__init__.py` | Packaging, `[tool.fastship]` config, & version metadata (`pyproject.toml` reads dynamic version from `Cargo.toml`; `ship-bump` syncs `version-files`) |

### Mandatory Environment & Sync Commands

Always use the workspace virtual environment (`.venv`, Python 3.13) with **`fastship`** CLI commands:

```bash
# 1. After editing .py files or notebooks, sync both ways and verify zero-diff idempotency:
.venv/bin/ship-clean
.venv/bin/ship-sync            # run when .py was edited directly (keep imports single-line!)
.venv/bin/ship-export
.venv/bin/ship-export          # second run must produce zero changes in peshbeen/

# 2. After editing rust/src/*.rs or Cargo.toml, rebuild the compiled extension:
cargo check --locked
VIRTUAL_ENV="$(pwd)/.venv" .venv/bin/maturin develop --release

# 3. Verify module AST & core symbols:
.venv/bin/python -c "import peshbeen, peshbeen._core as c; print(peshbeen.__version__, c.__file__)"
```

> **Note:** Keep relative imports in `peshbeen/**/*.py` on **single lines** (no multi-line parenthesized relative imports) so `ship-export` resolves module paths reliably on round-trips.

---

## 3. Adding New Models, Methods & Conformal/ML Capabilities

Every new forecasting model or methodology must be grounded in strong statistical/mathematical theory (e.g., FPP3 / Hyndman–Athanasopoulos, Hamilton/Kim filtering, conformal time-series theory) and satisfy `peshbeen`'s unified contract:

### A. Unified Forecaster Contract
1. **Univariate models** (`peshbeen/models/`):
   - Expose `.target_col`, `.fit(df) -> self`, `.predict_in_sample() -> np.ndarray` (setting `self.in_samp_resids`), `.forecast(H, exog=None) -> np.ndarray`, `.cross_validate(...) -> pd.DataFrame` (populating `self.cv_summary` and supporting `n_jobs`), `.get_name() -> str`, `.set_params(...)`, and `.copy()`.
   - Ensure full compatibility with `pesh` ensembles, `prob_forecasts` (both CV and `n_calibration=None` in-sample modes), and `optuna_tune` / `optuna_feature_selection` (where applicable).
2. **Wide multivariate models** (`ml_multi_output_forecaster`, `var`, `ms_var`, ...):
   - Accept `target_cols: List[str]`, return `Dict[str, np.ndarray]` from `.forecast(H, exog=None)`, and work seamlessly with `mv_prob_forecasts` and `optuna_tune_multi`.
3. **Long-format panel / multi-series models** (`panel_forecaster`, `ml_multi_forecaster`, ...):
   - Accept `id_col: str`, `target_col: str`, return `Dict[str, np.ndarray]` from `.forecast(H, exog=None)`, and work seamlessly with `multi_prob_forecasts` and `optuna_tune_multi`.
4. **Package exports**:
   - Export new notebooks cleanly with `#| default_exp ...` / `#| export` directives.
   - Register new models in [peshbeen/models/__init__.py](file:///Users/aslanm/Desktop/desktop/peshbeen/peshbeen/models/__init__.py) (`__all__` and PEP 562 `_LAZY_EXPORTS`), and register new Rust functions in [rust/src/lib.rs](file:///Users/aslanm/Desktop/desktop/peshbeen/rust/src/lib.rs).

### B. Verification Bar Before Finishing Any Change
- **Zero syntax/export drift**: `ship-export` twice with zero diff + `ast.parse` on all modified modules.
- **Docstring completeness audit**: Run an AST check confirming zero undocumented non-internal parameters (`not arg.startswith("_")`) and complete `Parameters`/`Returns`/`Raises` NumPy-style docstrings on all modified or newly added public classes and user-facing methods.
- **Accuracy & invariant tests**: Test against synthetic ground truth *and* at least 2 appropriate datasets from `peshbeen.datasets` (`load_wales_admissions`, `load_elnino`, `load_admission_calls`, `load_interest_inflation`, `load_sales`, `load_macrodata`, etc.) checking accuracy, interval coverage/width, negative-value handling, and `n_jobs=1` vs parallel parity.
- **Backward compatibility**: Preserve existing signatures and default behaviors unless explicitly asked to change them.
- **Never commit/push/publish or run `ship-docs` unless explicitly requested**; keep reference PDFs/scratch files (`lit/`, etc.) untracked.

---

## 4. Versioning & Release Checklist (`pyproject.toml` reads `Cargo.toml`)

1. Bump version consistently in **`Cargo.toml`** (`[package] version`) and **`peshbeen/__init__.py`** (`__version__`), e.g. with `.venv/bin/ship-bump`.
2. Run `.venv/bin/ship-clean && .venv/bin/ship-export` (twice) and `maturin develop --release`.
3. Verify `.venv/bin/maturin sdist` builds cleanly without unintended scratch artifacts, and run end-to-end model + probabilistic verification tests before tagging `vX.Y.Z`.
