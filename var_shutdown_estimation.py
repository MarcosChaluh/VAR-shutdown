"""Offline-friendly VAR toolkit for evaluating a 2025 federal shutdown shock."""

from __future__ import annotations

import csv
import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

try:  # Optional dependency
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover - optional path
    pd = None

try:  # Optional dependency
    from fredapi import Fred  # type: ignore
except Exception:  # pragma: no cover - optional path
    Fred = None

try:  # Optional dependency
    import matplotlib.pyplot as plt  # type: ignore
except Exception:  # pragma: no cover - optional path
    plt = None

DATA_PATH = Path(__file__).with_name("data").joinpath("sample_macro.csv")


# ---------------------------------------------------------------------------
# Data handling
# ---------------------------------------------------------------------------


@dataclass
class MacroDataset:
    quarters: List[str]
    fed_emp: List[float]
    gdpc1: List[float]

    @classmethod
    def from_pandas(cls, df: "pd.DataFrame") -> "MacroDataset":
        quarters = [str(idx.to_timestamp()) if hasattr(idx, "to_timestamp") else str(idx) for idx in df.index]
        return cls(quarters, df["fed_emp"].tolist(), df["gdpc1"].tolist())

    @classmethod
    def from_csv(cls, path: Path) -> "MacroDataset":
        quarters: List[str] = []
        fed: List[float] = []
        gdp: List[float] = []
        with open(path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                quarters.append(row["date"])
                fed.append(float(row["fed_emp"]))
                gdp.append(float(row["gdpc1"]))
        return cls(quarters, fed, gdp)

    def differenced(self) -> "DifferencedData":
        if len(self.quarters) < 3:
            raise ValueError("Need at least three quarters to compute growth rates")
        quarters = self.quarters[1:]
        dlog_fed = _log_diff(self.fed_emp)
        dlog_gdp = _log_diff(self.gdpc1)
        return DifferencedData(quarters, dlog_fed, dlog_gdp)


@dataclass
class DifferencedData:
    quarters: List[str]
    dlog_fed_emp: List[float]
    dlog_gdp: List[float]


@dataclass
class RegressionResult:
    params: Dict[str, float]
    residuals: List[float]
    r_squared: float
    stderr: Dict[str, float]


@dataclass
class VARResult:
    lags: int
    coefficients: List[List[float]]  # per equation
    sigma_u: List[List[float]]

    def coefficient_matrices(self) -> List[List[List[float]]]:
        mats: List[List[List[float]]] = []
        for lag in range(self.lags):
            start = 1 + 2 * lag
            mats.append(
                [
                    [self.coefficients[0][start], self.coefficients[0][start + 1]],
                    [self.coefficients[1][start], self.coefficients[1][start + 1]],
                ]
            )
        return mats


def fetch_macro_data(api_key: str | None = None, start: str = "2000-01-01") -> MacroDataset:
    """Download FRED data when online, otherwise fall back to bundled sample data."""

    if pd is not None and Fred is not None:
        try:
            fred = Fred(api_key=api_key)
            fed_emp = fred.get_series("USGOVT", observation_start=start)
            gdp = fred.get_series("GDPC1", observation_start=start)
            df = pd.DataFrame({"fed_emp": fed_emp, "gdpc1": gdp}).dropna()
            df = df.resample("Q").mean()
            df["gdpc1"] = gdp.resample("Q").last()
            return MacroDataset.from_pandas(df.dropna())
        except Exception as exc:  # pragma: no cover - network path
            warnings.warn(f"FRED download failed ({exc}); using local sample data.")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Sample data missing at {DATA_PATH}")
    return MacroDataset.from_csv(DATA_PATH)


# ---------------------------------------------------------------------------
# Helper math utilities
# ---------------------------------------------------------------------------


def _log_diff(values: Sequence[float]) -> List[float]:
    out: List[float] = []
    for i in range(1, len(values)):
        if values[i] <= 0 or values[i - 1] <= 0:
            raise ValueError("Values must be positive to compute log differences")
        out.append(math.log(values[i]) - math.log(values[i - 1]))
    return out


def _transpose(matrix: List[List[float]]) -> List[List[float]]:
    return [list(row) for row in zip(*matrix)]


def _matmul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    rows_a, cols_a = len(a), len(a[0])
    rows_b, cols_b = len(b), len(b[0])
    if cols_a != rows_b:
        raise ValueError("Incompatible shapes for multiplication")
    result = [[0.0 for _ in range(cols_b)] for _ in range(rows_a)]
    for i in range(rows_a):
        for k in range(cols_b):
            total = 0.0
            for j in range(cols_a):
                total += a[i][j] * b[j][k]
            result[i][k] = total
    return result


def _matvec(a: List[List[float]], v: List[float]) -> List[float]:
    cols = len(a[0])
    if cols != len(v):
        raise ValueError("Matrix and vector shapes are incompatible")
    return [sum(a[i][j] * v[j] for j in range(cols)) for i in range(len(a))]


def _identity(n: int) -> List[List[float]]:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _augment_with_identity(matrix: List[List[float]]) -> List[List[float]]:
    n = len(matrix)
    aug = []
    for i in range(n):
        aug.append(matrix[i] + _identity(n)[i])
    return aug


def _gauss_jordan_inverse(matrix: List[List[float]]) -> List[List[float]]:
    n = len(matrix)
    aug = _augment_with_identity(matrix)
    for i in range(n):
        pivot = aug[i][i]
        if abs(pivot) < 1e-12:
            raise ValueError("Matrix is singular")
        factor = pivot
        aug[i] = [val / factor for val in aug[i]]
        for r in range(n):
            if r == i:
                continue
            ratio = aug[r][i]
            aug[r] = [aug[r][c] - ratio * aug[i][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def _matrix_add(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def _matrix_sub(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def _matrix_scalar_mul(matrix: List[List[float]], scalar: float) -> List[List[float]]:
    return [[scalar * val for val in row] for row in matrix]


def _cholesky_2x2(matrix: List[List[float]]) -> List[List[float]]:
    a, b = matrix[0]
    _, d = matrix[1]
    if a <= 0:
        raise ValueError("Covariance matrix not positive definite")
    l11 = math.sqrt(a)
    l21 = b / l11
    temp = d - l21 * l21
    if temp <= 0:
        raise ValueError("Covariance matrix not positive definite")
    l22 = math.sqrt(temp)
    return [[l11, 0.0], [l21, l22]]


# ---------------------------------------------------------------------------
# Estimation utilities
# ---------------------------------------------------------------------------


def _ensure_differenced(data: MacroDataset | DifferencedData | "pd.DataFrame") -> DifferencedData:
    if isinstance(data, DifferencedData):
        return data
    if isinstance(data, MacroDataset):
        return data.differenced()
    if pd is not None and isinstance(data, pd.DataFrame):
        return MacroDataset.from_pandas(data).differenced()
    raise TypeError("Unsupported data container for estimation")


def _ols_with_design(y: List[float], design: List[List[float]], names: Sequence[str]) -> RegressionResult:
    if len(design) != len(y):
        raise ValueError("Design matrix and dependent variable have mismatched rows")
    z = design
    z_t = _transpose(z)
    xtx = _matmul(z_t, z)
    xtx_inv = _gauss_jordan_inverse(xtx)
    xty = _matvec(z_t, y)
    beta = _matvec(xtx_inv, xty)
    fitted = _matvec(z, beta)
    residuals = [y_i - f_i for y_i, f_i in zip(y, fitted)]
    mean_y = sum(y) / len(y)
    sst = sum((y_i - mean_y) ** 2 for y_i in y)
    sse = sum(res ** 2 for res in residuals)
    r_squared = 1 - (sse / sst if sst else 0.0)
    dof = len(y) - len(beta)
    sigma2 = sse / max(dof, 1)
    cov_beta = _matrix_scalar_mul(xtx_inv, sigma2)
    stderr = [math.sqrt(max(cov_beta[i][i], 0.0)) for i in range(len(beta))]
    params = {name: beta[i] for i, name in enumerate(names)}
    stderr_map = {name: stderr[i] for i, name in enumerate(names)}
    return RegressionResult(params=params, residuals=residuals, r_squared=r_squared, stderr=stderr_map)


def estimate_fast_ols(data: MacroDataset | DifferencedData | "pd.DataFrame") -> RegressionResult:
    diff = _ensure_differenced(data)
    y: List[float] = []
    design: List[List[float]] = []
    names = ["const", "dlog_fed_emp", "dlog_fed_emp_l1", "dlog_gdp_l1"]
    for t in range(1, len(diff.dlog_gdp)):
        row = [1.0, diff.dlog_fed_emp[t], diff.dlog_fed_emp[t - 1], diff.dlog_gdp[t - 1]]
        design.append(row)
        y.append(diff.dlog_gdp[t])
    return _ols_with_design(y, design, names)


def simulate_fast_ols(model: RegressionResult, scenario: "ShutdownScenario") -> Dict[str, float]:
    beta = model.params["dlog_fed_emp"]
    lag_beta = model.params["dlog_fed_emp_l1"]
    pct_shock = scenario.pct_shock()
    dlog_gdp_q4 = beta * pct_shock
    rebound = -lag_beta * pct_shock
    return {
        "beta": beta,
        "q4_2025_pp": dlog_gdp_q4 * 100,
        "q1_2026_pp": rebound * 100,
    }


def estimate_reduced_var(data: MacroDataset | DifferencedData | "pd.DataFrame", lags: int = 2) -> VARResult:
    diff = _ensure_differenced(data)
    if len(diff.dlog_gdp) <= lags:
        raise ValueError("Not enough observations for requested lag length")
    y_emp = diff.dlog_fed_emp
    y_gdp = diff.dlog_gdp
    design: List[List[float]] = []
    targets_emp: List[float] = []
    targets_gdp: List[float] = []
    for t in range(lags, len(y_emp)):
        row = [1.0]
        for lag in range(1, lags + 1):
            row.extend([y_emp[t - lag], y_gdp[t - lag]])
        design.append(row)
        targets_emp.append(y_emp[t])
        targets_gdp.append(y_gdp[t])
    names = ["const"] + [f"lag{lag}_{var}" for lag in range(1, lags + 1) for var in ("fed", "gdp")]
    emp_res = _ols_with_design(targets_emp, design, names)
    gdp_res = _ols_with_design(targets_gdp, design, names)
    sigma = [[0.0, 0.0], [0.0, 0.0]]
    for r_emp, r_gdp in zip(emp_res.residuals, gdp_res.residuals):
        sigma[0][0] += r_emp * r_emp
        sigma[0][1] += r_emp * r_gdp
        sigma[1][0] += r_gdp * r_emp
        sigma[1][1] += r_gdp * r_gdp
    dof = len(emp_res.residuals) - len(names)
    sigma = _matrix_scalar_mul(sigma, 1.0 / max(dof, 1))
    coefficients = [
        [emp_res.params[name] for name in names],
        [gdp_res.params[name] for name in names],
    ]
    return VARResult(lags=lags, coefficients=coefficients, sigma_u=sigma)


def _orthonormal_irf(var_result: VARResult, periods: int) -> List[List[List[float]]]:
    mats = var_result.coefficient_matrices()
    n = 2
    chol = _cholesky_2x2(var_result.sigma_u)
    responses: List[List[List[float]]] = []
    for h in range(periods):
        if h == 0:
            responses.append(chol)
            continue
        total = [[0.0 for _ in range(n)] for _ in range(n)]
        for lag in range(1, min(len(mats), h) + 1):
            a_lag = mats[lag - 1]
            prev = responses[h - lag]
            total = _matrix_add(total, _matmul(a_lag, prev))
        responses.append(total)
    return responses


def map_shutdown_with_var(results: VARResult, scenario: "ShutdownScenario", periods: int = 8) -> List[Dict[str, float]]:
    irfs = _orthonormal_irf(results, periods)
    scale = scenario.shock_sigma_units()
    output: List[Dict[str, float]] = []
    for step, mat in enumerate(irfs):
        gdp_impact = mat[1][0] * scale * 100
        output.append({"quarter": f"t+{step}", "gdp_pp": gdp_impact})
    return output


def estimate_structural_var(data: MacroDataset | DifferencedData | "pd.DataFrame", lags: int = 4) -> VARResult:
    return estimate_reduced_var(data, lags=lags)


def structural_irf(results: VARResult, scenario: "ShutdownScenario", periods: int = 12) -> List[Dict[str, float]]:
    irfs = _orthonormal_irf(results, periods)
    std_emp = math.sqrt(results.sigma_u[0][0])
    scale = scenario.pct_shock() / std_emp
    output: List[Dict[str, float]] = []
    for step, mat in enumerate(irfs):
        gdp_impact = mat[1][0] * scale * 100
        output.append({"quarter": f"t+{step}", "gdp_pp": gdp_impact})
    return output


# ---------------------------------------------------------------------------
# Scenario handling and plotting
# ---------------------------------------------------------------------------


@dataclass
class ShutdownScenario:
    furlough_workers: int = 750_000
    baseline_fed_workers: int = 23_000_000
    hist_std: float = 0.0045

    def shock_sigma_units(self) -> float:
        return self.pct_shock() / self.hist_std

    def pct_shock(self) -> float:
        return self.furlough_workers / self.baseline_fed_workers


def plot_paths(series: List[Dict[str, float]], title: str):  # pragma: no cover - plotting helper
    if plt is None:
        warnings.warn("matplotlib not available; skipping plot creation")
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot([row["quarter"] for row in series], [row["gdp_pp"] for row in series], marker="o")
    ax.axhline(0, color="k", linestyle="--", linewidth=0.8)
    ax.set_ylabel("GDP impact (pp)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# CLI execution for reproducible diagnostics
# ---------------------------------------------------------------------------


def _print_table(title: str, data: Dict[str, float]) -> None:
    print(title)
    for key, value in data.items():
        if isinstance(value, float):
            print(f"  {key:12s}: {value: .4f}")
        else:
            print(f"  {key:12s}: {value}")
    print()


def _print_series(title: str, series: List[Dict[str, float]], rows: int = 5) -> None:
    print(title)
    for row in series[:rows]:
        print(f"  {row['quarter']}: {row['gdp_pp']:.4f} pp")
    print()


def _describe_model(result: RegressionResult, label: str) -> None:
    print(label)
    for name, value in result.params.items():
        stderr = result.stderr.get(name, float("nan"))
        print(f"  {name:15s}: {value: .5f} (se {stderr:.5f})")
    print(f"  R-squared      : {result.r_squared: .4f}\n")


if __name__ == "__main__":
    api_key = os.environ.get("FRED_API_KEY")
    macro = fetch_macro_data(api_key)
    scenario = ShutdownScenario()

    ols_model = estimate_fast_ols(macro)
    _describe_model(ols_model, "Fast OLS estimates")
    ols_impacts = simulate_fast_ols(ols_model, scenario)
    _print_table("OLS Q4/Q1 impacts (pp)", ols_impacts)

    var_result = estimate_reduced_var(macro, lags=2)
    var_impacts = map_shutdown_with_var(var_result, scenario)
    _print_series("Reduced-form VAR GDP impacts", var_impacts)

    svar_result = estimate_structural_var(macro, lags=4)
    svar_impacts = structural_irf(svar_result, scenario)
    _print_series("Structural VAR GDP impacts", svar_impacts)
