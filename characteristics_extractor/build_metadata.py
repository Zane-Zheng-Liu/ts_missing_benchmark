"""Compute dataset characteristics and write dataset/forecasting/METADATA.csv.

Metrics follow the TFB / TSFM-Bench convention:
  trend, seasonal (bool), stationary (ADF p-value), transition, shifting, correlation.

Designed to finish in minutes on large multivariate CSVs by subsampling columns/rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema
from scipy.stats import entropy, norm
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.stl._stl import STL

REPO_ROOT = Path(__file__).resolve().parents[1]
FORECASTING_DIR = REPO_ROOT / "dataset" / "forecasting"
DEFAULT_OUTPUT = FORECASTING_DIR / "METADATA.csv"

MAX_ROWS_FOR_FEATURES = 5000
MAX_COLUMNS_FOR_FEATURES = 8
JSD_WINDOW = 168
JSD_BINS = 20

FREQ_MAP: dict[str, str] = {
    "Covid-19.csv": "daily",
    "electricity.csv": "hourly",
    "ETTh1.csv": "hourly",
    "ETTh2.csv": "hourly",
    "ETTm1.csv": "mins",
    "ETTm2.csv": "mins",
    "exchange_rate.csv": "daily",
    "national_illness.csv": "weekly",
    "NN5.csv": "daily",
    "Solar.csv": "mins",
    "traffic.csv": "hourly",
    "weather.csv": "mins",
    "Air_Quality.csv": "hourly",
    "Human_Activity.csv": "seconds",
    "PhysioNet2012.csv": "irregular",
    "PhysioNet2019.csv": "irregular",
}

SOURCE_PRIORITY = [
    ("not_missing", FORECASTING_DIR / "not_missing"),
    ("natural_missing", FORECASTING_DIR / "dataset_with_natural_missing"),
]


def dominant_period(series: np.ndarray) -> int | None:
    if len(series) < 24:
        return None
    yf = abs(np.fft.fft(series))
    yfhalf = (yf / len(series))[: len(series) // 2] * 2
    peaks = argrelextrema(yfhalf, np.greater)[0]
    if len(peaks) == 0:
        return None
    best_peak = peaks[np.argmax(yfhalf[peaks])]
    if best_peak <= 0:
        return None
    period = max(4, int(round(len(series) / best_peak)))
    return min(period, max(4, len(series) // 3 - 1))


def stl_strengths(series: pd.Series, period: int) -> tuple[float, float]:
    if period < 4 or period >= len(series) // 2:
        return 0.0, 0.0
    try:
        res = STL(series.astype(float), period=period).fit()
    except Exception:
        return 0.0, 0.0
    original = series.astype(float)
    resid_var = res.resid.var()
    deseasonal_var = (original - res.trend).var()
    detrend_var = (original - res.seasonal).var()
    trend_strength = (
        0.0 if deseasonal_var == 0 else max(0.0, 1.0 - resid_var / deseasonal_var)
    )
    seasonal_strength = (
        0.0 if detrend_var == 0 else max(0.0, 1.0 - resid_var / detrend_var)
    )
    return seasonal_strength, trend_strength


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    return 0.5 * (entropy(p, m) + entropy(q, m))


def jsd_for_window(data: np.ndarray, window_size: int) -> float:
    if window_size <= 0 or len(data) < window_size:
        return 0.0
    values: list[float] = []
    num_windows = min(len(data) // window_size, 8)
    for i in range(num_windows):
        window = data[i * window_size : (i + 1) * window_size]
        hist, bin_edges = np.histogram(window, bins=JSD_BINS, density=True)
        centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        mu, sigma = np.mean(window), np.std(window)
        if sigma == 0:
            values.append(0.0)
            continue
        pdf = norm.pdf(centers, mu, sigma)
        values.append(js_divergence(hist, pdf))
    return float(np.mean(values)) if values else 0.0


def transition_score(series: np.ndarray) -> float:
    if len(series) < 4:
        return 0.0
    diffs = np.diff(series.astype(float))
    if diffs.var() == 0:
        return 0.0
    bins = np.quantile(diffs, [0.33, 0.66])
    states = np.digitize(diffs, bins)
    n_states = 3
    trans = np.zeros((n_states, n_states), dtype=float)
    for a, b in zip(states[:-1], states[1:]):
        trans[a, b] += 1.0
    row_sums = trans.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    trans /= row_sums
    return float(np.trace(trans @ trans.T) / n_states)


def correlation_score(frame: pd.DataFrame) -> float:
    if frame.shape[1] < 2:
        return 0.0
    sample = frame
    if frame.shape[1] > MAX_COLUMNS_FOR_FEATURES:
        cols = np.linspace(0, frame.shape[1] - 1, MAX_COLUMNS_FOR_FEATURES, dtype=int)
        sample = frame.iloc[:, cols]
    corr = sample.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    values = upper.stack().dropna().to_numpy()
    if len(values) == 0:
        return 0.0
    series_mean = float(np.mean(values))
    series_var = float(np.var(values))
    return 2.0 * (series_mean + 1.0 / (series_var + 2.0)) / 3.0


def classify_size(length: int) -> str:
    if length < 500:
        return "small"
    if length < 5000:
        return "medium"
    return "large"


def load_wide_frame(csv_path: Path) -> tuple[pd.DataFrame, int]:
    df = pd.read_csv(csv_path)
    df.columns = df.columns.astype(str).str.strip()
    if df.columns[0].lower() in {"date", "time", "timestamp"}:
        df = df.drop(columns=df.columns[0])
    numeric = df.apply(pd.to_numeric, errors="coerce")
    full_length = int(numeric.shape[0])
    return numeric.dropna(how="all"), full_length


def sample_columns(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.shape[1] <= MAX_COLUMNS_FOR_FEATURES:
        return frame
    idx = np.linspace(0, frame.shape[1] - 1, MAX_COLUMNS_FOR_FEATURES, dtype=int)
    return frame.iloc[:, idx]


def extract_series_metrics(frame: pd.DataFrame, full_length: int) -> dict[str, float | bool]:
    work = sample_columns(frame).iloc[:MAX_ROWS_FOR_FEATURES]
    seasonal_vals: list[float] = []
    trend_vals: list[float] = []
    adf_vals: list[float] = []
    shifting_vals: list[float] = []
    transition_vals: list[float] = []

    for col in work.columns:
        series = work[col].astype(float).dropna()
        if len(series) < 12:
            continue
        values = series.to_numpy()
        period = dominant_period(values)
        if period is not None:
            seasonal_strength, trend_strength = stl_strengths(series, period)
            seasonal_vals.append(seasonal_strength)
            trend_vals.append(trend_strength)
        try:
            adf_vals.append(float(adfuller(values, autolag="AIC")[1]))
        except Exception:
            pass
        shifting_vals.append(jsd_for_window(values, window_size=JSD_WINDOW))
        transition_vals.append(transition_score(values))

    max_seasonal = max(seasonal_vals) if seasonal_vals else 0.0
    max_trend = max(trend_vals) if trend_vals else 0.0
    return {
        "length": full_length,
        "trend": max_trend >= 0.85,
        "seasonal": max_seasonal >= 0.9,
        "stationary": float(np.mean(adf_vals)) if adf_vals else 1.0,
        "transition": float(np.mean(transition_vals)) if transition_vals else 0.0,
        "shifting": float(np.mean(shifting_vals)) if shifting_vals else 0.0,
        "correlation": correlation_score(work),
    }


def resolve_dataset_files() -> list[tuple[str, Path, str]]:
    resolved: dict[str, tuple[Path, str]] = {}
    for source_label, source_dir in SOURCE_PRIORITY:
        if not source_dir.is_dir():
            continue
        for csv_path in sorted(source_dir.glob("*.csv")):
            if csv_path.name not in resolved:
                resolved[csv_path.name] = (csv_path, source_label)
    return [(name, path, source) for name, (path, source) in sorted(resolved.items())]


def build_metadata_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for file_name, csv_path, source_type in resolve_dataset_files():
        print(f"Processing {file_name} ...", flush=True)
        frame, full_length = load_wide_frame(csv_path)
        metrics = extract_series_metrics(frame, full_length)
        rows.append(
            {
                "file_name": file_name,
                "source_type": source_type,
                "freq": FREQ_MAP.get(file_name, "unknown"),
                "if_univariate": frame.shape[1] == 1,
                "size": classify_size(int(metrics["length"])),
                "length": int(metrics["length"]),
                "trend": bool(metrics["trend"]),
                "seasonal": bool(metrics["seasonal"]),
                "stationary": round(float(metrics["stationary"]), 9),
                "transition": round(float(metrics["transition"]), 9),
                "shifting": round(float(metrics["shifting"]), 9),
                "correlation": round(float(metrics["correlation"]), 9),
            }
        )
    return rows


def write_metadata(output_path: Path) -> pd.DataFrame:
    rows = build_metadata_rows()
    columns = [
        "file_name",
        "source_type",
        "freq",
        "if_univariate",
        "size",
        "length",
        "trend",
        "seasonal",
        "stationary",
        "transition",
        "shifting",
        "correlation",
    ]
    df = pd.DataFrame(rows, columns=columns)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build dataset/forecasting/METADATA.csv")
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Output CSV path (default: dataset/forecasting/METADATA.csv)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    df = write_metadata(output_path)
    print(f"Wrote {len(df)} dataset rows to {output_path}")


if __name__ == "__main__":
    main()
