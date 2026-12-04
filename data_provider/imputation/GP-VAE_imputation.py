"""Batch GP-VAE-style imputation for preprocess_missing CSVs (transductive, per file).

Gaussian Process VAE: lightweight GRU encoder/decoder with VAE latent + temporal
smoothness on latents. Mirrors directory layout of without_imputation / rGAIN.

Run from repository root, e.g.:
  python data_provider/imputation/GP-VAE_imputation.py --device auto
"""

from __future__ import annotations

import argparse
import logging
import math
import random
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from data_provider.time_axis import assert_unique_timestamps
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from imputation_torch_device import resolve_torch_device, seed_torch, validate_torch_device

LOGGER = logging.getLogger("gpvae")

TIME_COL = "date"
# Defaults per user spec; repo data often lives under dataset/forecasting/preprocess_missing/
DEFAULT_INPUT_DIR = Path("preprocess_missing/without_imputation")
DEFAULT_OUTPUT_DIR = Path("preprocess_missing/GP-VAE_imputation")
_FALLBACK_INPUT = _REPO_ROOT / "dataset/forecasting/preprocess_missing/without_imputation"
_FALLBACK_OUTPUT = _REPO_ROOT / "dataset/forecasting/preprocess_missing/GP-VAE_imputation"


class GPVAE(nn.Module):
    """GRU encoder/decoder VAE with per-time-step latent (temporal GP prior via smoothness)."""

    def __init__(
        self,
        *,
        n_features: int,
        hidden_size: int,
        latent_dim: int,
        num_layers: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.latent_dim = latent_dim
        enc_in = n_features * 2
        drop = dropout if num_layers > 1 else 0.0
        self.encoder = nn.GRU(
            enc_in,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=drop,
        )
        self.fc_mu = nn.Linear(hidden_size, latent_dim)
        self.fc_logvar = nn.Linear(hidden_size, latent_dim)
        self.decoder = nn.GRU(
            latent_dim,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=drop,
        )
        self.fc_out = nn.Linear(hidden_size, n_features)

    def encode(self, x: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.encoder(torch.cat([x, m], dim=-1))
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        logvar = torch.clamp(logvar, -10.0, 10.0)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h, _ = self.decoder(z)
        return self.fc_out(h)

    def forward(
        self, x: torch.Tensor, m: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, m)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar, z


def _zscore_observed_only(
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    _n_rows, n_feat = values.shape
    mean = np.zeros(n_feat, dtype=np.float64)
    std = np.ones(n_feat, dtype=np.float64)
    all_missing: list[int] = []
    for j in range(n_feat):
        col = values[:, j]
        ok = ~np.isnan(col)
        if not np.any(ok):
            all_missing.append(j)
            continue
        obs = col[ok].astype(np.float64, copy=False)
        mean[j] = float(np.mean(obs))
        s = float(np.std(obs, ddof=0))
        if s == 0.0 or np.isnan(s):
            std[j] = 1.0
        else:
            std[j] = s
    scaled = (values.astype(np.float64) - mean) / std
    return scaled.astype(np.float32), mean, std, all_missing


def _make_windows(
    scaled: np.ndarray,
    *,
    window_size: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    n_rows, n_features = scaled.shape
    if n_rows == 0:
        return (
            np.empty((0, window_size, n_features), dtype=np.float32),
            np.empty((0, window_size, n_features), dtype=np.float32),
            np.empty((0, window_size, 1), dtype=np.float32),
            [],
        )

    xs: list[np.ndarray] = []
    ms: list[np.ndarray] = []
    vs: list[np.ndarray] = []
    spans: list[tuple[int, int]] = []
    for start in range(0, n_rows, stride):
        end = min(start + window_size, n_rows)
        valid_len = end - start
        sl = scaled[start:end]
        m_sec = (~np.isnan(sl)).astype(np.float32)
        x_sec = np.nan_to_num(sl, nan=0.0).astype(np.float32)

        x_pad = np.zeros((window_size, n_features), dtype=np.float32)
        m_pad = np.zeros((window_size, n_features), dtype=np.float32)
        v_pad = np.zeros((window_size, 1), dtype=np.float32)
        x_pad[:valid_len] = x_sec
        m_pad[:valid_len] = m_sec
        v_pad[:valid_len, 0] = 1.0

        xs.append(x_pad)
        ms.append(m_pad)
        vs.append(v_pad)
        spans.append((start, end))
        if end == n_rows:
            break

    return (
        np.stack(xs, axis=0),
        np.stack(ms, axis=0),
        np.stack(vs, axis=0),
        spans,
    )


def _restore_windows(
    imputed_windows: np.ndarray,
    spans: list[tuple[int, int]],
    *,
    n_rows: int,
) -> np.ndarray:
    n_features = imputed_windows.shape[2]
    restored = np.zeros((n_rows, n_features), dtype=np.float64)
    counts = np.zeros((n_rows, n_features), dtype=np.float64)

    for window, (start, end) in zip(imputed_windows, spans):
        valid_len = end - start
        restored[start:end] += window[:valid_len]
        counts[start:end] += 1.0

    return np.divide(restored, counts, out=np.zeros_like(restored), where=counts > 0)


def _train_gpvae(
    *,
    x_windows: np.ndarray,
    m_windows: np.ndarray,
    valid_windows: np.ndarray,
    n_features: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    hidden_size: int,
    latent_dim: int,
    num_layers: int,
    lr: float,
    beta: float,
    lambda_gp: float,
    seed: int,
    device_str: str,
) -> tuple[GPVAE | None, float | None, str | None]:
    """Optional tuple: (model, last_loss, fallback_reason). Model None => use fallback."""
    random.seed(seed)
    seed_torch(seed, device=device_str)
    if len(x_windows) == 0:
        return None, None, "no_windows"

    model = GPVAE(
        n_features=n_features,
        hidden_size=hidden_size,
        latent_dim=latent_dim,
        num_layers=num_layers,
        dropout=0.0,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)

    x_t = torch.from_numpy(x_windows).float().to(device)
    m_t = torch.from_numpy(m_windows).float().to(device)
    v_t = torch.from_numpy(valid_windows).float().to(device)
    ds = TensorDataset(x_t, m_t, v_t)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    last_loss: float | None = None
    bad_batches = 0
    total_batches = 0
    had_any_valid_batch = False

    model.train()
    for epoch in range(epochs):
        epoch_losses: list[float] = []
        for x_b, m_b, valid_b in loader:
            total_batches += 1
            vm = valid_b.expand(-1, -1, n_features)
            b, t, _ = x_b.shape
            x_hat, mu, logvar, z = model(x_b, m_b)

            recon = (m_b * (x_b - x_hat) ** 2 * vm).sum() / (m_b * vm).sum().clamp(min=1.0)
            # KL per latent dim; mask timesteps
            vm_l = valid_b.expand(-1, -1, mu.size(-1))
            kl_raw = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
            kl = (kl_raw * vm_l).sum() / vm_l.sum().clamp(min=1.0)

            if t > 1:
                dz = (z[:, 1:] - z[:, :-1]).pow(2)
                vm2 = valid_b[:, 1:, :] * valid_b[:, :-1, :]
                vm2e = vm2.expand_as(dz)
                smooth = (dz * vm2e).sum() / vm2e.sum().clamp(min=1.0)
            else:
                smooth = torch.tensor(0.0, device=device)

            loss = recon + beta * kl + lambda_gp * smooth

            if torch.isnan(loss) or torch.isinf(loss):
                bad_batches += 1
                continue

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            epoch_losses.append(float(loss.detach().cpu()))
            had_any_valid_batch = True

        if epoch_losses:
            last_loss = float(np.mean(epoch_losses))

    if bad_batches > 0:
        LOGGER.warning("skipped %s / %s batches due to NaN/Inf loss", bad_batches, total_batches)

    if not had_any_valid_batch or last_loss is None or math.isnan(last_loss):
        return None, last_loss, "training_produced_no_valid_loss"

    return model, last_loss, None


def _impute_with_model(
    model: GPVAE,
    *,
    x_windows: np.ndarray,
    m_windows: np.ndarray,
    device: torch.device,
    n_features: int,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    n_win = x_windows.shape[0]
    out = np.empty_like(x_windows)
    with torch.no_grad():
        for start in range(0, n_win, batch_size):
            end = min(start + batch_size, n_win)
            x_b = torch.from_numpy(x_windows[start:end]).float().to(device)
            m_b = torch.from_numpy(m_windows[start:end]).float().to(device)
            mu, logvar = model.encode(x_b, m_b)
            z = model.reparameterize(mu, logvar)
            x_hat = model.decode(z)
            x_imp = m_b * x_b + (1.0 - m_b) * x_hat
            out[start:end] = x_imp.cpu().numpy()
    return out


def _mean_impute_fallback(values: np.ndarray, raw_missing: np.ndarray) -> np.ndarray:
    """Column-wise observed mean fill (ignores NaN in non-missing cells if any)."""
    out = np.array(values, dtype=np.float64, copy=True)
    n_feat = values.shape[1]
    for j in range(n_feat):
        col = out[:, j]
        m = raw_missing[:, j]
        observed_vals = col[~m]
        if observed_vals.size == 0:
            fill = 0.0
        else:
            fill = float(np.nanmean(observed_vals))
        col[m] = fill
        out[:, j] = col
    return out


def _gpvae_impute_scaled(
    scaled: np.ndarray,
    raw_missing: np.ndarray,
    *,
    window_size: int,
    stride: int,
    batch_size: int,
    epochs: int,
    hidden_size: int,
    latent_dim: int,
    num_layers: int,
    lr: float,
    beta: float,
    lambda_gp: float,
    seed: int,
    device_str: str,
) -> tuple[np.ndarray, float | None, str | None]:
    """Returns (imputed_scaled_full_length, final_loss, fallback_reason)."""
    x_w, m_w, v_w, spans = _make_windows(scaled, window_size=window_size, stride=stride)
    if len(spans) == 0:
        return np.nan_to_num(scaled, nan=0.0), None, None

    device = torch.device(device_str)
    random.seed(seed)
    seed_torch(seed, device=device_str)

    n_features = scaled.shape[1]
    model, last_loss, fb = _train_gpvae(
        x_windows=x_w,
        m_windows=m_w,
        valid_windows=v_w,
        n_features=n_features,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        hidden_size=hidden_size,
        latent_dim=latent_dim,
        num_layers=num_layers,
        lr=lr,
        beta=beta,
        lambda_gp=lambda_gp,
        seed=seed,
        device_str=device_str,
    )

    if model is None:
        LOGGER.warning("GP-VAE fallback to mean imputation: %s", fb)
        # Mean impute in original space then z-score back is messy; impute scaled space
        filled = _mean_impute_fallback(
            np.nan_to_num(scaled, nan=0.0).astype(np.float64),
            raw_missing,
        ).astype(np.float32)
        return filled, last_loss, fb or "model_none"

    imp_w = _impute_with_model(
        model,
        x_windows=x_w,
        m_windows=m_w,
        device=device,
        n_features=n_features,
        batch_size=batch_size,
    )
    restored = _restore_windows(imp_w, spans, n_rows=scaled.shape[0])

    # Detect NaN in output
    if np.isnan(restored).any():
        LOGGER.warning("GP-VAE output contained NaN; fallback to mean imputation")
        filled = _mean_impute_fallback(
            np.nan_to_num(scaled, nan=0.0).astype(np.float64),
            raw_missing,
        ).astype(np.float32)
        return filled, last_loss, "nan_in_reconstruction"

    return restored, last_loss, None


def process_one_csv(
    *,
    src: Path,
    dst: Path,
    window_size: int,
    stride: int,
    batch_size: int,
    epochs: int,
    hidden_size: int,
    latent_dim: int,
    num_layers: int,
    lr: float,
    beta: float,
    lambda_gp: float,
    seed: int,
    device_str: str,
) -> dict:
    """Returns stats dict with keys: kind, rows, numeric_features, missing_ratio, final_loss, error, fallback."""
    df = pd.read_csv(src, low_memory=False)
    assert_unique_timestamps(df, time_col=TIME_COL, source=src)
    data_cols = [c for c in df.columns if c != TIME_COL] if TIME_COL in df.columns else list(df.columns)

    n_rows = len(df)
    n_features = len(data_cols)
    total_cells = int(n_rows * n_features) if n_features else 0
    missing_before = int(df[data_cols].isna().to_numpy().sum()) if data_cols else 0
    miss_ratio = (missing_before / total_cells) if total_cells else 0.0

    print(f"\n---\ninput: {src}\noutput: {dst}\n", flush=True)
    print(
        f"rows={n_rows:,} | numeric_features={n_features} | "
        f"missing_ratio_before={miss_ratio:.6f} | device={device_str} | "
        f"window_size={window_size} | stride={stride} | batch_size={batch_size} | "
        f"epochs={epochs} | seed={seed}",
        flush=True,
    )

    if n_features == 0:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print("no numeric columns, copied directly", flush=True)
        return {
            "kind": "copy_no_numeric",
            "rows": n_rows,
            "numeric_features": 0,
            "missing_ratio": miss_ratio,
            "final_loss": None,
            "error": None,
            "fallback": None,
        }

    if missing_before == 0:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print("no missing values, copied directly", flush=True)
        return {
            "kind": "copy_no_missing",
            "rows": n_rows,
            "numeric_features": n_features,
            "missing_ratio": miss_ratio,
            "final_loss": None,
            "error": None,
            "fallback": None,
        }

    numeric = df[data_cols].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float, copy=True)
    raw_missing = np.isnan(values)

    scaled, mean, std, all_missing_cols = _zscore_observed_only(values)
    if all_missing_cols:
        LOGGER.warning(
            "All-missing columns (fallback mean=0 std=1): %s",
            [data_cols[j] for j in all_missing_cols],
        )

    try:
        imputed_scaled, final_loss, fallback_reason = _gpvae_impute_scaled(
            scaled,
            raw_missing,
            window_size=window_size,
            stride=stride,
            batch_size=batch_size,
            epochs=epochs,
            hidden_size=hidden_size,
            latent_dim=latent_dim,
            num_layers=num_layers,
            lr=lr,
            beta=beta,
            lambda_gp=lambda_gp,
            seed=seed,
            device_str=device_str,
        )
    except Exception as exc:
        LOGGER.exception("GP-VAE train/infer failed; mean imputation fallback")
        imputed_scaled = _mean_impute_fallback(
            np.nan_to_num(scaled, nan=0.0).astype(np.float64),
            raw_missing,
        ).astype(np.float32)
        final_loss = None
        fallback_reason = f"exception: {exc}"

    out_scaled = scaled.copy()
    np.copyto(out_scaled, imputed_scaled, where=raw_missing)
    imputed_values = out_scaled.astype(np.float64) * std + mean
    df[data_cols] = imputed_values

    missing_after = int(df[data_cols].isna().to_numpy().sum())
    assert_unique_timestamps(df, time_col=TIME_COL, source=dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)

    if final_loss is not None:
        print(f"final_training_loss(approx_epoch_mean)={final_loss:.6f}", flush=True)
    if fallback_reason:
        print(f"fallback={fallback_reason}", flush=True)
    print(
        f"filled={missing_before - missing_after:,} remaining_nan={missing_after:,}",
        flush=True,
    )

    return {
        "kind": "imputed" if not fallback_reason else "imputed_fallback",
        "rows": n_rows,
        "numeric_features": n_features,
        "missing_ratio": miss_ratio,
        "final_loss": final_loss,
        "error": None,
        "fallback": fallback_reason,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--window-size", type=int, default=96)
    parser.add_argument("--stride", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lambda-gp", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-files", type=int, default=0, help="Debug: max CSV count (0=all)")

    args = parser.parse_args()
    input_dir = (Path.cwd() / args.input_dir).resolve() if not args.input_dir.is_absolute() else args.input_dir
    output_dir = (Path.cwd() / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir

    used_fallback_layout = False
    if not input_dir.is_dir() and args.input_dir == DEFAULT_INPUT_DIR and _FALLBACK_INPUT.is_dir():
        LOGGER.info(
            "Default preprocess_missing path not found; using project layout %s",
            _FALLBACK_INPUT,
        )
        input_dir = _FALLBACK_INPUT.resolve()
        used_fallback_layout = True
    if used_fallback_layout and args.output_dir == DEFAULT_OUTPUT_DIR:
        output_dir = _FALLBACK_OUTPUT.resolve()

    if args.window_size <= 0 or args.stride <= 0:
        raise SystemExit("--window-size and --stride must be positive")

    device_str = resolve_torch_device(args.device)
    validate_torch_device(device_str)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if not input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {input_dir}")

    sources = sorted(input_dir.rglob("*.csv"))
    if not sources:
        raise SystemExit(f"No CSV files under {input_dir}")
    if args.limit_files > 0:
        sources = sources[: args.limit_files]

    processed = copied = imputed = failed = 0
    failed_records: list[tuple[str, str]] = []

    t0 = time.perf_counter()
    for src in sources:
        rel = src.relative_to(input_dir)
        dst = output_dir / rel
        try:
            if dst.exists() and not args.overwrite:
                raise RuntimeError(f"Refusing to overwrite {dst} (use --overwrite)")

            stats = process_one_csv(
                src=src,
                dst=dst,
                window_size=args.window_size,
                stride=args.stride,
                batch_size=args.batch_size,
                epochs=args.epochs,
                hidden_size=args.hidden_size,
                latent_dim=args.latent_dim,
                num_layers=args.num_layers,
                lr=args.lr,
                beta=args.beta,
                lambda_gp=args.lambda_gp,
                seed=args.seed,
                device_str=device_str,
            )
            processed += 1
            if stats["kind"] in ("copy_no_missing", "copy_no_numeric"):
                copied += 1
            else:
                imputed += 1
        except Exception as exc:
            failed += 1
            processed += 1
            failed_records.append((str(src), str(exc)))
            LOGGER.exception("Failed: %s", src)

    elapsed = time.perf_counter() - t0

    print("\n========== SUMMARY ==========", flush=True)
    print(f"output root: {output_dir}", flush=True)
    print(f"processed CSV count: {processed}", flush=True)
    print(f"copied CSV count: {copied}", flush=True)
    print(f"imputed CSV count: {imputed}", flush=True)
    print(f"failed CSV count: {failed}", flush=True)
    print(f"elapsed_seconds: {elapsed:.1f}", flush=True)
    if failed_records:
        print("--- failed files ---", flush=True)
        for path, reason in failed_records:
            print(f"  {path}\n    reason: {reason}", flush=True)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    raise SystemExit(main())
