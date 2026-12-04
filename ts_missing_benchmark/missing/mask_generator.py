from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from ts_missing_benchmark.missing.protocol import MissingnessConfig


@dataclass(frozen=True)
class MissingnessArtifacts:
    """
    Serializable output of benchmark missingness generation.
    """

    masked_history: np.ndarray
    injected_missing_mask: np.ndarray
    original_missing_mask: np.ndarray
    combined_missing_mask: np.ndarray
    audit: dict


def _validate_mask_shape(data: np.ndarray, mask: np.ndarray) -> None:
    if data.shape != mask.shape:
        raise ValueError("data and mask must have the same shape.")


def _stable_seed(base_seed: int, audit_key: str) -> int:
    digest = hashlib.sha256(f"{base_seed}|{audit_key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % (2**32)


def _target_missing_count(eligible_mask: np.ndarray, missing_ratio: float) -> int:
    eligible_count = int(eligible_mask.sum())
    if eligible_count == 0:
        return 0
    return min(eligible_count, int(round(eligible_count * float(missing_ratio))))


def generate_point_mask(
    *,
    eligible_mask: np.ndarray,
    missing_ratio: float,
    seed: int,
) -> np.ndarray:
    """
    Inject point missingness over eligible observed positions only.
    """
    if not 0.0 <= missing_ratio <= 1.0:
        raise ValueError("missing_ratio must be between 0 and 1.")

    target_count = _target_missing_count(eligible_mask, missing_ratio)
    mask = np.zeros_like(eligible_mask, dtype=bool)
    if target_count == 0:
        return mask

    eligible_indices = np.flatnonzero(eligible_mask.reshape(-1))
    rng = np.random.default_rng(seed)
    selected_indices = rng.choice(eligible_indices, size=target_count, replace=False)
    mask.reshape(-1)[selected_indices] = True
    return mask


def generate_block_mask(
    *,
    eligible_mask: np.ndarray,
    missing_ratio: float,
    block_min: int,
    block_max: int,
    seed: int,
) -> np.ndarray:
    """
    Inject contiguous missing blocks on the time axis for each history window.

    The expected shape is (num_windows, lookback, num_features). The generator only
    operates on positions that are originally observed (`eligible_mask == True`).
    """
    if eligible_mask.ndim != 3:
        raise ValueError(
            "Block missingness expects history windows with shape "
            f"(num_windows, lookback, num_features), got {eligible_mask.shape}"
        )
    if not 0.0 <= missing_ratio <= 1.0:
        raise ValueError("missing_ratio must be between 0 and 1.")
    if block_min <= 0 or block_max < block_min:
        raise ValueError("Invalid block range.")

    target_count = _target_missing_count(eligible_mask, missing_ratio)
    injected = np.zeros_like(eligible_mask, dtype=bool)
    if target_count == 0:
        return injected

    rng = np.random.default_rng(seed)
    num_windows, lookback, num_features = eligible_mask.shape
    current_count = 0
    max_attempts = max(1000, target_count * 20)
    attempts = 0

    while current_count < target_count and attempts < max_attempts:
        attempts += 1
        window_idx = int(rng.integers(0, num_windows))
        feature_idx = int(rng.integers(0, num_features))
        remaining = target_count - current_count
        sampled_block_len = int(rng.integers(block_min, block_max + 1))
        block_len = min(lookback, sampled_block_len, max(1, remaining))
        start_max = max(1, lookback - block_len + 1)
        start = int(rng.integers(0, start_max))
        end = start + block_len

        candidate_slice = eligible_mask[window_idx, start:end, feature_idx]
        new_slice = candidate_slice & ~injected[window_idx, start:end, feature_idx]
        added = int(new_slice.sum())
        if added == 0:
            continue

        injected[window_idx, start:end, feature_idx] |= new_slice
        current_count += added

    return injected


def generate_mcar_mask(shape: tuple[int, ...], missing_ratio: float, seed: int = 2024) -> np.ndarray:
    """
    Backward-compatible alias for point missingness on fully observed arrays.
    """
    eligible_mask = np.ones(shape, dtype=bool)
    return generate_point_mask(
        eligible_mask=eligible_mask,
        missing_ratio=missing_ratio,
        seed=seed,
    )


def apply_mask(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Replace masked positions with np.nan.
    """
    _validate_mask_shape(data, mask)
    masked = data.astype(float).copy()
    masked[mask] = np.nan
    return masked


def apply_benchmark_missingness(
    *,
    history_windows: np.ndarray,
    original_missing_mask: np.ndarray,
    config: MissingnessConfig,
    base_seed: int,
    audit_key: str,
) -> MissingnessArtifacts:
    """
    Apply benchmark missingness to history windows only.

    `original_missing_mask` marks missing values already present in the raw data.
    New benchmark missingness is injected only on originally observed positions.
    """
    _validate_mask_shape(history_windows, original_missing_mask)

    if config.apply_to != "history_only":
        raise ValueError(
            f"Unsupported missingness target: {config.apply_to}. "
            "v0.1 only allows history_only."
        )

    derived_seed = _stable_seed(base_seed=base_seed, audit_key=audit_key)
    eligible_mask = ~original_missing_mask.astype(bool)

    if config.missing_type == "point":
        injected_mask = generate_point_mask(
            eligible_mask=eligible_mask,
            missing_ratio=config.missing_ratio,
            seed=derived_seed,
        )
    elif config.missing_type == "block":
        injected_mask = generate_block_mask(
            eligible_mask=eligible_mask,
            missing_ratio=config.missing_ratio,
            block_min=int(config.block_min),
            block_max=int(config.block_max),
            seed=derived_seed,
        )
    else:
        raise ValueError(f"Unsupported missingness type: {config.missing_type}")

    combined_missing_mask = original_missing_mask.astype(bool) | injected_mask
    masked_history = apply_mask(history_windows, combined_missing_mask)

    audit_payload = {
        "protocol_version": config.protocol_version,
        "audit_key": audit_key,
        "base_seed": int(base_seed),
        "derived_seed": int(derived_seed),
        "config": config.to_dict(),
        "history_shape": list(history_windows.shape),
        "eligible_observed_count": int(eligible_mask.sum()),
        "original_missing_count": int(original_missing_mask.sum()),
        "injected_missing_count": int(injected_mask.sum()),
        "combined_missing_count": int(combined_missing_mask.sum()),
        "realized_missing_ratio_over_eligible": (
            float(injected_mask.sum() / eligible_mask.sum())
            if int(eligible_mask.sum()) > 0
            else 0.0
        ),
        "audit_signature": hashlib.sha256(
            json.dumps(
                {
                    "audit_key": audit_key,
                    "base_seed": int(base_seed),
                    "derived_seed": int(derived_seed),
                    "config": config.to_dict(),
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest(),
    }

    return MissingnessArtifacts(
        masked_history=masked_history,
        injected_missing_mask=injected_mask,
        original_missing_mask=original_missing_mask.astype(bool).copy(),
        combined_missing_mask=combined_missing_mask,
        audit=audit_payload,
    )