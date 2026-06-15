from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

MissingnessType = Literal["point", "block"]
MissingnessApplyTo = Literal["history_only"]
SUPPORTED_MISSING_RATIOS = (0.05, 0.10, 0.20, 0.30)


@dataclass(frozen=True)
class MissingnessConfig:
    """
    Benchmark missingness protocol v0.1.

    The protocol intentionally supports only defensible interventions on
    historical inputs:
    - point: independent pointwise removal over observed history cells
    - block: contiguous removal on the time axis within each history window
    """

    protocol_version: str
    missing_type: MissingnessType
    missing_ratio: float
    apply_to: MissingnessApplyTo = "history_only"
    block_min: int | None = None
    block_max: int | None = None

    def __post_init__(self) -> None:
        if self.protocol_version != "v0.1":
            raise ValueError(
                f"Unsupported missingness protocol version: {self.protocol_version}"
            )
        if self.missing_type not in {"point", "block"}:
            raise ValueError(
                f"Unsupported missingness type: {self.missing_type}. "
                "Supported types: point, block"
            )
        if self.apply_to != "history_only":
            raise ValueError(
                f"Unsupported missingness application target: {self.apply_to}. "
                "Only 'history_only' is supported in v0.1."
            )
        if not 0.0 <= float(self.missing_ratio) <= 1.0:
            raise ValueError("missing_ratio must be between 0 and 1.")
        if self.missing_type == "block":
            if self.block_min is None or self.block_max is None:
                raise ValueError("block_min and block_max are required for block missingness.")
            if self.block_min <= 0 or self.block_max < self.block_min:
                raise ValueError("Invalid block range.")

    def to_dict(self) -> dict:
        payload = asdict(self)
        if self.missing_type != "block":
            payload.pop("block_min", None)
            payload.pop("block_max", None)
        return payload


def _legacy_missing_type(name: str) -> str:
    normalized = str(name).strip().lower()
    if normalized == "mcar":
        return "point"
    return normalized


def resolve_single_missingness_config(config: dict) -> MissingnessConfig:
    """
    Resolve a single missingness configuration.

    Preferred schema:
    missingness:
      protocol_version: v0.1
      apply_to: history_only
      type: point | block
      ratio: 0.10
      block_min: 4
      block_max: 24

    Legacy schema is still accepted for backwards compatibility:
    missing:
      mechanism: mcar | block
      ratio: 0.1
      block_min: 4
      block_max: 24
    """
    if "missingness" in config:
        missingness = config["missingness"]
        return MissingnessConfig(
            protocol_version=str(missingness.get("protocol_version", "v0.1")),
            missing_type=_legacy_missing_type(missingness["type"]),
            missing_ratio=float(missingness["ratio"]),
            apply_to=str(missingness.get("apply_to", "history_only")),
            block_min=(
                int(missingness["block_min"])
                if missingness.get("block_min") is not None
                else None
            ),
            block_max=(
                int(missingness["block_max"])
                if missingness.get("block_max") is not None
                else None
            ),
        )

    missing = config["missing"]
    return MissingnessConfig(
        protocol_version="v0.1",
        missing_type=_legacy_missing_type(missing["mechanism"]),
        missing_ratio=float(missing["ratio"]),
        apply_to="history_only",
        block_min=int(missing["block_min"]) if missing.get("block_min") is not None else None,
        block_max=int(missing["block_max"]) if missing.get("block_max") is not None else None,
    )


def resolve_missingness_grid(config: dict) -> list[MissingnessConfig]:
    """
    Resolve a list of benchmark missingness settings for grid experiments.

    Preferred schema:
    missingness:
      protocol_version: v0.1
      apply_to: history_only
      ratios: [0.05, 0.10, 0.20, 0.30]
      types:
        - type: point
        - type: block
          block_min: 4
          block_max: 24

    Legacy schema is still accepted from experiment_grid.missing_* fields.
    """
    if "missingness" in config:
        missingness = config["missingness"]
        ratios = [float(value) for value in missingness["ratios"]]
        if not ratios:
            raise ValueError("missingness.ratios must contain at least one ratio.")
        include_clean_reference = bool(missingness.get("include_clean_reference", True))
        if include_clean_reference and 0.0 not in ratios:
            ratios = [0.0, *ratios]

        type_entries = missingness["types"]
        if not isinstance(type_entries, list) or not type_entries:
            raise ValueError("missingness.types must be a non-empty list.")

        protocol_version = str(missingness.get("protocol_version", "v0.1"))
        apply_to = str(missingness.get("apply_to", "history_only"))

        resolved: list[MissingnessConfig] = []
        clean_reference_added = False
        for entry in type_entries:
            missing_type = _legacy_missing_type(entry["type"])
            for ratio in ratios:
                if ratio == 0.0:
                    if clean_reference_added:
                        continue
                    clean_reference_added = True
                resolved.append(
                    MissingnessConfig(
                        protocol_version=protocol_version,
                        missing_type=missing_type,
                        missing_ratio=ratio,
                        apply_to=apply_to,
                        block_min=(
                            int(entry["block_min"])
                            if entry.get("block_min") is not None
                            else None
                        ),
                        block_max=(
                            int(entry["block_max"])
                            if entry.get("block_max") is not None
                            else None
                        ),
                    )
                )
        return resolved

    grid = config["experiment_grid"]
    ratios = [float(value) for value in grid["missing_ratios"]]
    if 0.0 not in ratios:
        ratios = [0.0, *ratios]
    mechanisms = [_legacy_missing_type(value) for value in grid["missing_mechanisms"]]

    resolved = []
    clean_reference_added = False
    for missing_type in mechanisms:
        for ratio in ratios:
            if ratio == 0.0:
                if clean_reference_added:
                    continue
                clean_reference_added = True
            resolved.append(
                MissingnessConfig(
                    protocol_version="v0.1",
                    missing_type=missing_type,
                    missing_ratio=ratio,
                    apply_to="history_only",
                    block_min=int(grid["block_min"]) if missing_type == "block" else None,
                    block_max=int(grid["block_max"]) if missing_type == "block" else None,
                )
            )
    return resolved
