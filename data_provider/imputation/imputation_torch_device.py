"""Resolve and validate torch device strings for PyPOTS imputation CLI scripts."""

from __future__ import annotations

import numpy as np
import torch

_PYTORCH_CUDA_HELP = (
    "Install a CUDA-enabled PyTorch build from https://pytorch.org/get-started/locally/. "
    "On Windows with RTX 50-series (sm_120), use this repo's requirements-pytorch-cuda.txt "
    "(nightly cu128)."
)


def resolve_torch_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(
                "CUDA was requested (--device cuda) but torch.cuda.is_available() is False. "
                f"Installed torch={torch.__version__}, torch.version.cuda={getattr(torch.version, 'cuda', None)}. "
                f"{_PYTORCH_CUDA_HELP}"
            )
        return "cuda"
    return "cpu"


def validate_torch_device(device: str) -> None:
    """Ensure CUDA actually runs a kernel (catches sm/CC mismatches where cuda still reports True)."""
    if device != "cuda":
        return
    try:
        torch.zeros(1, device="cuda", dtype=torch.float32).cpu()
    except Exception as exc:
        raise SystemExit(
            "CUDA was selected but a tensor could not execute on the GPU "
            f"(often PyTorch build lacks support for this GPU architecture). "
            f"torch={torch.__version__}. Underlying error: {exc}. {_PYTORCH_CUDA_HELP}"
        ) from exc


def seed_torch(seed: int, *, device: str) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
