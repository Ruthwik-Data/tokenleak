"""Detects whether local fine-tuning dependencies and hardware are available.

Never imports torch/transformers/peft/datasets at module scope — only
inside ``check_environment()``, via ``importlib.util.find_spec`` first and a
real import second — so importing this module (and therefore
``tokenleak train check``) never requires the optional ``[train]`` extras.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

REQUIRED_PACKAGES = ("torch", "transformers", "peft", "datasets")


@dataclass
class EnvironmentReport:
    training_extras_available: bool
    missing_packages: list
    device: str  # "cuda" | "mps" | "cpu" | "unknown"
    device_detail: str

    def to_dict(self) -> dict:
        return {
            "training_extras_available": self.training_extras_available,
            "missing_packages": self.missing_packages,
            "device": self.device,
            "device_detail": self.device_detail,
        }


def check_environment() -> EnvironmentReport:
    """Report which training packages are importable and, if all of them
    are, which device (CUDA/MPS/CPU) training would run on. Never raises —
    a missing package or unavailable accelerator is a normal, reportable
    outcome, not an error."""
    missing = [pkg for pkg in REQUIRED_PACKAGES if importlib.util.find_spec(pkg) is None]
    if missing:
        return EnvironmentReport(
            training_extras_available=False,
            missing_packages=missing,
            device="unknown",
            device_detail="Training extras not installed; device cannot be probed.",
        )

    try:
        import torch
    except ImportError as e:
        return EnvironmentReport(
            training_extras_available=False,
            missing_packages=["torch"],
            device="unknown",
            device_detail=f"torch failed to import: {e}",
        )

    if torch.cuda.is_available():
        device, detail = "cuda", torch.cuda.get_device_name(0)
    elif getattr(getattr(torch, "backends", None), "mps", None) is not None and torch.backends.mps.is_available():
        device, detail = "mps", "Apple Metal Performance Shaders"
    else:
        device, detail = "cpu", "No GPU/MPS detected; training will run on CPU (slow beyond a tiny smoke test)."

    return EnvironmentReport(training_extras_available=True, missing_packages=[], device=device, device_detail=detail)
