"""Build and load the dense Q-networks used throughout the study."""

from hashlib import file_digest
from pathlib import Path
import re

import torch
from torch import nn


def build_model(arch: str) -> nn.Sequential:
    """Build a CPU network with 11 inputs and 3 relative-action outputs."""
    if not isinstance(arch, str) or not re.fullmatch(r"[1-9][0-9]*(?:-[1-9][0-9]*)*", arch):
        raise ValueError(f"invalid hidden widths: {arch!r}")

    input_width = 11
    layers: list[nn.Module] = []
    for width in map(int, arch.split("-")):
        layers.append(nn.Linear(input_width, width, device="cpu", dtype=torch.float32))
        layers.append(nn.ReLU())
        input_width = width
    layers.append(nn.Linear(input_width, 3, device="cpu", dtype=torch.float32))
    return nn.Sequential(*layers)


def load_checkpoint(path: str | Path) -> nn.Sequential:
    """Load a saved Q-network onto the CPU."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["arch"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def checkpoint_digest(path: Path) -> str:
    with path.open("rb") as checkpoint:
        return file_digest(checkpoint, "sha256").hexdigest()
