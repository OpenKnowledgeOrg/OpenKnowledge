"""Configuration for loading a packaged citation intent model."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, PositiveInt

type DeviceChoice = Literal["auto", "cuda", "mps", "cpu"]


class CitationIntentAdapterConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    package_dir: Path
    device: DeviceChoice = "auto"
    batch_size: PositiveInt = 32
    require_gpu: bool = False
    """If true, fail immediately when CUDA is unavailable instead of falling back to CPU."""
