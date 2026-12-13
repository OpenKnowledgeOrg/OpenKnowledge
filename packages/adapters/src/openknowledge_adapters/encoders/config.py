from __future__ import annotations

from pydantic import BaseModel, ConfigDict, PositiveFloat, PositiveInt


class EncoderConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    revision: str
    weights_file: str
    weights_sha256: str
    max_tokens: PositiveInt
    require_gpu: bool = True
    """A task without a GPU fails at once instead of running on the CPU for hours."""
    sample_seconds: PositiveFloat = 5.0
