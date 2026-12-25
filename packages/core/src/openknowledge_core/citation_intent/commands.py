"""Commands and results of the citation intent feature."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, model_validator

from openknowledge_core.citation_intent.models import ScoreStatus, ScoringSummary


class ScoreCitationIntentFile(BaseModel):
    """Score a Parquet or JSONL file of citation mentions with a verified package."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    package_dir: Path
    input_path: Path
    output_path: Path
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    batch_size: int = Field(32, ge=1, le=1024)

    @model_validator(mode="after")
    def _distinct_io_paths(self) -> Self:
        if self.input_path.resolve() == self.output_path.resolve():
            raise ValueError("--output must not overwrite --input")
        return self


class ScoreCitationIntentResult(BaseModel):
    """JSON summary printed by ``okp citation-intent score``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    output: str
    model_version: str
    device: str
    versions: dict[str, str]
    citations: NonNegativeInt
    status: dict[ScoreStatus, NonNegativeInt]
    unique_sentences: NonNegativeInt
    backbone_inputs: NonNegativeInt
    seconds: NonNegativeFloat

    @classmethod
    def from_summary(cls, output_path: Path, summary: ScoringSummary) -> ScoreCitationIntentResult:
        return cls(
            output=str(output_path),
            model_version=summary.model_version,
            device=summary.device,
            versions=dict(summary.versions),
            citations=summary.citations,
            status=dict(summary.status),
            unique_sentences=summary.unique_sentences,
            backbone_inputs=summary.backbone_inputs,
            seconds=summary.seconds,
        )
