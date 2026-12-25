"""Domain models for packaged citation intent scoring."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    field_validator,
)

PACKAGE_FORMAT: Literal["citation-intent-package/1"] = "citation-intent-package/1"

Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
type ArchKind = Literal["multi_target", "per_target"]
type TaxonomyKind = Literal["7class", "4class"]
type Role7 = Literal["B", "M", "U", "E", "S", "D", "F"]
type Role4 = Literal["background", "uses_or_extends", "compares_supports", "compares_contrasts"]
type ScoreStatus = Literal["ok", "context_unavailable", "invalid_span", "context_too_long"]
type CalibratorKind = Literal["platt_per_class", "temperature_global", "temperature_per_class"]


class DecodeRule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", allow_inf_nan=False)

    threshold: float = Field(gt=0.0, lt=1.0)
    applies_to: str = "calibrated probabilities"
    text: str = ""


class CalibratorMeta(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    kind: CalibratorKind
    sha256: Sha256Hex
    fitted_on: str = ""


class PackageManifest(BaseModel):
    """Subset of ``manifest.json`` required to verify and run a packaged citation-intent model."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    format: Literal["citation-intent-package/1"]
    model_version: str = Field(min_length=1)
    arch: ArchKind
    taxonomy: TaxonomyKind
    roles: tuple[str, ...] = Field(min_length=2)
    max_len: PositiveInt
    dtype: Literal["float32"]
    deterministic: bool
    decode_rule: DecodeRule
    calibrator: CalibratorMeta
    files: Mapping[str, Sha256Hex]

    @field_validator("roles")
    @classmethod
    def _valid_roles(cls, roles: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(roles)) != len(roles):
            raise ValueError(f"roles must be unique, got duplicates in {roles!r}")
        if roles[0] not in ("B", "BG", "background"):
            raise ValueError(
                f"roles[0] must be background ('B', 'BG' or 'background'), got {roles[0]!r}"
            )
        return roles


class CalibratorParams(BaseModel):
    """Post-hoc affine logit calibrator verified by its canonical JSON sha256."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: CalibratorKind
    labels: tuple[str, ...] = Field(min_length=2)
    a: tuple[float, ...] = Field(min_length=2)
    b: tuple[float, ...] = Field(min_length=2)
    lambda_a: float
    lambda_b: float
    slope_bounds: tuple[float, float]
    n: NonNegativeInt
    positives: tuple[float, ...]
    sha256: Sha256Hex


class CitationMentionInput(BaseModel):
    """One citation mention to score.

    Pass all mentions from a sentence together (sharing ``group_key`` or ``(citing_id, text)``)
    so ``multi_target`` sibling attention sees the complete sentence.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    sentence_id: str | int | None = None
    edge_id: str | int | None = None
    citing_id: str | int | None = None
    cited_id: str | int | None = None
    text: str | None = None
    char_start: int | None = None
    char_end: int | None = None
    group_key: str | None = None
    """Optional explicit sentence grouping key (used for nested sentence records)."""


class SentenceTargets(BaseModel):
    """One unique sentence and its deduplicated character spans to score together."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    spans: tuple[tuple[int, int], ...]
    target_indices: tuple[int, ...]


class CitationIntentScore(BaseModel):
    """One scored citation mention, aligned 1-to-1 with its input mention."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sentence_id: str | int | None = None
    edge_id: str | int | None = None
    citing_id: str | int | None = None
    cited_id: str | int | None = None
    char_start: int | None = None
    char_end: int | None = None
    status: ScoreStatus
    probabilities: dict[str, float] | None = None
    predicted_roles: tuple[str, ...] = ()
    primary_role: str | None = None
    confidence: float | None = None
    edge_weight_hint: float | None = None
    model_version: str
    calibrator_sha256: Sha256Hex
    deterministic: bool


class ScoringSummary(BaseModel):
    """Aggregate counts, runtime device and timing of one citation intent scoring pass."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_version: str
    device: str
    versions: dict[str, str]
    citations: NonNegativeInt
    status: dict[ScoreStatus, NonNegativeInt]
    unique_sentences: NonNegativeInt
    backbone_inputs: NonNegativeInt
    seconds: NonNegativeFloat
