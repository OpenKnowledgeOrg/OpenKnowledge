"""Inputs, weights and explained results of the OK-Score."""

import math
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from types import MappingProxyType
from typing import Annotated, Final, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    model_validator,
)

from openknowledge_contracts.api import CorpusId

# Provisional: which signals the first version has is still a team decision. Open access, released
# code and public reception are not here because nobody has defined or loaded them yet. Adding a
# signal must not break readers, so they have to accept names they do not know.
SignalName = Literal["relevance", "recency_velocity", "graph_authority", "archetype_boost"]
BuiltinPresetName = Literal["balanced", "foundational", "recent_rising"]
PresetName = BuiltinPresetName | Literal["custom"]
# (citing, cited)
type CitationEdge = tuple[CorpusId, CorpusId]

SIGNALS: Final[tuple[SignalName, ...]] = (
    "relevance",
    "recency_velocity",
    "graph_authority",
    "archetype_boost",
)
# Provisional, taken from the prototype: the total of a retracted paper is multiplied by this.
RETRACTION_FACTOR: Final = 0.4
# Dot products of normalized float32 vectors overshoot 1 slightly.
COSINE_TOLERANCE = 1e-4


def _cosine(value: float) -> float:
    if abs(value) > 1 + COSINE_TOLERANCE:
        raise ValueError("cosine similarity must be within [-1, 1]")
    return min(1.0, max(-1.0, value))


NonNegative = Annotated[float, Field(ge=0)]
Unit = Annotated[float, Field(ge=0, le=1)]
Cosine = Annotated[float, AfterValidator(_cosine)]


class Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
        hide_input_in_errors=True,
    )


class ScoreWeights(Record):
    """Slider positions. Only their ratios matter, so they need not add up to 1."""

    relevance: NonNegative = 0.0
    recency_velocity: NonNegative = 0.0
    graph_authority: NonNegative = 0.0
    archetype_boost: NonNegative = 0.0

    @model_validator(mode="after")
    def check_any_positive(self) -> Self:
        if not any(self.requested().values()):
            raise ValueError("at least one weight must be positive")
        return self

    def requested(self) -> dict[SignalName, float]:
        return {
            "relevance": self.relevance,
            "recency_velocity": self.recency_velocity,
            "graph_authority": self.graph_authority,
            "archetype_boost": self.archetype_boost,
        }

    def normalized(self, available: AbstractSet[SignalName]) -> dict[SignalName, float]:
        """Share a total weight of 1 among the available signals, in proportion to the sliders.

        A signal with weight zero is switched off and stays at zero. If that leaves no available
        signal with a positive weight, the result is empty.
        """
        weights: dict[SignalName, float] = {
            name: w for name, w in self.requested().items() if name in available
        }
        top = max(weights.values(), default=0.0)
        if top == 0:
            return {}
        # Scaling by the largest first keeps the sum finite for any finite weights.
        total = math.fsum(w / top for w in weights.values())
        return {name: w / top / total for name, w in weights.items()}


PRESETS: Final[Mapping[BuiltinPresetName, ScoreWeights]] = MappingProxyType(
    {
        "balanced": ScoreWeights(
            relevance=0.40, recency_velocity=0.25, graph_authority=0.25, archetype_boost=0.10
        ),
        "foundational": ScoreWeights(
            relevance=0.30, recency_velocity=0.10, graph_authority=0.50, archetype_boost=0.10
        ),
        "recent_rising": ScoreWeights(
            relevance=0.30, recency_velocity=0.50, graph_authority=0.10, archetype_boost=0.10
        ),
    }
)


class CosineReference(Record):
    """The cosines of one embedding model that mean unrelated (floor) and fully related (ceiling).

    Measure both for the model that made the vectors, on the kind of pairs that are scored. Models
    differ in the cosine they give unrelated texts, and so do query-paper and paper-paper pairs of
    one model, so random paper pairs are no floor for scoring papers against a query.
    """

    floor: Cosine
    ceiling: Cosine

    @model_validator(mode="after")
    def check_order(self) -> Self:
        if self.floor >= self.ceiling:
            raise ValueError("the floor must be below the ceiling")
        return self

    def scale(self, cosine: float) -> float:
        return min(1.0, max(0.0, (cosine - self.floor) / (self.ceiling - self.floor)))


class PaperSignalInput(Record):
    """What is known about one paper of the subgraph. ``None`` means unknown, never zero."""

    corpusid: CorpusId
    year: int | None = None
    citation_count: NonNegativeInt | None = None
    bm25_score: NonNegative | None = None
    # Similarity to the query or to the seeds, whichever the caller ranks by. It only counts with
    # a CosineReference. Leave it out for a paper without a vector, since 0 is a real similarity.
    semantic_cosine: Cosine | None = None
    fwci: NonNegative | None = None
    # OpenAlex citation_normalized_percentile.value, a fraction. 0.94 is the 94th percentile.
    citation_percentile: Unit | None = None
    archetype_main_tags: tuple[str, ...] | None = None
    archetype_unsure: bool = False
    # Only True lowers the score. None means that nobody checked.
    retracted: bool | None = None


class SignalBreakdown(Record):
    signal: SignalName
    available: bool
    raw: float | None
    normalized: Unit | None
    # Stands in for the missing value of a signal that other papers have. It was not measured.
    assumed: Unit | None
    requested_weight: NonNegative
    # The share of the total after signals that no paper has gave up theirs. It is the same for
    # all papers, except that it is 0 for a paper without any weighted signal.
    weight_effective: Unit
    # weight_effective times the normalized or assumed value.
    contribution: Unit
    explanation: Annotated[str, Field(min_length=1)]


class OKScoreResult(Record):
    corpusid: CorpusId
    # The sum of the contributions, times the retraction factor if there is one.
    total: Unit
    # The total on the 0 to 5 scale of the web app, rounded for display.
    display_score: Annotated[float, Field(ge=0, le=5)]
    preset: PresetName
    # None unless the paper is known to be retracted.
    retraction_factor: Unit | None
    active_signals: tuple[SignalName, ...]
    missing_signals: tuple[SignalName, ...]
    breakdown: tuple[SignalBreakdown, ...]

    @property
    def has_signal(self) -> bool:
        """Whether anything that counts was measured. If not, the total of 0 means unknown."""
        return any(part.available and part.requested_weight > 0 for part in self.breakdown)
