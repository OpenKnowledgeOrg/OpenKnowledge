"""What the duplicate detection reads: live rows of a few tables, as Parquet in GCS."""

from __future__ import annotations

from typing import Annotated, NamedTuple
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, NonNegativeInt, StringConstraints

from openknowledge_contracts.datasets import ReleaseId
from openknowledge_contracts.manifests import Crc32cBase64, Producer

PREFIX = "duplicates/input"
PARQUET = "application/vnd.apache.parquet"

ExportId = Annotated[str, StringConstraints(pattern=r"^\d{8}$")]
"""``YYYYMMDD``, the build id the detection run takes over."""


class ExportDataset(NamedTuple):
    name: str
    parts: int
    """Files the key range is split into, each written by its own query."""


DATASETS = (
    ExportDataset("papers", 64),
    ExportDataset("xwalk", 8),
    ExportDataset("abstracts", 8),
    ExportDataset("openalex_works", 16),
)

# The applied markers a manifest records, so a run can tell what it was built from.
RELEASE_TARGETS = (
    "papers",
    "paper_xwalk",
    "paper_xwalk@openalex_works",
    "paper_abstract_best",
    "paper_abstract_best@openalex_works",
    "openalex_works",
)
# Read tables built from papers, which may lag it by a build.
BUILT_FROM_PAPERS = ("paper_xwalk", "paper_abstract_best")


class LiveTable(NamedTuple):
    uuid: UUID
    block: int
    """The highest block number of its parts: an insert or a mutation raises it, a merge not."""


class KeyRange(NamedTuple):
    start: int
    stop: int
    """Exclusive."""


def key_ranges(low: int, high: int, parts: int) -> list[KeyRange]:
    """Split ``[low, high]`` into at most ``parts`` adjacent ranges of equal width."""
    step = -(-(high - low + 1) // parts)
    return [KeyRange(start, min(start + step, high + 1)) for start in range(low, high + 1, step)]


class ExportFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    """Relative to the export, as ``<dataset>/part-NNNNN.parquet``."""
    rows: NonNegativeInt
    size: NonNegativeInt
    crc32c: Crc32cBase64
    generation: int
    key_start: NonNegativeInt
    key_stop: NonNegativeInt


class ExportManifest(BaseModel):
    """Written last: an export without one is incomplete, and its files are not to be read."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    export_id: ExportId
    started_at: AwareDatetime
    finished_at: AwareDatetime
    producer: Producer
    releases: dict[str, ReleaseId]
    behind_papers: tuple[str, ...]
    """Read tables built from an older papers release than the one ``papers`` holds."""
    rows: dict[str, NonNegativeInt]
    files: dict[str, tuple[ExportFile, ...]]
