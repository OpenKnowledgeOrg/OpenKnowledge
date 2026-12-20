"""Read complete touched works from an audited, immutable paper_groups publication."""

from itertools import batched
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_core.duplicates.projection import CitationSnapshot, Groups, Membership

# Even a POST puts parameters in the URL. Keep 256 encoded UInt64s near 6 KiB.
_BATCH = 256
_MEMBER = TypeAdapter(Membership)
TABLE = (
    "SELECT uuid, total_rows FROM system.tables WHERE database = currentDatabase() "
    "AND name = 'paper_groups' AND engine = 'MergeTree'"
)
LOOKUP = (
    "SELECT corpusid, work_group, evidence FROM paper_groups "
    "WHERE corpusid IN {ids:Array(UInt64)} LIMIT {cap:UInt64}"
)
# Never filter out an unexpected tier or build. It would look like a singleton.
EXPAND = (
    "SELECT corpusid, record_keep, work_group, build_id, tier, n_listings, n_versions, "
    "evidence, rule_version, is_hidden FROM paper_groups "
    "WHERE work_group IN {works:Array(UInt64)} LIMIT {cap:UInt64}"
)


class GroupBuild(BaseModel):
    """Supplied by the trusted publisher, never inferred from the live table."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    build_id: int = Field(strict=True, gt=0, lt=2**32)
    rule_version: str = Field(min_length=1)
    table_uuid: UUID
    rows: int = Field(strict=True, ge=0)
    snapshot: CitationSnapshot


def _paper(value: object) -> int:
    if type(value) is not int or not 0 <= value < 2**64:
        raise ValueError("Expected a UInt64 paper ID")
    return value


def _evidence(value: object) -> int:
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError("Expected a UInt32 evidence bitmask")
    return value


class ClickHouseMemberships:
    def __init__(self, client: ClickHouseClient, build: GroupBuild) -> None:
        self._client = client
        self._build = build

    async def _check(self) -> None:
        # Detect a table swap or incomplete load. In-place writes must remain disabled.
        rows = await self._client.rows(TABLE)
        pin = self._build
        expected = {"uuid": str(pin.table_uuid), "total_rows": pin.rows}
        if not pin.table_uuid.int or rows != [expected]:
            raise ValueError("Expected the published paper_groups table and row count")

    async def groups(self, ids: tuple[int, ...], *, raw_limit: int) -> Groups:
        """Cover only the supplied IDs. New traversal frontiers require their own lookup."""
        if type(raw_limit) is not int or raw_limit < 1 or len(ids) > raw_limit:
            raise ValueError("Membership input limit exceeded")
        requested = {_paper(i) for i in ids}
        await self._check()
        hits: dict[int, tuple[int, int]] = {}
        for batch in batched(sorted(requested), _BATCH):
            found = await self._client.rows(LOOKUP, ids=str(list(batch)), cap=str(len(batch) + 1))
            for row in found:
                paper = _paper(row["corpusid"])
                if paper not in requested or paper in hits:
                    raise ValueError("Unexpected or duplicate paper_groups hit")
                hits[paper] = (_paper(row["work_group"]), _evidence(row["evidence"]))

        members: list[Membership] = []
        for batch in batched(sorted({work for work, _ in hits.values()}), _BATCH):
            remaining = raw_limit - len(members)
            rows = await self._client.rows(EXPAND, works=str(list(batch)), cap=str(remaining + 1))
            if len(rows) > remaining:
                raise ValueError("Membership expansion limit exceeded")
            works = set(batch)
            for row in rows:
                rule, hidden = row.pop("rule_version"), row.pop("is_hidden")
                if "evidence" not in row:
                    raise ValueError("Missing paper_groups evidence bitmask")
                member = _MEMBER.validate_python(row, strict=True)
                paper, work = _paper(member.corpusid), _paper(member.work_group)
                evidence = _evidence(member.evidence)
                if (
                    work not in works
                    or rule != self._build.rule_version
                    or hidden is not (paper != _paper(member.record_keep))
                ):
                    raise ValueError("Inconsistent paper_groups membership")
                if paper in requested and hits.pop(paper, None) != (work, evidence):
                    raise ValueError("Unexpected paper_groups membership after expansion")
                members.append(member)
        if hits:
            raise ValueError("Missing paper_groups membership after expansion")
        await self._check()
        return Groups(self._build.build_id, members, snapshot=self._build.snapshot)
