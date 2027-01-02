"""Similarity to the seeds for the OK-Score, from the vectors in ClickHouse ``paper_vectors``."""

import logging
import math
from array import array
from base64 import b64decode
from binascii import Error as Base64Error
from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Final

from openknowledge_contracts.api import CorpusId
from openknowledge_contracts.graph import GraphExploreRequest, NodeOKScore
from services.graph.clickhouse import ClickHouseClient, ClickHouseError
from services.graph.explore import Archetypes, OKScorerAdapter, Subgraph
from services.graph.scoring import CosineReference, OKScorer, RelevanceSignalProvider
from services.http import run_blocking

logger = logging.getLogger("openknowledge.graph")

# By embedding run: the 90th percentile of papers on different topics, and the 95th of useful
# papers on the same topic. Measured for OK-103 on 861 and 595 pairs from 10 topics.
COSINE_REFERENCES: Final[Mapping[str, CosineReference]] = MappingProxyType(
    {"granite-r2-v1": CosineReference(floor=0.73, ceiling=0.93)}
)

# A paper loaded twice keeps both rows until ClickHouse merges them.
VECTORS_SQL = (
    "SELECT corpusid, base64Encode(vector_int8) AS vector FROM paper_vectors "
    "WHERE run = {run:String} AND corpusid IN ids "
    "ORDER BY corpusid, loaded_at DESC, source_generation DESC LIMIT 1 BY corpusid"
)


class PaperVectorLookup:
    """Implements ``SubgraphVectorLookup`` for one embedding run."""

    def __init__(self, client: ClickHouseClient, run: str) -> None:
        self._client = client
        self.model_id: str | None = run

    async def get_vectors(
        self, corpusids: Sequence[CorpusId]
    ) -> Mapping[CorpusId, Sequence[float]]:
        try:
            rows = await self._client.query(
                VECTORS_SQL,
                {"param_run": self.model_id or ""},
                {"ids": [int(corpusid) for corpusid in corpusids]},
            )
        except ClickHouseError as error:
            # The pipeline goes on without vectors and does not log the code, such as 497 for a
            # missing grant.
            if error.code and error.code.isdecimal():
                logger.warning("paper vectors: ClickHouse error code %s", error.code)
            raise
        return await run_blocking(_unit_vectors, rows)


def _unit_vectors(rows: Sequence[Mapping[str, Any]]) -> dict[CorpusId, Sequence[float]]:
    found: dict[CorpusId, Sequence[float]] = {}
    try:
        for row in rows:
            vector = array("b", b64decode(row["vector"], validate=True))
            if length := math.hypot(*vector):
                found[str(row["corpusid"])] = array("f", [value / length for value in vector])
    except (KeyError, TypeError, Base64Error):
        raise ClickHouseError("Invalid ClickHouse vector", status=503) from None
    return found


class SeedSimilarityScorer(OKScorerAdapter):
    """The OK-Score whose relevance is a paper's cosine to the most similar seed.

    Without the vector of any seed it scores like ``OKScorerAdapter``.
    """

    uses_vectors = True

    def __init__(self, reference: CosineReference) -> None:
        super().__init__(
            OKScorer({"relevance": RelevanceSignalProvider(cosine_reference=reference)})
        )
        self._without_seeds = OKScorerAdapter()

    async def score(
        self, request: GraphExploreRequest, subgraph: Subgraph, archetypes: Archetypes
    ) -> Mapping[str, NodeOKScore]:
        if not any(not paper.hop and paper.id in subgraph.vectors for paper in subgraph.papers):
            return await self._without_seeds.score(request, subgraph, archetypes)
        compared = await run_blocking(_with_similarity, subgraph)
        return await super().score(request, compared, archetypes)


def _with_similarity(subgraph: Subgraph) -> Subgraph:
    vectors = subgraph.vectors
    # Lists, because reading an array creates a new number for every value, every time.
    seeds = [list(vectors[p.id]) for p in subgraph.papers if not p.hop and p.id in vectors]
    similarity = {
        paper: max(math.sumprod(values, seed) for seed in seeds)
        for paper, vector in vectors.items()
        for values in (list(vector),)
    }
    # A paper that the search found keeps its cosine from there if its vector is missing.
    papers = (replace(p, similarity=similarity.get(p.id, p.similarity)) for p in subgraph.papers)
    return replace(subgraph, papers=tuple(papers))
