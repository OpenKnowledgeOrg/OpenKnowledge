"""Packaged citation intent classifier adapter (torch and transformers, encoder extra only)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from openknowledge_adapters.citation_intent.config import CitationIntentAdapterConfig
from openknowledge_adapters.citation_intent.scorer import PackagedCitationIntentScorer


@asynccontextmanager
async def connect(
    config: CitationIntentAdapterConfig,
) -> AsyncGenerator[PackagedCitationIntentScorer, None]:
    scorer = await asyncio.to_thread(PackagedCitationIntentScorer, config)
    try:
        yield scorer
    finally:
        scorer.close()


__all__ = ["CitationIntentAdapterConfig", "PackagedCitationIntentScorer", "connect"]
