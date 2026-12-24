"""Text encoders for embedding runs: torch and transformers, in the GPU image only."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

from openknowledge_adapters.encoders.archetype import ArchetypeEncoder
from openknowledge_adapters.encoders.config import EncoderConfig
from openknowledge_adapters.encoders.model import TransformerEncoder


@asynccontextmanager
async def connect(config: EncoderConfig) -> AsyncGenerator[TransformerEncoder, None]:
    encoder = await asyncio.to_thread(TransformerEncoder, config)
    try:
        yield encoder
    finally:
        encoder.close()


@asynccontextmanager
async def connect_archetype(
    bundle: Path, *, max_tokens: int, require_gpu: bool = True
) -> AsyncGenerator[ArchetypeEncoder, None]:
    """The archetype classifier of a downloaded, sha256-checked bundle."""
    encoder = await asyncio.to_thread(
        partial(ArchetypeEncoder, bundle, max_tokens=max_tokens, require_gpu=require_gpu)
    )
    try:
        yield encoder
    finally:
        encoder.close()


__all__ = [
    "ArchetypeEncoder",
    "EncoderConfig",
    "TransformerEncoder",
    "connect",
    "connect_archetype",
]
