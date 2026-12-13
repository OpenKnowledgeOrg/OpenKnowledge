"""Text encoders for embedding runs: torch and transformers, in the GPU image only."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from openknowledge_adapters.encoders.config import EncoderConfig
from openknowledge_adapters.encoders.model import TransformerEncoder


@asynccontextmanager
async def connect(config: EncoderConfig) -> AsyncGenerator[TransformerEncoder, None]:
    encoder = await asyncio.to_thread(TransformerEncoder, config)
    try:
        yield encoder
    finally:
        encoder.close()


__all__ = ["EncoderConfig", "TransformerEncoder", "connect"]
