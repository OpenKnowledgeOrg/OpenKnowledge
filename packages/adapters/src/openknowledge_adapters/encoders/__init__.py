"""Text encoders for embedding runs: torch and transformers, in the GPU image only."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

from openknowledge_adapters.encoders.config import EncoderConfig
from openknowledge_adapters.encoders.model import TransformerEncoder
from openknowledge_adapters.encoders.topic import TopicEncoder


@asynccontextmanager
async def connect(config: EncoderConfig) -> AsyncGenerator[TransformerEncoder, None]:
    encoder = await asyncio.to_thread(TransformerEncoder, config)
    try:
        yield encoder
    finally:
        encoder.close()


@asynccontextmanager
async def connect_topic(
    folder: Path, *, max_tokens: int, classes: int, require_gpu: bool = True
) -> AsyncGenerator[TopicEncoder, None]:
    """OpenAlex's topic classifier of a downloaded release folder."""
    encoder = await asyncio.to_thread(
        partial(
            TopicEncoder, folder, max_tokens=max_tokens, classes=classes, require_gpu=require_gpu
        )
    )
    try:
        yield encoder
    finally:
        encoder.close()


__all__ = ["EncoderConfig", "TopicEncoder", "TransformerEncoder", "connect", "connect_topic"]
