"""Google Cloud Batch, which archives each shard on its own short-lived machine."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager

import aiohttp
from gcloud.aio.auth import Token

from openknowledge_adapters.batch.config import BatchConfig
from openknowledge_adapters.batch.duplicates import (
    CloudDetectJobs,
    DetectBatchConfig,
    detect_job_id,
    detect_spec,
)
from openknowledge_adapters.batch.embed import (
    CloudEmbedJobs,
    EmbedBatchConfig,
    embed_spec,
    tag_spec,
)
from openknowledge_adapters.batch.jobs import CloudBatchJobs, convert_spec, job_spec

BATCH_API = "https://batch.googleapis.com/v1"
SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]


@asynccontextmanager
async def connect(
    config: BatchConfig,
    *,
    api_root: str = BATCH_API,
    token: Token | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> AsyncGenerator[CloudBatchJobs, None]:
    async with aiohttp.ClientSession() as session:
        yield CloudBatchJobs(
            session,
            token or Token(session=session, scopes=SCOPES),
            config,
            api_root=api_root,
            sleep=sleep,
        )


@asynccontextmanager
async def connect_embed(
    config: EmbedBatchConfig,
    *,
    api_root: str = BATCH_API,
    token: Token | None = None,
) -> AsyncGenerator[CloudEmbedJobs, None]:
    async with aiohttp.ClientSession() as session:
        yield CloudEmbedJobs(
            session, token or Token(session=session, scopes=SCOPES), config, api_root=api_root
        )


@asynccontextmanager
async def connect_detect(
    config: DetectBatchConfig,
    *,
    api_root: str = BATCH_API,
    token: Token | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> AsyncGenerator[CloudDetectJobs, None]:
    async with aiohttp.ClientSession() as session:
        yield CloudDetectJobs(
            session,
            token or Token(session=session, scopes=SCOPES),
            config,
            api_root=api_root,
            sleep=sleep,
        )


__all__ = [
    "BatchConfig",
    "CloudBatchJobs",
    "CloudDetectJobs",
    "CloudEmbedJobs",
    "DetectBatchConfig",
    "EmbedBatchConfig",
    "connect",
    "connect_detect",
    "connect_embed",
    "convert_spec",
    "detect_job_id",
    "detect_spec",
    "embed_spec",
    "tag_spec",
    "job_spec",
]
