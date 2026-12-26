from pathlib import Path

import pytest

from openknowledge_adapters.gcs import GcsConfig, GCSShardByteSource, connect
from openknowledge_contracts.manifests import ObjectPath, ObjectRef
from openknowledge_core.embedding_runs import ShardByteSource
from openknowledge_core.embedding_runs.models import ObjectBinding
from openknowledge_core.embedding_runs.service import download
from openknowledge_core.ingestion.errors import IncompleteTransfer, ObjectChanged, StoreUnavailable
from openknowledge_core.ingestion.models import ByteStream
from tests.fakes.gcs_json_api import FakeGcs, running
from tests.fakes.ports import FakeStore, body_of

PATH = ObjectPath(bucket="curated", name="embeddings/granite-r2-v1/vectors/shard-000015.parquet")
DATA = bytes(range(256)) * 20


async def read(source: ShardByteSource) -> bytes:
    generation = await source.generation(PATH)
    assert generation is not None
    return await source.read_shard(PATH, generation)


async def test_a_shard_is_read_whole() -> None:
    store = FakeStore()
    store.put(PATH, DATA)
    source: ShardByteSource = GCSShardByteSource(store)
    assert await read(source) == DATA


async def test_an_absent_shard_is_none() -> None:
    assert await GCSShardByteSource(FakeStore()).generation(PATH) is None


async def test_a_short_read_is_an_error() -> None:
    class Short(FakeStore):
        async def open_read(self, ref: ObjectRef) -> ByteStream:
            return ByteStream(expected_size=len(DATA), chunks=body_of(DATA[:-1]).chunks)

    store = Short()
    store.put(PATH, DATA)
    with pytest.raises(IncompleteTransfer, match="gave 5119 of 5120 bytes"):
        await read(GCSShardByteSource(store))


async def test_a_shard_replaced_before_the_read_is_an_error() -> None:
    class Replaced(FakeStore):
        async def open_read(self, ref: ObjectRef) -> ByteStream:
            self.put(ref.path, b"newer")
            return await super().open_read(ref)

    store = Replaced()
    store.put(PATH, DATA)
    with pytest.raises(ObjectChanged):
        await read(GCSShardByteSource(store))


async def test_it_reads_through_the_real_client() -> None:
    async with running(FakeGcs()) as gcs:
        gcs.put_object(PATH.bucket, PATH.name, DATA)
        config = GcsConfig(
            request_timeout_seconds=30, min_transfer_rate=1024**2, api_root=gcs.base_url
        )
        async with connect(config) as store:
            source = GCSShardByteSource(store)
            assert await read(source) == DATA
            assert await source.generation(ObjectPath(bucket=PATH.bucket, name="absent")) is None
            gcs.damage_media = True
            with pytest.raises(StoreUnavailable, match="arrived damaged"):
                await read(source)


async def test_a_shard_download_with_damaged_bytes_is_refused(tmp_path: Path) -> None:
    async with running(FakeGcs()) as gcs:
        gcs.put_object(PATH.bucket, PATH.name, DATA)
        config = GcsConfig(
            request_timeout_seconds=30, min_transfer_rate=1024**2, api_root=gcs.base_url
        )
        async with connect(config) as store:
            stored = await store.stat(PATH)
            assert stored is not None
            binding = ObjectBinding(
                generation=stored.ref.generation, size=stored.size, crc32c=stored.crc32c
            )
            await download(store, PATH, binding, tmp_path / "shard")
            assert (tmp_path / "shard").read_bytes() == DATA
            gcs.damage_media = True
            with pytest.raises(StoreUnavailable, match="arrived damaged"):
                await download(store, PATH, binding, tmp_path / "shard")
