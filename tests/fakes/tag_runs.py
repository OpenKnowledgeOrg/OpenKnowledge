"""An embedding run's plan and text in a fake bucket, and classifier bundles, for tag runs."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.embedding_runs import ARCHETYPE_V05_R1, GRANITE_R2_V1, TagRunConfig
from openknowledge_core.embedding_runs.models import (
    ClassifierSpec,
    InputReceipt,
    ModelFile,
    ObjectBinding,
    RunPaths,
    ShardPlan,
    pilot_shards,
)
from openknowledge_core.embedding_runs.shards import count_text
from openknowledge_core.embedding_runs.tags import calibration_sha256
from tests.fakes.ports import PRODUCER, FakeStore, clock

BUCKET = "curated"
IMAGE = "sha256:" + "a" * 64
WIDTH = GRANITE_R2_V1.shard_width
TAG_RUN = "archetype-test"
INPUT_SCHEMA = pa.schema(
    [
        ("corpusid", pa.uint64()),
        ("title", pa.string()),
        ("abstract", pa.string()),
        ("abstract_source", pa.string()),
    ]
)


class RunStore(FakeStore):
    async def replace(self, path: ObjectPath, data: bytes, *, content_type: str) -> None:
        self.put(path, data)
        self.content_types[str(path)] = content_type


def papers_of(shard: int) -> list[dict[str, object]]:
    """An S2 abstract, an OpenAlex one, a title alone, a blank title, a whitespace abstract."""
    base = shard * WIDTH
    return [
        {
            "corpusid": base + 1,
            "title": "S2  paper.",
            "abstract": "An s2 abstract.",
            "abstract_source": "s2",
        },
        {
            "corpusid": base + 2,
            "title": "OA paper",
            "abstract": "From a work.",
            "abstract_source": "openalex",
        },
        {"corpusid": base + 3, "title": "Title only.", "abstract": None, "abstract_source": None},
        {"corpusid": base + 4, "title": "  ", "abstract": None, "abstract_source": None},
        {"corpusid": base + 5, "title": "Blank abstract", "abstract": " ", "abstract_source": "s2"},
    ]


def input_paths() -> RunPaths:
    return RunPaths(bucket=BUCKET, run=GRANITE_R2_V1.run)


FROZEN = {"papers": "2026-12-08", "paper_abstract_best@openalex_works": "2026-10-14"}


async def write_input_run(
    store: FakeStore,
    shards: int,
    exported: tuple[int, ...],
    *,
    empty: tuple[int, ...] = (),
    releases: dict[str, str] | None = None,
) -> None:
    """The embedding run's plan, and for each exported shard its text and input receipt."""
    config, paths = GRANITE_R2_V1, input_paths()
    plan = ShardPlan(
        run=config.run,
        config_sha256=config.sha256,
        config=config,
        max_corpusid=shards * WIDTH - 1,
        shards=shards,
        papers={shard: 5 for shard in range(shards)},
        pilot=pilot_shards(config, shards),
        planned_at=clock(),
        producer=PRODUCER,
    )
    store.put(paths.plan, plan.model_dump_json().encode())
    for shard in exported:
        rows = [] if shard in empty else papers_of(shard)
        sink = io.BytesIO()
        pq.write_table(pa.Table.from_pylist(rows, schema=INPUT_SCHEMA), sink)  # pyright: ignore[reportUnknownMemberType]
        data = sink.getvalue()
        store.put(paths.input(shard), data)
        stored = await store.stat(paths.input(shard))
        assert stored is not None
        with TemporaryDirectory() as scratch:
            file = Path(scratch) / "input.parquet"
            file.write_bytes(data)
            counts = count_text(file, config, shard * WIDTH, (shard + 1) * WIDTH)
        receipt = InputReceipt(
            run=config.run,
            config_sha256=config.sha256,
            shard=shard,
            id_start=shard * WIDTH,
            id_stop=(shard + 1) * WIDTH,
            input=ObjectBinding(
                generation=stored.ref.generation, size=stored.size, crc32c=stored.crc32c
            ),
            rows=len(rows),
            rows_by_text_source=counts.counts(),
            empty_titles=counts.empty_titles,
            releases=FROZEN if releases is None else releases,
            query_sha256="0" * 64,
            producer=PRODUCER,
            completed_at=clock(),
        )
        store.put(paths.input_receipt(shard), receipt.model_dump_json().encode())


def calibration_meta(
    tags: tuple[str, ...], weights: str = "seed1.pt", title_temperature: float = 1.5
) -> dict[str, object]:
    """A meta.json with neutral calibration: temperature 1, thresholds 0.5."""
    half = [0.5] * len(tags)
    return {
        "model_id": ARCHETYPE_V05_R1.model_id,
        "weights": [weights],
        "tags": list(tags),
        "temperature": 1.0,
        "thr_main": half,
        "thr_any": half,
        "temperature_title": title_temperature,
        "thr_main_title": half,
        "thr_any_title": half,
    }


TA_ID, TITLE_ID = "ta_test_seed1", "title_test_seed2"


def spec_of(base: ClassifierSpec, classifier_id: str, files: dict[str, bytes]) -> ClassifierSpec:
    """``base`` with this bundle pinned instead."""
    meta = json.loads(files["meta.json"])
    return base.model_copy(
        update={
            "classifier_id": classifier_id,
            "weights_file": meta["weights"][0],
            "files": tuple(
                ModelFile(name=name, sha256=hashlib.sha256(data).hexdigest(), size=len(data))
                for name, data in sorted(files.items())
            ),
            "calibration_sha256": calibration_sha256(meta),
        }
    )


def bundle_config(
    ta: dict[str, bytes], title: dict[str, bytes], run: str = TAG_RUN
) -> TagRunConfig:
    """The production tag run's config with these two bundles pinned, under another run id."""
    return ARCHETYPE_V05_R1.model_copy(
        update={
            "run": run,
            "classifiers": (
                spec_of(ARCHETYPE_V05_R1.classifier_for("title_abstract"), TA_ID, ta),
                spec_of(ARCHETYPE_V05_R1.classifier_for("title_only"), TITLE_ID, title),
            ),
        }
    )


def upload_bundles(store: FakeStore, run: str, bundles: dict[str, dict[str, bytes]]) -> None:
    paths = RunPaths(bucket=BUCKET, run=run)
    for classifier, files in bundles.items():
        for name, data in files.items():
            store.put(paths.model(classifier, name), data)
