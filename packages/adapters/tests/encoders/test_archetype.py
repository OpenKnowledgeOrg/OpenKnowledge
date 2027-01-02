"""The archetype classifier on a tiny bundle made here, and one shard tagged end to end.

The bundle has the production layout (meta.json, one state dict, base/ config and tokenizer)
but a two-layer ModernBERT with random weights and a word-level tokenizer, so nothing is
downloaded and it runs on the CPU in seconds.
"""

import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import AutoModel, ModernBertConfig, PreTrainedTokenizerFast

from openknowledge_adapters.encoders import ArchetypeEncoder, connect_archetype
from openknowledge_adapters.encoders.archetype import _Classifier  # pyright: ignore[reportPrivateUsage]
from openknowledge_core.embedding_runs import (
    ARCHETYPE_V05_R1,
    TAG_RUNS,
    EncoderUnavailable,
    JobLimits,
    JobSummary,
    ShardTagging,
    TagJob,
    TagShard,
    TagShards,
    TagSubmission,
    TagValidation,
    ValidateTags,
)
from openknowledge_core.embedding_runs.models import RunPaths, TagReceipt
from tests.fakes.ports import PRODUCER, clock
from tests.fakes.tag_runs import (
    BUCKET,
    IMAGE,
    TA_ID,
    TAG_RUN,
    TITLE_ID,
    RunStore,
    bundle_config,
    calibration_meta,
    upload_bundles,
    write_input_run,
)

TAGS = ARCHETYPE_V05_R1.tags
WORDS = "s2 paper an abstract oa from a work title only blank".split()
MAX_TOKENS = 64


def tiny_bundle(root: Path, weights: str = "seed1.pt", seed: int = 0) -> dict[str, bytes]:
    """Write the bundle under ``root`` and return its files by name."""
    base = root / "base"
    base.mkdir(parents=True)
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocab = {token: index for index, token in enumerate(special + WORDS)}
    core = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()  # pyright: ignore[reportAttributeAccessIssue]
    core.post_processor = processors.TemplateProcessing(  # pyright: ignore[reportAttributeAccessIssue]
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=core,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    tokenizer.save_pretrained(str(base))  # pyright: ignore[reportUnknownMemberType]
    config = ModernBertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=MAX_TOKENS * 2,
        local_attention=16,
        pad_token_id=0,
        cls_token_id=2,
        sep_token_id=3,
        bos_token_id=2,
        eos_token_id=3,
    )
    config.save_pretrained(str(base))  # pyright: ignore[reportUnknownMemberType]
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]
    model = _Classifier(AutoModel.from_config(config), len(TAGS))  # pyright: ignore[reportUnknownMemberType]
    torch.save(model.state_dict(), root / weights)
    (root / "meta.json").write_text(json.dumps(calibration_meta(TAGS, weights)))
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_the_classifier_loads_a_bundle_and_truncates_as_trained(tmp_path: Path) -> None:
    tiny_bundle(tmp_path)
    encoder = ArchetypeEncoder(tmp_path, max_tokens=MAX_TOKENS, require_gpu=False)
    titles, abstracts = ["s2 paper", "title " * 100], ["an abstract " * 100, "a work"]
    lengths = encoder._count(titles, abstracts)  # pyright: ignore[reportPrivateUsage]
    assert lengths[0] == 2 + 3 + 200 and lengths[1] > MAX_TOKENS
    ids = encoder._ids(titles, abstracts)  # pyright: ignore[reportPrivateUsage]
    # The abstract is cut first; a title too long alone falls back to cutting both.
    assert [len(row) for row in ids] == [MAX_TOKENS, MAX_TOKENS]
    assert ids[0][:4] == [2, 5, 6, 3]
    logits = encoder._logits(titles, abstracts)  # pyright: ignore[reportPrivateUsage]
    assert logits.shape == (2, len(TAGS), 3) and np.isfinite(logits).all()
    alone = encoder._logits(["s2 paper"], ["an abstract " * 100])  # pyright: ignore[reportPrivateUsage]
    assert np.allclose(alone[0], logits[0], atol=1e-5)
    encoder.close()


def test_a_checkpoint_that_does_not_fit_is_refused(tmp_path: Path) -> None:
    tiny_bundle(tmp_path)
    state = torch.load(tmp_path / "seed1.pt", weights_only=True)
    del state["head.bias"]
    torch.save(state, tmp_path / "seed1.pt")
    with pytest.raises(EncoderUnavailable, match="does not fit"):
        ArchetypeEncoder(tmp_path, max_tokens=MAX_TOKENS, require_gpu=False)


def test_a_task_without_a_gpu_fails_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(EncoderUnavailable, match="no CUDA device"):
        ArchetypeEncoder(tmp_path, max_tokens=MAX_TOKENS)


class Jobs:
    def __init__(self) -> None:
        self.submitted: list[TagJob] = []

    async def submit_tag(self, job: TagJob) -> str:
        self.submitted.append(job)
        return "jobs/tag-1"

    async def active_tag_jobs(self, run: str) -> list[str]:
        return []

    async def describe(self, name: str) -> JobSummary:
        return JobSummary(name=name, state="SUCCEEDED", tasks={}, run_seconds=None, labels={})


async def test_one_shard_dry_run_on_the_tiny_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """submit → lock → download and check the bundle → tag on the CPU → check → receipt."""
    ta = tiny_bundle(tmp_path / TA_ID)
    title = tiny_bundle(tmp_path / TITLE_ID, "seed2.pt", seed=1)
    monkeypatch.setitem(TAG_RUNS, TAG_RUN, bundle_config(ta, title))
    store = RunStore()
    await write_input_run(store, 20, (15,))
    upload_bundles(store, TAG_RUN, {TA_ID: ta, TITLE_ID: title})
    jobs = Jobs()
    submission = TagSubmission(store, jobs, JobLimits(max_run_seconds=1200, attempts=3), clock)
    result = await submission.tag(
        TagShards(
            bucket=BUCKET,
            run=TAG_RUN,
            shards="pilot",
            image_digest=IMAGE,
            max_tasks=1,
            max_vm_hours=1.3,
        )
    )
    assert result.submitted == (15,) and jobs.submitted[0].phase == "pilot"

    @asynccontextmanager
    async def cpu(bundle: Path, max_tokens: int) -> AsyncGenerator[ArchetypeEncoder, None]:
        limit = min(max_tokens, MAX_TOKENS)
        async with connect_archetype(bundle, max_tokens=limit, require_gpu=False) as found:
            yield found

    worker = ShardTagging(
        store=store,
        classifier=cpu,
        producer=PRODUCER.model_copy(update={"image_digest": IMAGE}),
        clock=clock,
        retry_delays=(),
    )
    done = await worker.tag_shard(TagShard(bucket=BUCKET, run=TAG_RUN, shard=15))
    assert (done.rows, done.skipped) == (4, False)
    paths = RunPaths(bucket=BUCKET, run=TAG_RUN)
    table = pq.read_table(pa.BufferReader(store.data(paths.tags(15))))  # pyright: ignore[reportUnknownMemberType]
    probs = np.asarray(table.column("probs").to_pylist(), dtype=np.float32).reshape(-1, 9, 3)
    assert np.allclose(probs.sum(-1), 1, atol=1e-5)
    tags = np.asarray(table.column("tags_argmax").to_pylist())
    assert ((tags == 2).sum(1) >= 1).all()
    rows = table.select(["input_kind", "classifier_id", "unsure", "confidence"]).to_pylist()
    assert [row["classifier_id"] for row in rows] == [TA_ID, TA_ID, TITLE_ID, TITLE_ID]
    assert not any(row["unsure"] for row in rows if row["input_kind"] == "title_abstract")
    receipt = TagReceipt.model_validate_json(store.data(paths.tag_receipt(15)))
    assert receipt.metrics.device == "cpu" and receipt.metrics.batches >= 3
    assert receipt.rows_by_text_source == {
        "s2_abstract": 1,
        "openalex_abstract": 1,
        "title_only": 2,
    }
    check = await TagValidation(store, clock).validate(
        ValidateTags(bucket=BUCKET, run=TAG_RUN, shards="15", name="dry-run")
    )
    assert check.passed
