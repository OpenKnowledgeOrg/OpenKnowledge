"""OpenAlex's topic classifier on a tiny release folder made here.

The folder has the release layout (config, tokenizer, weights in shards with their index and
head.safetensors) but a two-layer Qwen3 with random weights and a word-level tokenizer, so
nothing is downloaded and it runs on the CPU in seconds.
"""

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from safetensors.torch import (
    load_file,  # pyright: ignore[reportUnknownVariableType]
    save_file,  # pyright: ignore[reportUnknownVariableType]
)
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

from openknowledge_adapters.encoders import TopicEncoder, connect_topic
from openknowledge_core.embedding_runs import EncoderUnavailable, TopicClassifier

WORDS = [f"w{number}" for number in range(40)]
MAX_TOKENS = 16
CLASSES = 7
WIDTH = 32
HEAD = "head.safetensors"
INDEX = "model.safetensors.index.json"


def release_folder(root: Path) -> Path:
    vocab = {token: number for number, token in enumerate(["<eos>", "<unk>", *WORDS])}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()  # pyright: ignore[reportAttributeAccessIssue]
    # Saved against the loader: left padding and no pad token, so it has to set both itself.
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=core, eos_token="<eos>", unk_token="<unk>", padding_side="left"
    )
    tokenizer.save_pretrained(str(root))  # pyright: ignore[reportUnknownMemberType]
    config = Qwen3Config(
        vocab_size=len(vocab),
        hidden_size=WIDTH,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=128,
        eos_token_id=0,
    )
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]
    Qwen3Model(config).save_pretrained(str(root), max_shard_size="20KB")  # pyright: ignore[reportUnknownMemberType]
    save_file({"weight": torch.randn(CLASSES, WIDTH), "bias": torch.randn(CLASSES)}, root / HEAD)
    # What the tests lean on: the tokenizer as saved, and weights in more than one shard.
    saved = cast(Any, AutoTokenizer.from_pretrained(str(root), local_files_only=True))  # pyright: ignore[reportUnknownMemberType]
    assert saved.padding_side == "left" and saved.pad_token is None
    assert len(set(json.loads((root / INDEX).read_text())["weight_map"].values())) > 1
    return root


async def test_the_classifier_loads_a_release_folder_and_truncates_as_trained(
    tmp_path: Path,
) -> None:
    folder = release_folder(tmp_path)
    long, cut, shorter = (" ".join(WORDS[:count]) for count in (40, MAX_TOKENS, MAX_TOKENS - 1))
    async with connect_topic(
        folder, max_tokens=MAX_TOKENS, classes=CLASSES, require_gpu=False
    ) as found:
        classifier: TopicClassifier = found
        assert await classifier.count_tokens([long, cut]) == [40, MAX_TOKENS]
        rows = await classifier.probabilities([long, cut])
        other = await classifier.probabilities([shorter])
    assert rows.shape == (2, CLASSES) and rows.dtype == np.float32
    assert np.allclose(rows.sum(1), 1, atol=1e-5)
    # Cut on the right at the limit: the long text scores as its first MAX_TOKENS words do.
    assert np.allclose(rows[0], rows[1], atol=1e-5)
    assert not np.allclose(rows[0], other[0], atol=1e-5)


async def test_a_short_text_in_a_batch_scores_as_it_does_alone(tmp_path: Path) -> None:
    folder = release_folder(tmp_path)
    short, long = " ".join(WORDS[:3]), " ".join(WORDS[5:17])
    async with connect_topic(
        folder, max_tokens=MAX_TOKENS, classes=CLASSES, require_gpu=False
    ) as classifier:
        together = await classifier.probabilities([short, long])
        alone = [await classifier.probabilities([text]) for text in (short, long)]
    assert np.allclose(together[0], alone[0][0], atol=1e-5)
    assert np.allclose(together[1], alone[1][0], atol=1e-5)
    # The short row again by hand, from its unpadded ids: the head over the last token's state.
    tokenizer = cast(Any, AutoTokenizer.from_pretrained(str(folder)))  # pyright: ignore[reportUnknownMemberType]
    encoder = cast(Any, AutoModel.from_pretrained(str(folder), dtype=torch.float32))  # pyright: ignore[reportUnknownMemberType]
    head = load_file(folder / HEAD)
    with torch.inference_mode():
        ids = tokenizer(short, return_tensors="pt")["input_ids"]
        state = encoder.eval()(input_ids=ids).last_hidden_state[0, -1]
        expected = torch.softmax(head["weight"] @ state + head["bias"], 0)
    assert np.allclose(together[0], expected.numpy(), atol=1e-5)


def test_a_release_folder_that_does_not_fit_is_refused(tmp_path: Path) -> None:
    folder = release_folder(tmp_path)
    head = load_file(folder / HEAD)

    def refused(match: str) -> None:
        with pytest.raises(EncoderUnavailable, match=match):
            TopicEncoder(folder, max_tokens=MAX_TOKENS, classes=CLASSES, require_gpu=False)

    save_file({"weight": head["weight"][:-1], "bias": head["bias"][:-1]}, folder / HEAD)
    refused(HEAD)
    save_file({"weight": head["weight"]}, folder / HEAD)
    refused(HEAD)
    (folder / HEAD).unlink()
    refused(HEAD)
    save_file(head, folder / HEAD)
    # One encoder tensor out of its shard and out of the index, which transformers only warns of.
    name = "layers.1.mlp.up_proj.weight"
    index = json.loads((folder / INDEX).read_text())
    shard = folder / index["weight_map"].pop(name)
    kept = {key: tensor for key, tensor in load_file(shard).items() if key != name}
    save_file(kept, shard, metadata={"format": "pt"})
    (folder / INDEX).write_text(json.dumps(index))
    refused(name)
    # A shard gone fails the load, and a folder without tokenizer.json is refused before any load.
    shard.unlink()
    refused("no usable encoder")
    (folder / "tokenizer.json").unlink()
    refused("tokenizer.json")


def test_a_task_without_a_gpu_fails_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(EncoderUnavailable, match="no CUDA device"):
        TopicEncoder(tmp_path, max_tokens=MAX_TOKENS, classes=CLASSES)
