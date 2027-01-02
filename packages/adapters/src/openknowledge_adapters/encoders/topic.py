"""OpenAlex's topic classifier v2, from its release folder on disk.

The folder holds a Qwen3 encoder (config, tokenizer and weights in shards with their index) and
``head.safetensors``, a linear head over the hidden state of each text's last token. Padding,
truncation, pooling and the softmax are those of the release's own ``student/model.py``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
from safetensors.torch import load_file  # pyright: ignore[reportUnknownVariableType]
from transformers import AutoModel, AutoTokenizer

from openknowledge_adapters.encoders.model import GpuSampler
from openknowledge_core.embedding_runs import EncoderUnavailable, GpuStats

HEAD_FILE = "head.safetensors"


def _head(file: Path, classes: int, width: int) -> torch.nn.Linear:
    try:
        state: dict[str, torch.Tensor] = load_file(str(file))
    except Exception as exc:  # noqa: BLE001 - missing, or not a safetensors file
        raise EncoderUnavailable(f"could not read {file.name}: {exc}") from None
    shapes = {name: tuple(tensor.shape) for name, tensor in state.items()}
    if shapes != {"weight": (classes, width), "bias": (classes,)}:
        raise EncoderUnavailable(
            f"{file.name} holds {shapes}, not a head of {classes} classes over {width} numbers"
        )
    head = torch.nn.Linear(width, classes)
    head.load_state_dict(state)
    return head


class TopicEncoder:
    def __init__(
        self,
        folder: Path,
        *,
        max_tokens: int,
        classes: int,
        require_gpu: bool = True,
        sample_seconds: float = 5.0,
    ) -> None:
        cuda = torch.cuda.is_available()
        if require_gpu and not cuda:
            raise EncoderUnavailable(
                "no CUDA device: check the job's GPU driver install and container GPU access"
            )
        self._device = torch.device("cuda" if cuda else "cpu")
        self._max_tokens = max_tokens
        # With none, transformers 5 builds an empty Qwen tokenizer by itself: nothing else fails.
        if not (folder / "tokenizer.json").is_file():
            raise EncoderUnavailable(f"no tokenizer.json in {folder}")
        tokenizer = cast(Any, AutoTokenizer.from_pretrained(str(folder), local_files_only=True))  # pyright: ignore[reportUnknownMemberType]
        tokenizer.padding_side = "right"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self._tokenizer: Any = tokenizer
        # bfloat16 on a GPU, as the release loads it; float32 on the CPU, which only tests use.
        dtype = torch.bfloat16 if cuda else torch.float32
        try:
            model, report = cast(
                tuple[Any, dict[str, Any]],
                AutoModel.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
                    str(folder),
                    local_files_only=True,
                    use_safetensors=True,
                    dtype=dtype,
                    attn_implementation="sdpa",
                    output_loading_info=True,
                ),
            )
        except Exception as exc:  # noqa: BLE001 - whatever it is, the folder holds no usable encoder
            raise EncoderUnavailable(f"no usable encoder in {folder}: {exc}") from None
        # transformers only warns about a missing tensor and fills it with random numbers.
        missing = sorted(cast(set[str], report["missing_keys"]))
        if missing:
            raise EncoderUnavailable(
                f"the encoder weights in {folder} lack {len(missing)} tensors: {missing[:5]}"
            )
        self._model: Any = model.to(self._device).eval()
        # The head stays float32 on either device, as the release runs it.
        width = int(model.config.hidden_size)
        self._head = _head(folder / HEAD_FILE, classes, width).to(self._device).eval()
        self._sampler = GpuSampler(sample_seconds) if cuda else None
        logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)

    async def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return await asyncio.to_thread(self._count, list(texts))

    def _count(self, texts: list[str]) -> list[int]:
        if not texts:
            return []
        encoded = self._tokenizer(texts, add_special_tokens=True, truncation=False)
        return [len(ids) for ids in encoded["input_ids"]]

    async def probabilities(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        return await asyncio.to_thread(self._probabilities, list(texts))

    def _probabilities(self, texts: list[str]) -> npt.NDArray[np.float32]:
        batch = self._tokenizer(
            texts,
            truncation=True,
            max_length=self._max_tokens,
            padding="longest",
            return_tensors="pt",
        )
        ids = batch["input_ids"].to(self._device)
        mask = batch["attention_mask"].to(self._device)
        with torch.inference_mode():
            # No key-value cache: nothing is generated, and it would cost memory per batch.
            hidden = self._model(input_ids=ids, attention_mask=mask, use_cache=False)
            states = hidden.last_hidden_state
            # Padding is on the right, so the last real token sits at the count of real ones.
            rows = torch.arange(states.shape[0], device=states.device)
            last = states[rows, mask.sum(1) - 1].float()
            found: Any = torch.softmax(self._head(last), 1).cpu().numpy()
        return np.asarray(found, dtype=np.float32)

    async def device(self) -> tuple[str, dict[str, str]]:
        versions = {
            "torch": str(torch.__version__),
            "transformers": version("transformers"),
            "cuda": str(torch.version.cuda),  # pyright: ignore[reportAttributeAccessIssue, reportUnknownArgumentType, reportUnknownMemberType]
        }
        if self._sampler is not None:
            versions["driver"] = self._sampler.driver
            return f"cuda:{self._sampler.name}", versions
        return "cpu", versions

    async def gpu_stats(self) -> GpuStats | None:
        return None if self._sampler is None else self._sampler.take()

    def close(self) -> None:
        if self._sampler is not None:
            self._sampler.close()
