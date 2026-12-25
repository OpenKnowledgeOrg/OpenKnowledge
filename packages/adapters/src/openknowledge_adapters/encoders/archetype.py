"""The fine-tuned archetype classifier of a tag run, from a bundle on disk.

The bundle (``ok-archetype-model-v1``) holds the base encoder's config and tokenizer at the
pinned revision under ``base/`` and the fine-tuned weights as one state dict: the encoder
(``enc.*``) and a linear head over its mean-pooled output (``head.*``), as the archetype
benchmark trained it. The model is built from the config, so no base weights are read.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from openknowledge_adapters.encoders.model import GpuSampler
from openknowledge_core.embedding_runs import EncoderUnavailable, GpuStats


class _Classifier(torch.nn.Module):
    def __init__(self, encoder: Any, tags: int) -> None:  # noqa: ANN401 - a transformers model
        super().__init__()
        self.enc = encoder
        self.head = torch.nn.Linear(int(encoder.config.hidden_size), tags * 3)
        self.tags = tags

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.head(pooled).view(-1, self.tags, 3)


class ArchetypeEncoder:
    def __init__(
        self,
        bundle: Path,
        *,
        max_tokens: int,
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
        try:
            meta = cast(dict[str, Any], json.loads((bundle / "meta.json").read_text()))
            weights = [bundle / name for name in meta["weights"]]
            tags = len(meta["tags"])
        except (OSError, ValueError, KeyError) as exc:
            raise EncoderUnavailable(
                f"the bundle at {bundle} has no usable meta.json: {exc}"
            ) from None
        if len(weights) != 1:
            raise EncoderUnavailable(
                f"a tag run takes one checkpoint, the bundle has {len(weights)}"
            )
        base = bundle / "base"
        self._tokenizer: Any = AutoTokenizer.from_pretrained(str(base), local_files_only=True)  # pyright: ignore[reportUnknownMemberType]
        config = cast(Any, AutoConfig.from_pretrained(str(base), local_files_only=True))  # pyright: ignore[reportUnknownMemberType]
        encoder = cast(Any, AutoModel.from_config(config, attn_implementation="sdpa"))  # pyright: ignore[reportUnknownMemberType]
        model = _Classifier(encoder, tags)
        state = torch.load(weights[0], map_location="cpu", weights_only=True)
        found = cast(Any, model.load_state_dict(state, strict=False))
        missing, unexpected = (
            cast(list[str], found.missing_keys),
            cast(list[str], found.unexpected_keys),
        )
        if missing or unexpected:
            raise EncoderUnavailable(
                f"the checkpoint does not fit the model: missing {missing[:5]}, "
                f"unexpected {unexpected[:5]}"
            )
        self._model = model.to(self._device).eval()
        # bf16 autocast on a GPU, as the classifier was trained and calibrated; float32 on the
        # CPU, which only tests use.
        self._bf16 = cuda
        self._sampler = GpuSampler(sample_seconds) if cuda else None
        logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)

    async def count_tokens(
        self, titles: Sequence[str], abstracts: Sequence[str] | None
    ) -> list[int]:
        return await asyncio.to_thread(self._count, list(titles), abstracts)

    def _count(self, titles: list[str], abstracts: Sequence[str] | None) -> list[int]:
        if not titles:
            return []
        if abstracts is None:
            encoded = self._tokenizer(titles, truncation=False)
        else:
            encoded = self._tokenizer(titles, list(abstracts), truncation=False)
        return [len(ids) for ids in encoded["input_ids"]]

    def _ids(self, titles: list[str], abstracts: Sequence[str] | None) -> list[list[int]]:
        """Token IDs as in training: the abstract truncated, or both for a title too long alone.

        The fallback to ``longest_first`` is the benchmark loader's, for the rare title that
        ``only_second`` refuses.
        """
        if abstracts is None:
            found = self._tokenizer(titles, truncation=True, max_length=self._max_tokens)
            return cast(list[list[int]], found["input_ids"])
        pairs = list(abstracts)
        try:
            found = self._tokenizer(
                titles, pairs, truncation="only_second", max_length=self._max_tokens
            )
            return cast(list[list[int]], found["input_ids"])
        except Exception:  # noqa: BLE001 - only_second refuses a title over the limit
            ids: list[list[int]] = []
            for title, abstract in zip(titles, pairs, strict=True):
                try:
                    one = self._tokenizer(
                        [title], [abstract], truncation="only_second", max_length=self._max_tokens
                    )
                except Exception:  # noqa: BLE001
                    one = self._tokenizer(
                        [title], [abstract], truncation="longest_first", max_length=self._max_tokens
                    )
                ids.append(cast(list[int], one["input_ids"][0]))
            return ids

    async def logits(
        self, titles: Sequence[str], abstracts: Sequence[str] | None
    ) -> npt.NDArray[np.float32]:
        return await asyncio.to_thread(self._logits, list(titles), abstracts)

    def _logits(
        self, titles: list[str], abstracts: Sequence[str] | None
    ) -> npt.NDArray[np.float32]:
        ids = self._ids(titles, abstracts)
        longest = max(len(row) for row in ids)
        pad = self._tokenizer.pad_token_id
        pad = 0 if pad is None else int(pad)
        inputs = torch.full((len(ids), longest), pad, dtype=torch.long)
        mask = torch.zeros((len(ids), longest), dtype=torch.long)
        for row, values in enumerate(ids):
            inputs[row, : len(values)] = torch.tensor(values)
            mask[row, : len(values)] = 1
        inputs, mask = inputs.to(self._device), mask.to(self._device)
        with (
            torch.inference_mode(),
            torch.autocast(device_type=self._device.type, dtype=torch.bfloat16, enabled=self._bf16),
        ):
            found = self._model(inputs, mask)
        values: Any = found.float().cpu().numpy()
        return np.asarray(values, dtype=np.float32)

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
