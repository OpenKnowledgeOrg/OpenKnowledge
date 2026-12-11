"""A Hugging Face encoder with CLS pooling, as sentence-transformers runs Granite R2.

Weights come from the local Hugging Face cache, which the GPU image fills at build time at the
pinned revision; their sha256 is checked before the first text.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import logging
import threading
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]
from transformers import AutoModel, AutoTokenizer

from openknowledge_adapters.encoders.config import EncoderConfig
from openknowledge_core.embedding_runs import EncoderUnavailable, GpuStats

log = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class _GpuSampler:
    """NVML readings every few seconds on a thread, so they cover the encode as it runs."""

    def __init__(self, seconds: float) -> None:
        # nvidia-ml-py has no type stubs.
        nvml: Any = importlib.import_module("pynvml")
        self._nvml = nvml
        nvml.nvmlInit()
        self._handle: Any = nvml.nvmlDeviceGetHandleByIndex(0)
        self.name = str(nvml.nvmlDeviceGetName(self._handle))
        self.driver = str(nvml.nvmlSystemGetDriverVersion())
        self._seconds = seconds
        self._samples: list[tuple[float, float, float]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._seconds):
            try:
                rates = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                memory = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            except Exception:  # noqa: BLE001 - a reading may fail; the next one counts
                continue
            # Power has its own try: a GPU without power readings still reports the rest.
            try:
                watts = float(self._nvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000
            except Exception:  # noqa: BLE001
                watts = float("nan")
            sample = (float(rates.gpu), float(memory.used) / 2**20, watts)
            with self._lock:
                self._samples.append(sample)

    def take(self) -> GpuStats:
        with self._lock:
            samples, self._samples = self._samples, []
        values = np.array(samples or [(0.0, 0.0, 0.0)], dtype=np.float64)
        power = values[:, 2][~np.isnan(values[:, 2])]
        return GpuStats(
            name=self.name,
            driver=self.driver,
            samples=len(samples),
            utilisation_mean=round(float(values[:, 0].mean()), 1),
            utilisation_p50=round(float(np.percentile(values[:, 0], 50)), 1),
            utilisation_p95=round(float(np.percentile(values[:, 0], 95)), 1),
            memory_max_mib=round(float(values[:, 1].max()), 1),
            power_mean_watts=round(float(np.nanmean(power)), 1) if power.size else 0.0,
        )

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=self._seconds * 2)
        self._nvml.nvmlShutdown()


class TransformerEncoder:
    def __init__(self, config: EncoderConfig) -> None:
        self._config = config
        cuda = torch.cuda.is_available()
        if config.require_gpu and not cuda:
            raise EncoderUnavailable(
                "no CUDA device: check the job's GPU driver install and container GPU access"
            )
        self._device = torch.device("cuda" if cuda else "cpu")
        try:
            weights = Path(
                str(
                    hf_hub_download(
                        config.model_id,
                        config.weights_file,
                        revision=config.revision,
                        local_files_only=True,
                    )
                )
            )
        except Exception as exc:  # noqa: BLE001 - any cache miss means the image lacks the model
            raise EncoderUnavailable(f"no cached weights of {config.model_id}: {exc}") from None
        if _sha256(weights) != config.weights_sha256:
            raise EncoderUnavailable(f"{weights.name} does not match the run's sha256")
        # Half precision on a GPU as the laptop benchmark ran it; the CPU path is for tests.
        dtype = torch.float16 if cuda else torch.float32
        self._tokenizer: Any = AutoTokenizer.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
            config.model_id, revision=config.revision, local_files_only=True
        )
        model = cast(
            Any,
            AutoModel.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
                config.model_id,
                revision=config.revision,
                local_files_only=True,
                dtype=dtype,
                attn_implementation="sdpa",
            ),
        )
        self._model: Any = model.to(self._device).eval()
        self._sampler = _GpuSampler(config.sample_seconds) if cuda else None
        logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)

    async def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return await asyncio.to_thread(self._count, list(texts))

    def _count(self, texts: list[str]) -> list[int]:
        if not texts:
            return []
        encoded = self._tokenizer(texts, add_special_tokens=True, truncation=False)
        return [len(ids) for ids in encoded["input_ids"]]

    async def encode(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        return await asyncio.to_thread(self._encode, list(texts))

    def _encode(self, texts: list[str]) -> npt.NDArray[np.float32]:
        batch = self._tokenizer(
            texts,
            padding=True,
            truncation="longest_first",
            max_length=self._config.max_tokens,
            return_tensors="pt",
        ).to(self._device)
        with torch.inference_mode():
            hidden = self._model(**batch).last_hidden_state
        vectors: Any = hidden[:, 0].float().cpu().numpy()
        return np.asarray(vectors, dtype=np.float32)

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
