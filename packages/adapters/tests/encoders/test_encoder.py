from pathlib import Path

import pytest

from openknowledge_adapters.encoders import EncoderConfig, TransformerEncoder
from openknowledge_core.embedding_runs import GRANITE_R2_V1, EncoderUnavailable


def config(**changes: object) -> EncoderConfig:
    base = EncoderConfig(
        model_id=GRANITE_R2_V1.model_id,
        revision=GRANITE_R2_V1.model_revision,
        weights_file=GRANITE_R2_V1.weights_file,
        weights_sha256=GRANITE_R2_V1.weights_sha256,
        max_tokens=GRANITE_R2_V1.max_tokens,
    )
    return base.model_copy(update=changes)


def test_a_task_without_a_gpu_fails_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(EncoderUnavailable, match="no CUDA device"):
        TransformerEncoder(config())


def test_missing_weights_are_refused_without_a_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    with pytest.raises(EncoderUnavailable, match="no cached weights"):
        TransformerEncoder(config(require_gpu=False, model_id="ibm-granite/not-cached-model"))
