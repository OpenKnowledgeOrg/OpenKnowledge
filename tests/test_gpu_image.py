"""The GPU image bakes in the weights the run config pins."""

import re
from pathlib import Path

from openknowledge_core.embedding_runs import GRANITE_R2_V1

DOCKERFILE = Path(__file__).resolve().parents[1] / "pipelines" / "gpu.Dockerfile"


def test_the_image_pins_the_run_config_weights() -> None:
    text = DOCKERFILE.read_text()
    args = dict(re.findall(r"^ARG (MODEL_ID|MODEL_REVISION|WEIGHTS_SHA256)=(\S+)$", text, re.M))
    assert args == {
        "MODEL_ID": GRANITE_R2_V1.model_id,
        "MODEL_REVISION": GRANITE_R2_V1.model_revision,
        "WEIGHTS_SHA256": GRANITE_R2_V1.weights_sha256,
    }


def test_the_image_uses_the_same_base_and_uv_as_the_pipelines_image() -> None:
    gpu = DOCKERFILE.read_text()
    base = (DOCKERFILE.parent / "Dockerfile").read_text()
    for pattern in (
        r"^ARG PYTHON_IMAGE=python-base$",
        r"^FROM python:\S+ AS python-base$",
        r"^FROM ghcr.io/astral-sh/uv\S+ AS uv$",
    ):
        pin = re.search(pattern, base, re.M)
        assert pin and re.findall(pattern, gpu, re.M) == [pin[0]]
