"""Verified packaged citation intent model loader and scorer."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
from pydantic import ValidationError
from safetensors import SafetensorError
from safetensors.torch import load_file  # pyright: ignore[reportUnknownVariableType]
from transformers import AutoConfig, AutoModel, AutoTokenizer

from openknowledge_adapters.citation_intent.arch import (
    CitationEncoder,
    MarkerTruncatedError,
    TokenizedItem,
    build_architecture,
    build_items,
    predict_logits,
)
from openknowledge_adapters.citation_intent.config import CitationIntentAdapterConfig, DeviceChoice
from openknowledge_core.citation_intent import (
    WEIGHTS_FILE,
    PackageInvalid,
    PackageManifest,
    ScorerUnavailable,
    SentenceTargets,
    VerifiedPackage,
    verify_calibrator_dict,
)

REQUIRED_PACKAGE_FILES: tuple[str, ...] = (
    "backbone_config.json",
    "calibrator.json",
    WEIGHTS_FILE,
    "tokenizer.json",
    "tokenizer_config.json",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_device(choice: DeviceChoice, *, require_gpu: bool) -> torch.device:
    cuda = torch.cuda.is_available()
    mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if require_gpu and choice in ("cpu", "mps"):
        raise ScorerUnavailable(f"require_gpu=True conflicts with device={choice!r}")
    if require_gpu and not cuda:
        raise ScorerUnavailable(
            "no CUDA device: check the GPU driver install and container GPU access"
        )
    if choice == "auto":
        if cuda:
            return torch.device("cuda")
        if mps:
            return torch.device("mps")
        return torch.device("cpu")
    if choice == "cuda":
        if not cuda:
            raise ScorerUnavailable("CUDA device requested but not available")
        return torch.device("cuda")
    if choice == "mps":
        if not mps:
            raise ScorerUnavailable("MPS device requested but not available")
        return torch.device("mps")
    return torch.device("cpu")


def _verify_checksums(package_dir: Path, manifest: PackageManifest) -> set[Path]:
    """Check every listed file and return their resolved paths."""
    root = package_dir.resolve()
    paths: set[Path] = set()
    for rel_path, expected_sha in manifest.files.items():
        candidate = (package_dir / rel_path).resolve()
        if not candidate.is_relative_to(root):
            raise PackageInvalid(f"manifest.json file path escapes package dir: {rel_path!r}")
        if not candidate.is_file():
            raise PackageInvalid(f"missing package file {rel_path!r} in {package_dir}")
        if _sha256_file(candidate) != expected_sha:
            raise PackageInvalid(f"{rel_path} does not match its checksum in manifest.json")
        paths.add(candidate)
    return paths


def _load_and_verify_package(package_dir: Path, *, allow_unapproved: bool) -> VerifiedPackage:
    manifest_path = package_dir / "manifest.json"
    if not manifest_path.is_file():
        raise PackageInvalid(f"missing manifest.json in {package_dir}")
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = PackageManifest.model_validate(json.loads(manifest_bytes))
    except (json.JSONDecodeError, UnicodeDecodeError, ValidationError) as exc:
        raise PackageInvalid(f"invalid manifest.json in {package_dir}: {exc}") from None

    for req in REQUIRED_PACKAGE_FILES:
        if req not in manifest.files:
            raise PackageInvalid(f"manifest.json in {package_dir} omits required file {req!r}")

    root = package_dir.resolve()
    expected_paths = _verify_checksums(package_dir, manifest) | {manifest_path.resolve()}

    # Reject any unmanifested file in the package directory (e.g. stray added_tokens.json).
    extra_files = sorted(
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file()
        and p.resolve() not in expected_paths
        and not (p.parent.name == "__pycache__" and p.suffix == ".pyc")
    )
    if extra_files:
        raise PackageInvalid(
            f"unlisted file(s) in package dir {package_dir}: {', '.join(extra_files)}"
        )

    try:
        cal_raw = json.loads((package_dir / "calibrator.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PackageInvalid(f"invalid calibrator.json in {package_dir}: {exc}") from None
    if not isinstance(cal_raw, dict):
        raise PackageInvalid("calibrator.json must be a JSON object")
    try:
        calibrator = verify_calibrator_dict(cast(dict[str, Any], cal_raw))
    except ValidationError as exc:
        raise PackageInvalid(f"invalid calibrator.json in {package_dir}: {exc}") from None
    if calibrator.sha256 != manifest.calibrator.sha256:
        raise PackageInvalid("calibrator.json sha256 disagrees with manifest.json")
    if calibrator.labels != manifest.roles:
        raise PackageInvalid("calibrator.json labels disagree with manifest.json roles")
    package = VerifiedPackage(
        manifest=manifest,
        calibrator=calibrator,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
    )
    if not (package.approved or allow_unapproved):
        raise PackageInvalid(
            f"{package_dir} is not the approved {manifest.model_version!r} package "
            f"(manifest.json sha256 {package.manifest_sha256})"
        )
    return package


class PackagedCitationIntentScorer:
    """Deterministic float32 scorer backed by a verified ``citation-intent-package/1`` bundle."""

    def __init__(self, config: CitationIntentAdapterConfig) -> None:
        self._config = config
        self._device = _resolve_device(config.device, require_gpu=config.require_gpu)
        self._package = _load_and_verify_package(
            config.package_dir, allow_unapproved=config.allow_unapproved
        )
        self._manifest = self._package.manifest

        try:
            backbone_config = cast(
                Any,
                AutoConfig.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
                    config.package_dir / "backbone_config.json", local_files_only=True
                ),
            )
            backbone = cast(
                Any,
                AutoModel.from_config(  # pyright: ignore[reportUnknownMemberType]
                    backbone_config, dtype=torch.float32
                ),
            )
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            raise PackageInvalid(f"could not load backbone_config.json: {exc}") from None
        model: CitationEncoder = build_architecture(
            self._manifest.arch, backbone, len(self._manifest.roles)
        )
        try:
            state: dict[str, torch.Tensor] = load_file(str(config.package_dir / WEIGHTS_FILE))
        except (SafetensorError, OSError, ValueError) as exc:
            raise PackageInvalid(f"could not read model.safetensors: {exc}") from None
        if any(t.dtype != torch.float32 for t in state.values()):
            raise PackageInvalid("model.safetensors must contain float32 tensors only")
        try:
            model.load_state_dict(state)
        except RuntimeError as exc:
            raise PackageInvalid(
                f"model.safetensors does not match declared arch {self._manifest.arch!r}: {exc}"
            ) from None
        self._model = model.to(self._device).eval()
        try:
            self._tokenizer: Any = AutoTokenizer.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
                config.package_dir, local_files_only=True
            )
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            raise PackageInvalid(
                f"could not load tokenizer from {config.package_dir}: {exc}"
            ) from None
        # Again after loading: a file replaced in between must not score under the old hashes.
        _verify_checksums(config.package_dir, self._manifest)
        logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)

    async def package_info(self) -> VerifiedPackage:
        return self._package

    def _tokenize_with_bisection(
        self, sentences: Sequence[SentenceTargets]
    ) -> tuple[list[TokenizedItem], list[int]]:
        try:
            items = build_items(
                self._manifest.arch, self._tokenizer, sentences, self._manifest.max_len
            )
            return items, []
        except MarkerTruncatedError:
            pass
        if len(sentences) > 1:
            half = len(sentences) // 2
            left_items, left_long = self._tokenize_with_bisection(sentences[:half])
            right_items, right_long = self._tokenize_with_bisection(sentences[half:])
            return left_items + right_items, left_long + right_long
        only = sentences[0]
        if self._manifest.arch != "per_target" or len(only.spans) == 1:
            return [], list(only.target_indices)
        all_items: list[TokenizedItem] = []
        all_long: list[int] = []
        for span, idx in zip(only.spans, only.target_indices, strict=True):
            sub = SentenceTargets(text=only.text, spans=(span,), target_indices=(idx,))
            sub_items, sub_long = self._tokenize_with_bisection([sub])
            all_items.extend(sub_items)
            all_long.extend(sub_long)
        return all_items, all_long

    def _predict_sync(
        self, sentences: Sequence[SentenceTargets], n_targets: int
    ) -> tuple[npt.NDArray[np.float32], frozenset[int], int]:
        items: list[TokenizedItem] = []
        too_long: list[int] = []
        for start in range(0, len(sentences), 1024):
            part_items, part_long = self._tokenize_with_bisection(sentences[start : start + 1024])
            items.extend(part_items)
            too_long.extend(part_long)
        logits = predict_logits(self._model, items, n_targets, batch_size=self._config.batch_size)
        return logits, frozenset(too_long), len(items)

    async def predict_logits(
        self, sentences: Sequence[SentenceTargets], n_targets: int
    ) -> tuple[npt.NDArray[np.float32], frozenset[int], int]:
        return await asyncio.to_thread(self._predict_sync, list(sentences), n_targets)

    async def device(self) -> tuple[str, dict[str, str]]:
        versions = {
            "torch": str(torch.__version__),
            "transformers": version("transformers"),
            "safetensors": version("safetensors"),
        }
        return str(self._device), versions

    def close(self) -> None:
        return None
