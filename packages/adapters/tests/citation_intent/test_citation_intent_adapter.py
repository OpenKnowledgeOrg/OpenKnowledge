from __future__ import annotations

import hashlib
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
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import AutoModel, BertConfig, PreTrainedTokenizerFast

from openknowledge_adapters.citation_intent import (
    CitationIntentAdapterConfig,
    PackagedCitationIntentScorer,
    connect,
)
from openknowledge_adapters.citation_intent import scorer as scorer_module
from openknowledge_adapters.citation_intent.arch import build_architecture
from openknowledge_adapters.citation_intent.config import DeviceChoice
from openknowledge_core.citation_intent import (
    APPROVED_PACKAGES,
    PACKAGE_FORMAT,
    ROLES_7,
    ArchKind,
    CitationIntentScoringService,
    CitationMentionInput,
    PackageInvalid,
    ScorerUnavailable,
    SentenceTargets,
)

# Reference raw logits computed with packages/v1.0.0/code/models.py on seed-7 synthetic weights.
GOLDEN_LOGITS: dict[ArchKind, list[list[float]]] = {
    "multi_target": [
        [1.017177, 0.443747, 0.369871, 1.888761, -0.998742, 0.942658, -0.251847],
        [0.720952, 0.787331, 0.756957, 1.517742, -0.961204, 0.112534, -0.272692],
        [0.501276, 1.124786, 0.843892, 1.397743, -1.212055, 0.890656, 1.177393],
    ],
    "per_target": [
        [-0.165468, -0.291633, 0.252018, 0.029005, 0.369671, -0.240086, -0.335275],
        [-0.164784, -0.293722, 0.248174, 0.031214, 0.363931, -0.251724, -0.333711],
        [-0.174891, -0.267867, 0.220622, 0.028317, 0.294859, -0.225947, -0.295309],
    ],
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _config(
    package_dir: Path,
    device: DeviceChoice = "cpu",
    *,
    batch_size: int = 32,
    require_gpu: bool = False,
) -> CitationIntentAdapterConfig:
    """Synthetic packages are never on the approved list."""
    return CitationIntentAdapterConfig(
        package_dir=package_dir,
        device=device,
        batch_size=batch_size,
        require_gpu=require_gpu,
        allow_unapproved=True,
    )


def _build_synthetic_package(
    pkg_dir: Path,
    *,
    arch: ArchKind = "multi_target",
    max_len: int = 32,
    with_special_tokens: bool = False,
) -> Path:
    pkg_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "we": 4,
        "use": 5,
        "compare": 6,
        "and": 7,
        "with": 8,
        "method": 9,
        "cite1": 10,
        "cite2": 11,
        "extra": 12,
        "<TARGET_CITE>": 13,
        "</TARGET_CITE>": 14,
    }
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    if with_special_tokens:
        tok_backend.post_processor = TemplateProcessing(  # pyright: ignore[reportAttributeAccessIssue]
            single="[CLS] $A [SEP]",
            special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
        )
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    fast_tok.save_pretrained(pkg_dir)  # pyright: ignore[reportUnknownMemberType]

    backbone_cfg = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        pad_token_id=0,
    )
    (pkg_dir / "backbone_config.json").write_text(backbone_cfg.to_json_string(), encoding="utf-8")

    torch.manual_seed(7)  # pyright: ignore[reportUnknownMemberType]
    backbone = cast(
        Any,
        AutoModel.from_config(  # pyright: ignore[reportUnknownMemberType]
            backbone_cfg, dtype=torch.float32
        ),
    )
    model = build_architecture(arch, backbone, len(ROLES_7))
    save_file(
        {k: v.contiguous().float() for k, v in model.state_dict().items()},
        str(pkg_dir / "model.safetensors"),
    )

    cal_payload: dict[str, Any] = {
        "kind": "platt_per_class",
        "labels": list(ROLES_7),
        "a": [1.0] * len(ROLES_7),
        "b": [0.0] * len(ROLES_7),
        "lambda_a": 0.01,
        "lambda_b": 0.001,
        "slope_bounds": [0.2, 5.0],
        "n": 10,
        "positives": [2.0] * len(ROLES_7),
    }
    cal_sha = hashlib.sha256(
        json.dumps(cal_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()
    (pkg_dir / "calibrator.json").write_text(
        json.dumps({**cal_payload, "sha256": cal_sha}, indent=2), encoding="utf-8"
    )

    tracked = [
        "backbone_config.json",
        "calibrator.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    manifest = {
        "format": PACKAGE_FORMAT,
        "model_version": "v-synth-1",
        "arch": arch,
        "taxonomy": "7class",
        "roles": list(ROLES_7),
        "max_len": max_len,
        "dtype": "float32",
        "deterministic": True,
        "decode_rule": {"threshold": 0.5, "applies_to": "calibrated probabilities"},
        "calibrator": {"kind": "platt_per_class", "sha256": cal_sha, "fitted_on": "synthetic"},
        "files": {name: _sha256(pkg_dir / name) for name in tracked},
        "base_model": {
            "id": "example/encoder",
            "revision": "0" * 40,
            "license": "apache-2.0",
            "weights_sha256": "0" * 64,
        },
        "license": "test only",
        "training_data": {
            "description": "synthetic",
            "license": "none",
            "dataset_sha256": "0" * 64,
        },
    }
    (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return pkg_dir


@pytest.mark.parametrize("arch", ["multi_target", "per_target"])
async def test_packaged_scorer_matches_golden_reference_and_batch_invariance(
    tmp_path: Path, arch: ArchKind
) -> None:
    pkg = _build_synthetic_package(tmp_path / f"pkg_{arch}", arch=arch, max_len=32)
    s1 = "we use cite1 and compare with cite2"
    s2 = "we use method cite1"
    mentions = [
        CitationMentionInput(citing_id=1, cited_id=10, text=s1, char_start=7, char_end=12),
        CitationMentionInput(citing_id=1, cited_id=11, text=s1, char_start=30, char_end=35),
        CitationMentionInput(citing_id=2, cited_id=12, text=s2, char_start=14, char_end=19),
    ]
    sentences = [
        SentenceTargets(text=s1, spans=((7, 12), (30, 35)), target_indices=(0, 1)),
        SentenceTargets(text=s2, spans=((14, 19),), target_indices=(2,)),
    ]

    async with connect(_config(package_dir=pkg, device="cpu", batch_size=1)) as scorer_b1:
        logits_b1, too_long, _ = await scorer_b1.predict_logits(sentences, 3)
        assert not too_long
        np.testing.assert_allclose(logits_b1, np.array(GOLDEN_LOGITS[arch]), atol=1e-5)
        rows_b1, summary_b1 = await CitationIntentScoringService(scorer_b1).score_mentions(mentions)

    async with connect(_config(package_dir=pkg, device="cpu", batch_size=4)) as scorer_b4:
        rows_b4, _ = await CitationIntentScoringService(scorer_b4).score_mentions(mentions)

    assert summary_b1.status == {"ok": 3}
    assert summary_b1.device == "cpu"
    assert "torch" in summary_b1.versions
    for r1, r4 in zip(rows_b1, rows_b4, strict=True):
        assert r1.predicted_roles == r4.predicted_roles
        assert r1.probabilities is not None and r4.probabilities is not None
        diff = max(abs(r1.probabilities[k] - r4.probabilities[k]) for k in ROLES_7)
        assert diff < 1e-5


async def test_overlong_context_is_isolated_by_bisection(tmp_path: Path) -> None:
    pkg = _build_synthetic_package(tmp_path / "pkg_short", arch="multi_target", max_len=12)
    short_text = "we use cite1"
    long_text = " ".join(["extra"] * 25 + ["cite2"])
    c2_start = long_text.index("cite2")
    mentions = [
        CitationMentionInput(citing_id=1, cited_id=10, text=short_text, char_start=7, char_end=12),
        CitationMentionInput(
            citing_id=2, cited_id=11, text=long_text, char_start=c2_start, char_end=c2_start + 5
        ),
    ]
    async with connect(_config(package_dir=pkg, device="cpu", batch_size=4)) as scorer:
        rows, summary = await CitationIntentScoringService(scorer).score_mentions(mentions)

    assert rows[0].status == "ok"
    assert rows[1].status == "context_too_long"
    assert rows[1].edge_weight_hint == 1.0
    assert summary.status == {"ok": 1, "context_too_long": 1}


async def test_cut_off_span_is_too_long_even_if_a_later_span_fits(tmp_path: Path) -> None:
    pkg = _build_synthetic_package(tmp_path / "pkg_nested", max_len=8)
    text = "we use cite1 and compare with " + " ".join(["extra"] * 10)
    mentions = [
        CitationMentionInput(citing_id=1, cited_id=10, text=text, char_start=3, char_end=len(text)),
        CitationMentionInput(citing_id=1, cited_id=11, text=text, char_start=7, char_end=12),
    ]
    async with connect(_config(package_dir=pkg, device="cpu")) as scorer:
        rows, _ = await CitationIntentScoringService(scorer).score_mentions(mentions)

    assert rows[0].status == "context_too_long"


async def test_only_the_approved_manifest_loads_without_opting_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = _build_synthetic_package(tmp_path / "pkg")
    manifest_sha256 = _sha256(pkg / "manifest.json")
    strict = CitationIntentAdapterConfig(package_dir=pkg, device="cpu")
    mentions = [
        CitationMentionInput(text="we use cite1", char_start=7, char_end=12),
        CitationMentionInput(text=None),
    ]

    with pytest.raises(PackageInvalid, match="not the approved"):
        PackagedCitationIntentScorer(strict)
    async with connect(_config(package_dir=pkg, device="cpu")) as scorer:
        rows, summary = await CitationIntentScoringService(scorer).score_mentions(mentions)
    assert [summary.approved, *(row.approved for row in rows)] == [False] * 3
    assert rows[0].manifest_sha256 == summary.manifest_sha256 == manifest_sha256
    assert rows[0].weights_sha256 == summary.weights_sha256 == _sha256(pkg / "model.safetensors")

    monkeypatch.setitem(APPROVED_PACKAGES, "v-synth-1", manifest_sha256)
    async with connect(strict) as scorer:
        rows, summary = await CitationIntentScoringService(scorer).score_mentions(mentions)
    assert [summary.approved, *(row.approved for row in rows)] == [True] * 3

    # Same version and calibrator, other content: no longer the approved package.
    m = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
    m["training_data"]["description"] = "retrained"
    (pkg / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(PackageInvalid, match="not the approved"):
        PackagedCitationIntentScorer(strict)


def test_weights_replaced_while_loading_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = _build_synthetic_package(tmp_path / "pkg")

    def replace_then_load(path: str) -> dict[str, torch.Tensor]:
        save_file({k: v + 1 for k, v in load_file(path).items()}, path)
        return load_file(path)

    monkeypatch.setattr(scorer_module, "load_file", replace_then_load)
    with pytest.raises(PackageInvalid, match="does not match its checksum"):
        PackagedCitationIntentScorer(_config(package_dir=pkg))


async def test_exact_fit_with_special_tokens_is_not_truncated(tmp_path: Path) -> None:
    # 6 content tokens + [CLS] + [SEP] == max_len=8; trailing [SEP] has offset (0, 0).
    pkg = _build_synthetic_package(
        tmp_path / "pkg_special", arch="multi_target", max_len=8, with_special_tokens=True
    )
    exact_fit = "we use method and compare cite1"
    overflow = "we use method and compare with cite2"
    mentions = [
        CitationMentionInput(
            citing_id=1,
            cited_id=10,
            text=exact_fit,
            char_start=exact_fit.index("cite1"),
            char_end=exact_fit.index("cite1") + 5,
        ),
        CitationMentionInput(
            citing_id=2,
            cited_id=11,
            text=overflow,
            char_start=overflow.index("cite2"),
            char_end=overflow.index("cite2") + 5,
        ),
    ]
    async with connect(_config(package_dir=pkg, device="cpu", batch_size=4)) as scorer:
        rows, summary = await CitationIntentScoringService(scorer).score_mentions(mentions)

    assert rows[0].status == "ok"
    assert rows[1].status == "context_too_long"
    assert summary.status == {"ok": 1, "context_too_long": 1}


def test_package_integrity_and_device_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. require_gpu=True conflicts with explicit cpu even when CUDA is available
    pkg = _build_synthetic_package(tmp_path / "pkg_base")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(ScorerUnavailable, match="conflicts with device"):
        PackagedCitationIntentScorer(_config(package_dir=pkg, device="cpu", require_gpu=True))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ScorerUnavailable, match="no CUDA device"):
        PackagedCitationIntentScorer(_config(package_dir=pkg, device="auto", require_gpu=True))

    # 2. Unlisted extra file (e.g. added_tokens.json) is rejected
    extra_pkg = _build_synthetic_package(tmp_path / "pkg_extra")
    (extra_pkg / "added_tokens.json").write_text('{"extra_tok": 15}', encoding="utf-8")
    with pytest.raises(PackageInvalid, match="unlisted file"):
        PackagedCitationIntentScorer(_config(package_dir=extra_pkg, device="cpu"))

    # 3. Path traversal in manifest.files is rejected
    escape_pkg = _build_synthetic_package(tmp_path / "pkg_escape")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    m = json.loads((escape_pkg / "manifest.json").read_text(encoding="utf-8"))
    m["files"]["../outside.txt"] = _sha256(outside)
    (escape_pkg / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(PackageInvalid, match="escapes package dir"):
        PackagedCitationIntentScorer(_config(package_dir=escape_pkg, device="cpu"))

    # 4. Calibrator / manifest mismatch and non-object calibrator.json are rejected
    cal_pkg = _build_synthetic_package(tmp_path / "pkg_cal_bad")
    (cal_pkg / "calibrator.json").write_text("[]", encoding="utf-8")
    m = json.loads((cal_pkg / "manifest.json").read_text(encoding="utf-8"))
    m["files"]["calibrator.json"] = _sha256(cal_pkg / "calibrator.json")
    (cal_pkg / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(PackageInvalid, match="JSON object"):
        PackagedCitationIntentScorer(_config(package_dir=cal_pkg, device="cpu"))

    # 5. Corrupt safetensors with matching checksum raises PackageInvalid (not SafetensorError)
    corrupt_pkg = _build_synthetic_package(tmp_path / "pkg_corrupt")
    (corrupt_pkg / "model.safetensors").write_bytes(b"not-a-safetensor")
    m = json.loads((corrupt_pkg / "manifest.json").read_text(encoding="utf-8"))
    m["files"]["model.safetensors"] = _sha256(corrupt_pkg / "model.safetensors")
    (corrupt_pkg / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(PackageInvalid, match="could not read model.safetensors"):
        PackagedCitationIntentScorer(_config(package_dir=corrupt_pkg, device="cpu"))

    # 6. Arch mismatch raises PackageInvalid (not raw RuntimeError)
    arch_pkg = _build_synthetic_package(tmp_path / "pkg_arch_mismatch", arch="multi_target")
    m = json.loads((arch_pkg / "manifest.json").read_text(encoding="utf-8"))
    m["arch"] = "per_target"
    (arch_pkg / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(PackageInvalid, match="does not match declared arch"):
        PackagedCitationIntentScorer(_config(package_dir=arch_pkg, device="cpu"))

    # 7. Corrupt backbone_config.json or tokenizer.json with matching checksum raises PackageInvalid
    bad_cfg_pkg = _build_synthetic_package(tmp_path / "pkg_bad_cfg")
    (bad_cfg_pkg / "backbone_config.json").write_text("{not-json", encoding="utf-8")
    m = json.loads((bad_cfg_pkg / "manifest.json").read_text(encoding="utf-8"))
    m["files"]["backbone_config.json"] = _sha256(bad_cfg_pkg / "backbone_config.json")
    (bad_cfg_pkg / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(PackageInvalid, match="backbone_config.json"):
        PackagedCitationIntentScorer(_config(package_dir=bad_cfg_pkg, device="cpu"))

    bad_tok_pkg = _build_synthetic_package(tmp_path / "pkg_bad_tok")
    (bad_tok_pkg / "tokenizer.json").write_text("{not-json", encoding="utf-8")
    m = json.loads((bad_tok_pkg / "manifest.json").read_text(encoding="utf-8"))
    m["files"]["tokenizer.json"] = _sha256(bad_tok_pkg / "tokenizer.json")
    (bad_tok_pkg / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(PackageInvalid, match="tokenizer"):
        PackagedCitationIntentScorer(_config(package_dir=bad_tok_pkg, device="cpu"))

    # 8. Tampered weights fail checksum
    weights_path = pkg / "model.safetensors"
    weights_path.write_bytes(weights_path.read_bytes() + b"\x00")
    with pytest.raises(PackageInvalid, match="does not match its checksum"):
        PackagedCitationIntentScorer(_config(package_dir=pkg, device="cpu"))
