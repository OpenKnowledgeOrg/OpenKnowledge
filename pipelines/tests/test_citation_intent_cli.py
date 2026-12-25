from __future__ import annotations

import builtins
import hashlib
import json
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner

from openknowledge_core.citation_intent import (
    PACKAGE_FORMAT,
    ROLES_7,
    CitationIntentScoringService,
    DecodeRule,
    PackageInvalid,
    PackageManifest,
    SentenceTargets,
    VerifiedPackage,
    verify_calibrator_dict,
)
from openknowledge_core.citation_intent.models import BaseModelRef, CalibratorMeta, TrainingData
from openknowledge_pipelines import bootstrap, cli
from openknowledge_pipelines.settings import CitationIntentSettings


def _fake_service() -> CitationIntentScoringService:
    payload: dict[str, Any] = {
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
    sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    cal = verify_calibrator_dict({**payload, "sha256": sha})
    manifest = PackageManifest(
        format=PACKAGE_FORMAT,
        model_version="v-cli-test",
        arch="multi_target",
        taxonomy="7class",
        roles=ROLES_7,
        max_len=512,
        dtype="float32",
        deterministic=True,
        decode_rule=DecodeRule(threshold=0.5),
        calibrator=CalibratorMeta(kind="platt_per_class", sha256=sha),
        files={"model.safetensors": "1" * 64},
        base_model=BaseModelRef(
            id="example/encoder", revision="0" * 40, license="apache-2.0", weights_sha256="0" * 64
        ),
        license="test only",
        training_data=TrainingData(
            description="synthetic", license="none", dataset_sha256="0" * 64
        ),
    )

    class _StubScorer:
        async def package_info(self) -> VerifiedPackage:
            return VerifiedPackage(manifest=manifest, calibrator=cal, manifest_sha256="2" * 64)

        async def predict_logits(
            self, sentences: Sequence[SentenceTargets], n_targets: int
        ) -> tuple[npt.NDArray[np.float32], frozenset[int], int]:
            logits = np.full((n_targets, len(ROLES_7)), -2.0, dtype=np.float32)
            logits[:, 2] = 3.0  # U
            return logits, frozenset(), len(sentences)

        async def device(self) -> tuple[str, dict[str, str]]:
            return "cpu", {"torch": "stub"}

    return CitationIntentScoringService(_StubScorer())


def test_cli_scores_flat_parquet_and_nested_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()

    @asynccontextmanager
    async def _open_stub(
        settings: CitationIntentSettings,
        package_dir: Path,
    ) -> AsyncGenerator[CitationIntentScoringService, None]:
        assert package_dir == pkg
        assert settings.citation_intent_device == "cpu"
        assert settings.citation_intent_batch_size == 8
        assert not settings.citation_intent_require_gpu
        assert not settings.citation_intent_allow_unapproved
        yield _fake_service()

    monkeypatch.setattr(bootstrap, "open_citation_intent_scorer", _open_stub)
    runner = CliRunner()

    in_pq = tmp_path / "edges.parquet"
    out_pq = tmp_path / "scored.parquet"
    pq.write_table(  # pyright: ignore[reportUnknownMemberType]
        pa.Table.from_pylist(
            [
                {
                    "citing_id": 1,
                    "cited_id": 2,
                    "sentence_text": "We use [1].",
                    "char_start": 7,
                    "char_end": 10,
                },
                {
                    "citing_id": 1,
                    "cited_id": 3,
                    "sentence_text": None,
                    "char_start": None,
                    "char_end": None,
                },
            ]
        ),
        in_pq,
    )
    res_pq = runner.invoke(
        cli.main,
        [
            "citation-intent",
            "score",
            "--package",
            str(pkg),
            "--input",
            str(in_pq),
            "--output",
            str(out_pq),
            "--device",
            "cpu",
            "--batch-size",
            "8",
        ],
    )
    assert res_pq.exit_code == 0, res_pq.output
    summary = json.loads(res_pq.output)
    assert summary["model_version"] == "v-cli-test"
    assert summary["device"] == "cpu"
    assert summary["versions"] == {"torch": "stub"}
    assert summary["manifest_sha256"] == "2" * 64
    assert summary["weights_sha256"] == "1" * 64
    assert summary["approved"] is False
    assert summary["status"] == {"ok": 1, "context_unavailable": 1}
    rows_pq = pq.read_table(out_pq).to_pylist()  # pyright: ignore[reportUnknownMemberType]
    assert rows_pq[0]["primary_role"] == "U"
    assert rows_pq[1]["edge_weight_hint"] == 1.0

    in_jsonl = tmp_path / "nested.jsonl"
    out_jsonl = tmp_path / "nested_out.jsonl"
    in_jsonl.write_text(
        json.dumps(
            {
                "sentence_id": "s1",
                "text": "Using [1] and [2].",
                "citations": [
                    {"char_start": 6, "char_end": 9, "cited_id": 10},
                    {"char_start": 14, "char_end": 17, "cited_id": 20},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    res_jsonl = runner.invoke(
        cli.main,
        [
            "citation-intent",
            "score",
            "--package",
            str(pkg),
            "--input",
            str(in_jsonl),
            "--output",
            str(out_jsonl),
            "--device",
            "cpu",
            "--batch-size",
            "8",
        ],
    )
    assert res_jsonl.exit_code == 0, res_jsonl.output
    out_lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(out_lines) == 2
    assert all(r["primary_role"] == "U" for r in out_lines)


def test_cli_reports_missing_encoder_extra_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    in_jsonl = tmp_path / "in.jsonl"
    out_jsonl = tmp_path / "out.jsonl"
    in_jsonl.write_text(
        json.dumps({"text": "We use [1].", "char_start": 7, "char_end": 10}) + "\n",
        encoding="utf-8",
    )

    real_import = builtins.__import__

    def _block_adapter(name: str, *args: object, **kwargs: object) -> object:
        if name == "openknowledge_adapters" and args and "citation_intent" in str(args):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        if name.startswith("openknowledge_adapters.citation_intent"):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", _block_adapter)
    runner = CliRunner()
    res = runner.invoke(
        cli.main,
        [
            "citation-intent",
            "score",
            "--package",
            str(pkg),
            "--input",
            str(in_jsonl),
            "--output",
            str(out_jsonl),
        ],
    )
    assert res.exit_code != 0
    assert "encoder extra" in res.output
    assert "Traceback" not in res.output


def test_cli_handles_missing_context_fields_and_output_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()

    @asynccontextmanager
    async def _open_stub(
        settings: CitationIntentSettings,
        package_dir: Path,
    ) -> AsyncGenerator[CitationIntentScoringService, None]:
        del settings, package_dir
        yield _fake_service()

    monkeypatch.setattr(bootstrap, "open_citation_intent_scorer", _open_stub)
    runner = CliRunner()

    no_ctx = tmp_path / "no_ctx.jsonl"
    no_ctx.write_text(json.dumps({"citing_id": 1, "cited_id": 2}) + "\n", encoding="utf-8")
    out_ok = tmp_path / "no_ctx_out.jsonl"
    res = runner.invoke(
        cli.main,
        [
            "citation-intent",
            "score",
            "--package",
            str(pkg),
            "--input",
            str(no_ctx),
            "--output",
            str(out_ok),
        ],
    )
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["status"] == {"context_unavailable": 1}

    # An unwritable output fails before the model loads: here its parent is a regular file.
    def _must_not_open(*_: object) -> None:
        raise AssertionError("the model was opened before the output was checked")

    monkeypatch.setattr(bootstrap, "open_citation_intent_scorer", _must_not_open)
    blocking_file = tmp_path / "not_a_dir"
    blocking_file.write_text("x", encoding="utf-8")
    res_err = runner.invoke(
        cli.main,
        [
            "citation-intent",
            "score",
            "--package",
            str(pkg),
            "--input",
            str(no_ctx),
            "--output",
            str(blocking_file / "scores.jsonl"),
        ],
    )
    assert isinstance(res_err.exception, SystemExit)
    assert res_err.exit_code == 1
    assert "Traceback" not in res_err.output


@pytest.mark.parametrize("flag", [[], ["--allow-unapproved"]])
def test_only_the_flag_lets_an_unapproved_package_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: list[str]
) -> None:
    pytest.importorskip("torch")
    from openknowledge_adapters import citation_intent

    seen: list[bool] = []

    @asynccontextmanager
    async def connect(
        config: citation_intent.CitationIntentAdapterConfig,
    ) -> AsyncGenerator[object, None]:
        seen.append(config.allow_unapproved)
        raise PackageInvalid("stop here")
        yield

    monkeypatch.setattr(citation_intent, "connect", connect)
    # The environment alone must not switch the check off.
    monkeypatch.setenv("OKP_CITATION_INTENT_ALLOW_UNAPPROVED", "true")
    source = tmp_path / "in.jsonl"
    source.write_text(json.dumps({"citing_id": 1, "cited_id": 2}) + "\n", encoding="utf-8")
    paths = ["--package", tmp_path, "--input", source, "--output", tmp_path / "out.jsonl"]
    result = CliRunner().invoke(cli.main, ["citation-intent", "score", *map(str, paths), *flag])
    assert "stop here" in result.output
    assert seen == [bool(flag)]


async def test_bootstrap_reraises_non_encoder_import_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_import = builtins.__import__

    def _break_internal(name: str, *args: object, **kwargs: object) -> object:
        if name == "openknowledge_adapters" and args and "citation_intent" in str(args):
            raise ModuleNotFoundError(
                "No module named 'openknowledge_adapters.citation_intent.arch'",
                name="openknowledge_adapters.citation_intent.arch",
            )
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", _break_internal)
    with pytest.raises(ModuleNotFoundError, match="citation_intent.arch"):
        async with bootstrap.open_citation_intent_scorer(CitationIntentSettings(), tmp_path):
            pass
