from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from openknowledge_core.citation_intent import (
    PACKAGE_FORMAT,
    ROLES_7,
    CitationIntentError,
    CitationIntentScoringService,
    CitationMentionInput,
    DecodeRule,
    PackageInvalid,
    PackageManifest,
    SentenceTargets,
    VerifiedPackage,
    decode_roles,
    group_mentions,
    project_7_to_4,
    read_mentions_file,
    records_to_mentions,
    verify_calibrator_dict,
    write_scores_file,
)
from openknowledge_core.citation_intent.models import BaseModelRef, CalibratorMeta, TrainingData

BASE_MODEL = BaseModelRef(
    id="example/encoder", revision="0" * 40, license="apache-2.0", weights_sha256="0" * 64
)
TRAINING_DATA = TrainingData(description="synthetic", license="none", dataset_sha256="0" * 64)


def _make_calibrator_dict(labels: tuple[str, ...] = ROLES_7) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "kind": "platt_per_class",
        "labels": list(labels),
        "a": [1.0] * len(labels),
        "b": [0.0] * len(labels),
        "lambda_a": 0.01,
        "lambda_b": 0.001,
        "slope_bounds": [0.2, 5.0],
        "n": 100,
        "positives": [10.0] * len(labels),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    return {**payload, "sha256": digest}


class _FakeScorer:
    def __init__(
        self,
        logits_by_target: npt.NDArray[np.float32],
        too_long: frozenset[int] = frozenset(),
    ) -> None:
        self._cal = verify_calibrator_dict(_make_calibrator_dict())
        self._manifest = PackageManifest(
            format=PACKAGE_FORMAT,
            model_version="v-test",
            arch="multi_target",
            taxonomy="7class",
            roles=ROLES_7,
            max_len=512,
            dtype="float32",
            deterministic=True,
            decode_rule=DecodeRule(threshold=0.5),
            calibrator=CalibratorMeta(kind="platt_per_class", sha256=self._cal.sha256),
            files={"model.safetensors": "1" * 64},
            base_model=BASE_MODEL,
            license="test only",
            training_data=TRAINING_DATA,
        )
        self._logits = logits_by_target
        self._too_long = too_long

    async def package_info(self) -> VerifiedPackage:
        return VerifiedPackage(
            manifest=self._manifest, calibrator=self._cal, manifest_sha256="2" * 64
        )

    async def predict_logits(
        self, sentences: Sequence[SentenceTargets], n_targets: int
    ) -> tuple[npt.NDArray[np.float32], frozenset[int], int]:
        assert self._logits.shape[0] == n_targets
        return self._logits, self._too_long, len(sentences)

    async def device(self) -> tuple[str, dict[str, str]]:
        return "cpu", {"torch": "test"}


def test_calibrator_checksum_verification_and_tamper_rejection() -> None:
    raw = _make_calibrator_dict()
    params = verify_calibrator_dict(raw)
    assert params.labels == ROLES_7

    tampered = {**raw, "b": [0.5] + [0.0] * 6}
    with pytest.raises(PackageInvalid, match="checksum mismatch"):
        verify_calibrator_dict(tampered)

    # Non-finite string ("NaN" / "Infinity") must fail validation even with a matching checksum.
    for field_name, bad_val in [("a", "NaN"), ("b", "Infinity")]:
        bad_payload = {**raw}
        bad_payload.pop("sha256")
        bad_payload[field_name] = [bad_val] + [1.0] * (len(ROLES_7) - 1)
        bad_sha = hashlib.sha256(
            json.dumps(bad_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
                "utf-8"
            )
        ).hexdigest()
        with pytest.raises(ValidationError):
            verify_calibrator_dict({**bad_payload, "sha256": bad_sha})


def test_manifest_requires_background_first_and_ignores_extra_meta_keys() -> None:
    cal = verify_calibrator_dict(_make_calibrator_dict())
    manifest = PackageManifest(
        format=PACKAGE_FORMAT,
        model_version="v-test",
        arch="multi_target",
        taxonomy="7class",
        roles=ROLES_7,
        max_len=512,
        dtype="float32",
        deterministic=True,
        decode_rule=DecodeRule.model_validate({"threshold": 0.5, "future_key": "ok"}),
        calibrator=CalibratorMeta.model_validate(
            {"kind": "platt_per_class", "sha256": cal.sha256, "future_key": 123}
        ),
        files={"model.safetensors": "1" * 64},
        base_model=BASE_MODEL,
        license="test only",
        training_data=TRAINING_DATA,
    )
    assert manifest.roles[0] == "B"
    for field in ("base_model", "license", "training_data"):
        with pytest.raises(ValidationError, match=field):
            PackageManifest.model_validate(manifest.model_dump(exclude={field}))

    with pytest.raises(ValidationError, match="background"):
        PackageManifest(
            format=PACKAGE_FORMAT,
            model_version="v-test",
            arch="multi_target",
            taxonomy="7class",
            roles=("U", "B", "M", "E", "S", "D", "F"),
            max_len=512,
            dtype="float32",
            deterministic=True,
            decode_rule=DecodeRule(threshold=0.5),
            calibrator=CalibratorMeta(kind="platt_per_class", sha256=cal.sha256),
            files={"model.safetensors": "1" * 64},
            base_model=BASE_MODEL,
            license="test only",
            training_data=TRAINING_DATA,
        )

    with pytest.raises(ValidationError, match="unique"):
        PackageManifest(
            format=PACKAGE_FORMAT,
            model_version="v-test",
            arch="multi_target",
            taxonomy="7class",
            roles=("B", "U", "U", "E", "S", "D", "F"),
            max_len=512,
            dtype="float32",
            deterministic=True,
            decode_rule=DecodeRule(threshold=0.5),
            calibrator=CalibratorMeta(kind="platt_per_class", sha256=cal.sha256),
            files={"model.safetensors": "1" * 64},
            base_model=BASE_MODEL,
            license="test only",
            training_data=TRAINING_DATA,
        )


def test_decode_and_7_to_4_projection() -> None:
    probs = np.array(
        [
            [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            [0.9, 0.1, 0.7, 0.2, 0.1, 0.1, 0.1],
        ],
        dtype=np.float64,
    )
    fired = decode_roles(probs, threshold=0.5)
    assert fired[0].tolist() == [True, False, False, False, False, False, False]
    assert fired[1].tolist() == [False, False, True, False, False, False, False]

    proj = project_7_to_4({"B": 0.1, "M": 0.8, "U": 0.2, "E": 0.6, "S": 0.3, "D": 0.1, "F": 0.9})
    assert math.isclose(proj["uses_or_extends"], 0.6)
    assert math.isclose(proj["compares_supports"], 0.3)
    assert math.isclose(proj["compares_contrasts"], 0.1)
    assert math.isclose(proj["background"], 0.4)


def test_group_mentions_deduplicates_shared_markers_and_flags_bad_spans() -> None:
    text = "We use [1-2] and compare with [3]."
    mentions = [
        CitationMentionInput(citing_id=1, cited_id=10, text=text, char_start=7, char_end=12),
        CitationMentionInput(citing_id=1, cited_id=11, text=text, char_start=7, char_end=12),
        CitationMentionInput(citing_id=1, cited_id=12, text=text, char_start=30, char_end=33),
        CitationMentionInput(citing_id=1, cited_id=13, text=None, char_start=0, char_end=3),
        CitationMentionInput(citing_id=1, cited_id=14, text=text, char_start=5, char_end=99),
        CitationMentionInput(citing_id=1, cited_id=15, text=text, char_start=12, char_end=13),
    ]
    statuses, sentences, target_rows = group_mentions(mentions)
    assert statuses == ["ok", "ok", "ok", "context_unavailable"] + ["invalid_span"] * 2
    assert len(sentences) == 1
    assert sentences[0].spans == ((7, 12), (30, 33))
    assert target_rows == [[0, 1], [2]]


async def test_scoring_service_handles_all_statuses_zero_mentions_and_non_finite_logits() -> None:
    empty_service = CitationIntentScoringService(_FakeScorer(np.empty((0, 7), dtype=np.float32)))
    empty_rows, empty_summary = await empty_service.score_mentions([])
    assert empty_rows == []
    assert empty_summary.citations == 0
    assert empty_summary.device == "cpu"
    assert empty_summary.versions == {"torch": "test"}

    text = "We follow [1] and differ from [2]."
    mentions = [
        CitationMentionInput(citing_id=1, cited_id=2, text=text, char_start=10, char_end=13),
        CitationMentionInput(citing_id=1, cited_id=3, text=text, char_start=30, char_end=33),
        CitationMentionInput(citing_id=1, cited_id=4, text="", char_start=None, char_end=None),
        CitationMentionInput(citing_id=1, cited_id=5, text=text, char_start=20, char_end=10),
    ]
    logits = np.array(
        [
            [-2.0, -2.0, 3.0, -2.0, -2.0, -2.0, -2.0],
            [np.nan] * 7,
        ],
        dtype=np.float32,
    )
    service = CitationIntentScoringService(_FakeScorer(logits, too_long=frozenset({1})))
    scores, summary = await service.score_mentions(mentions)

    assert len(scores) == 4
    assert scores[0].status == "ok"
    assert scores[0].primary_role == "U"
    assert scores[0].predicted_roles == ("U",)
    assert scores[0].edge_weight_hint is None
    assert scores[0].confidence is not None and scores[0].confidence > 0.9

    for idx, expected_status in [
        (1, "context_too_long"),
        (2, "context_unavailable"),
        (3, "invalid_span"),
    ]:
        assert scores[idx].status == expected_status
        assert scores[idx].primary_role is None
        assert scores[idx].probabilities is None
        assert scores[idx].predicted_roles == ()
        assert scores[idx].edge_weight_hint == 1.0

    assert summary.citations == 4
    assert summary.device == "cpu"
    assert summary.status == {
        "ok": 1,
        "context_too_long": 1,
        "context_unavailable": 1,
        "invalid_span": 1,
    }

    bad_service = CitationIntentScoringService(
        _FakeScorer(np.full((1, 7), np.nan, dtype=np.float32))
    )
    with pytest.raises(CitationIntentError, match="non-finite logits"):
        await bad_service.score_mentions([mentions[0]])


async def test_float_nan_overflow_and_mixed_ids_roundtrip(tmp_path: Path) -> None:
    text = "Using [1] works."
    records = [
        {
            "citing_id": 12345678.0,
            "cited_id": 20.0,
            "edge_id": float("nan"),
            "sentence_text": text,
            "char_start": 6.0,
            "char_end": 9.0,
        },
        {
            "citing_id": float("nan"),
            "cited_id": 21.0,
            "edge_id": 2**65,  # exceeds int64 -> must serialize as string without OverflowError
            "sentence_text": text,
            "char_start": 6.0,
            "char_end": 9.0,
        },
    ]
    mentions = records_to_mentions(records)
    assert mentions[0].citing_id == 12345678
    assert mentions[0].cited_id == 20
    assert mentions[0].edge_id is None
    assert mentions[1].citing_id is None
    assert mentions[1].edge_id == 2**65

    with pytest.raises(ValueError, match="boolean"):
        records_to_mentions(
            [
                {
                    "citing_id": True,
                    "cited_id": 1,
                    "sentence_text": text,
                    "char_start": 6,
                    "char_end": 9,
                }
            ]
        )

    logits = np.array(
        [
            [-2.0, -2.0, 2.5, -2.0, -2.0, -2.0, -2.0],
            [-2.0, -2.0, 2.5, -2.0, -2.0, -2.0, -2.0],
        ],
        dtype=np.float32,
    )
    service = CitationIntentScoringService(_FakeScorer(logits))
    scores, _ = await service.score_mentions(mentions)
    out_pq = tmp_path / "ids.parquet"
    write_scores_file(out_pq, scores, ROLES_7)
    rows = pq.read_table(out_pq).to_pylist()  # pyright: ignore[reportUnknownMemberType]
    assert rows[0]["citing_id"] == 12345678
    assert rows[1]["citing_id"] is None
    assert rows[1]["edge_id"] == str(2**65)


async def test_missing_context_columns_and_large_integer_offsets(tmp_path: Path) -> None:
    # Entire context field missing must yield context_unavailable, not raise ValueError.
    no_text = records_to_mentions([{"citing_id": 1, "cited_id": 2, "char_start": 0, "char_end": 3}])
    no_offsets = records_to_mentions([{"citing_id": 1, "cited_id": 3, "text": "Use [1]."}])
    # Exact int64 offsets beyond float precision stay exact; >int64 offsets coerce to -1.
    big_offsets = records_to_mentions(
        [
            {
                "citing_id": 1,
                "cited_id": 4,
                "text": "Use [1].",
                "char_start": 9007199254740993,
                "char_end": 9223372036854775807,
            },
            {
                "citing_id": 1,
                "cited_id": 5,
                "text": "Use [1].",
                "char_start": 0,
                "char_end": 10**400,
            },
        ]
    )
    assert big_offsets[0].char_start == 9007199254740993
    assert big_offsets[0].char_end == 9223372036854775807
    assert big_offsets[1].char_end == -1

    service = CitationIntentScoringService(_FakeScorer(np.empty((0, 7), dtype=np.float32)))
    scores, summary = await service.score_mentions(no_text + no_offsets + big_offsets)
    assert [s.status for s in scores] == [
        "context_unavailable",
        "context_unavailable",
        "invalid_span",
        "invalid_span",
    ]
    assert all(s.edge_weight_hint == 1.0 for s in scores)
    assert summary.status == {"context_unavailable": 2, "invalid_span": 2}

    out_pq = tmp_path / "edge_cases.parquet"
    write_scores_file(out_pq, scores, ROLES_7)
    pq_rows = pq.read_table(out_pq).to_pylist()  # pyright: ignore[reportUnknownMemberType]
    assert pq_rows[2]["char_start"] == 9007199254740993
    assert pq_rows[2]["char_end"] == 9223372036854775807
    assert pq_rows[3]["char_end"] == -1


async def test_parquet_and_jsonl_io_roundtrip(tmp_path: Path) -> None:
    text = "Using [1] works."
    in_pq = tmp_path / "in.parquet"
    pq.write_table(  # pyright: ignore[reportUnknownMemberType]
        pa.Table.from_pylist(
            [
                {
                    "citing_id": 10,
                    "cited_id": 20,
                    "sentence_text": text,
                    "char_start": 6,
                    "char_end": 9,
                },
                {
                    "citing_id": 10,
                    "cited_id": 21,
                    "sentence_text": None,
                    "char_start": None,
                    "char_end": None,
                },
            ]
        ),
        in_pq,
    )
    mentions = read_mentions_file(in_pq)
    logits = np.array([[-2.0, -2.0, 2.5, -2.0, -2.0, -2.0, -2.0]], dtype=np.float32)
    service = CitationIntentScoringService(_FakeScorer(logits))
    scores, _ = await service.score_mentions(mentions)

    out_pq = tmp_path / "out.parquet"
    out_jsonl = tmp_path / "out.jsonl"
    write_scores_file(out_pq, scores, ROLES_7)
    write_scores_file(out_jsonl, scores, ROLES_7)

    pq_rows = pq.read_table(out_pq).to_pylist()  # pyright: ignore[reportUnknownMemberType]
    jsonl_rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(pq_rows) == 2 and len(jsonl_rows) == 2
    assert pq_rows[0]["primary_role"] == "U" and pq_rows[0]["edge_weight_hint"] is None
    assert pq_rows[1]["status"] == "context_unavailable" and pq_rows[1]["edge_weight_hint"] == 1.0
    assert jsonl_rows[0]["primary_role"] == "U"
    assert jsonl_rows[1]["status"] == "context_unavailable"
    for row in (*pq_rows, *jsonl_rows):
        assert (row["manifest_sha256"], row["weights_sha256"]) == ("2" * 64, "1" * 64)
        assert row["approved"] is False
