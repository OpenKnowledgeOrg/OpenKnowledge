"""Use case for scoring citation mentions with a verified packaged model."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np

from openknowledge_core.citation_intent.calibration import apply_calibrator, decode_roles
from openknowledge_core.citation_intent.errors import CitationIntentError
from openknowledge_core.citation_intent.models import (
    CitationIntentScore,
    CitationMentionInput,
    ScoreStatus,
    ScoringSummary,
    SentenceTargets,
)
from openknowledge_core.citation_intent.ports import CitationIntentScorer


def group_mentions(
    mentions: Sequence[CitationMentionInput],
) -> tuple[list[ScoreStatus], list[SentenceTargets], list[list[int]]]:
    """Validate spans and group ``ok`` mentions into unique sentences and deduplicated markers.

    Returns ``(initial_statuses, sentences, target_to_row_indices)``.
    Mentions sharing the exact same marker span within a sentence (such as ``[3-5]``) map to one
    target index so the model scores them once and assigns identical outputs.
    """
    statuses: list[ScoreStatus] = []
    grouped: dict[tuple[str, str | int | None, str], dict[tuple[int, int], list[int]]] = {}
    sentence_text: dict[tuple[str, str | int | None, str], str] = {}

    for row_idx, mention in enumerate(mentions):
        text = mention.text
        start, end = mention.char_start, mention.char_end
        if not (text or "").strip() or start is None or end is None:
            statuses.append("context_unavailable")
            continue
        assert text is not None
        if not (0 <= start < end <= len(text)) or text[start:end].isspace():
            statuses.append("invalid_span")
            continue
        statuses.append("ok")
        if mention.group_key is not None:
            key: tuple[str, str | int | None, str] = ("group", mention.group_key, text)
        else:
            key = ("edge", mention.citing_id, text)
        sentence_text[key] = text
        grouped.setdefault(key, {}).setdefault((start, end), []).append(row_idx)

    sentences: list[SentenceTargets] = []
    target_rows: list[list[int]] = []
    for key, span_map in grouped.items():
        spans = tuple(span_map.keys())
        start_target = len(target_rows)
        indices = tuple(range(start_target, start_target + len(spans)))
        sentences.append(
            SentenceTargets(text=sentence_text[key], spans=spans, target_indices=indices)
        )
        target_rows.extend(span_map.values())

    return statuses, sentences, target_rows


class CitationIntentScoringService:
    """Scores citation mentions end-to-end with strict missing-context and span guards."""

    def __init__(
        self,
        scorer: CitationIntentScorer,
        *,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._scorer = scorer
        self._timer = timer

    async def package_roles(self) -> tuple[str, ...]:
        return (await self._scorer.package_info()).manifest.roles

    async def score_mentions(
        self, mentions: Sequence[CitationMentionInput]
    ) -> tuple[list[CitationIntentScore], ScoringSummary]:
        began = self._timer()
        package = await self._scorer.package_info()
        manifest = package.manifest
        device_name, versions = await self._scorer.device()
        roles = manifest.roles
        threshold = manifest.decode_rule.threshold

        statuses, sentences, target_rows = group_mentions(mentions)
        n_targets = len(target_rows)
        if n_targets > 0:
            logits, too_long, backbone_inputs = await self._scorer.predict_logits(
                sentences, n_targets
            )
        else:
            logits = np.empty((0, len(roles)), dtype=np.float32)
            too_long = frozenset[int]()
            backbone_inputs = 0

        for target_idx in too_long:
            for row_idx in target_rows[target_idx]:
                statuses[row_idx] = "context_too_long"

        scored_targets = [i for i in range(n_targets) if i not in too_long]
        if scored_targets and not bool(np.isfinite(logits[scored_targets]).all()):
            raise CitationIntentError("The model returned non-finite logits")

        probs = (
            apply_calibrator(package.calibrator, logits)
            if n_targets > 0
            else np.empty((0, len(roles)), dtype=np.float64)
        )
        fired = (
            decode_roles(probs, threshold=threshold)
            if n_targets > 0
            else np.empty((0, len(roles)), dtype=np.bool_)
        )

        # Default non-ok rows: edge_weight_hint=1.0, never silently mapped to background.
        results: list[CitationIntentScore] = [
            CitationIntentScore(
                sentence_id=m.sentence_id,
                edge_id=m.edge_id,
                citing_id=m.citing_id,
                cited_id=m.cited_id,
                char_start=m.char_start,
                char_end=m.char_end,
                status=statuses[idx],
                probabilities=None,
                predicted_roles=(),
                primary_role=None,
                confidence=None,
                edge_weight_hint=1.0,
                model_version=manifest.model_version,
                manifest_sha256=package.manifest_sha256,
                weights_sha256=package.weights_sha256,
                calibrator_sha256=manifest.calibrator.sha256,
                approved=package.approved,
                deterministic=manifest.deterministic,
            )
            for idx, m in enumerate(mentions)
        ]

        for target_idx in scored_targets:
            row_probs = probs[target_idx]
            predicted_indices = [c for c in range(len(roles)) if bool(fired[target_idx, c])]
            primary_idx = max(predicted_indices, key=lambda c: float(row_probs[c]))
            prob_map = {roles[c]: float(row_probs[c]) for c in range(len(roles))}
            predicted_tuple = tuple(roles[c] for c in predicted_indices)
            primary_role = roles[primary_idx]
            confidence = float(row_probs[primary_idx])
            for row_idx in target_rows[target_idx]:
                m = mentions[row_idx]
                results[row_idx] = CitationIntentScore(
                    sentence_id=m.sentence_id,
                    edge_id=m.edge_id,
                    citing_id=m.citing_id,
                    cited_id=m.cited_id,
                    char_start=m.char_start,
                    char_end=m.char_end,
                    status="ok",
                    probabilities=prob_map,
                    predicted_roles=predicted_tuple,
                    primary_role=primary_role,
                    confidence=confidence,
                    edge_weight_hint=None,
                    model_version=manifest.model_version,
                    manifest_sha256=package.manifest_sha256,
                    weights_sha256=package.weights_sha256,
                    calibrator_sha256=manifest.calibrator.sha256,
                    approved=package.approved,
                    deterministic=manifest.deterministic,
                )

        status_counts: dict[ScoreStatus, int] = dict(Counter(r.status for r in results))
        summary = ScoringSummary(
            model_version=manifest.model_version,
            manifest_sha256=package.manifest_sha256,
            weights_sha256=package.weights_sha256,
            approved=package.approved,
            device=device_name,
            versions=versions,
            citations=len(results),
            status=status_counts,
            unique_sentences=len(sentences),
            backbone_inputs=backbone_inputs,
            seconds=round(max(0.0, self._timer() - began), 3),
        )
        return results, summary
