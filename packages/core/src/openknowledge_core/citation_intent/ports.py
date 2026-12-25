"""Ports citation intent scoring needs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import numpy.typing as npt

from openknowledge_core.citation_intent.models import (
    SentenceTargets,
    VerifiedPackage,
)


class CitationIntentScorer(Protocol):
    """Loads a verified citation-intent package and predicts raw logits for grouped sentences."""

    async def package_info(self) -> VerifiedPackage:
        """Return the verified package: manifest, calibrator and identifying hashes."""
        ...

    async def predict_logits(
        self, sentences: Sequence[SentenceTargets], n_targets: int
    ) -> tuple[npt.NDArray[np.float32], frozenset[int], int]:
        """Return ``(logits[n_targets, C], too_long_target_indices, backbone_inputs)``."""
        ...

    async def device(self) -> tuple[str, dict[str, str]]:
        """The device it runs on and the versions of the libraries that compute."""
        ...
