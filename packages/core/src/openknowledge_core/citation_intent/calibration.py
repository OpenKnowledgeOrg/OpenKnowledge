"""Pure calibration, decoding and 7->4 taxonomy projection for citation intent."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from openknowledge_core.citation_intent.errors import PackageInvalid
from openknowledge_core.citation_intent.models import CalibratorParams, Role4, Role7

ROLES_7: tuple[Role7, ...] = ("B", "M", "U", "E", "S", "D", "F")
ROLES_4: tuple[Role4, ...] = (
    "background",
    "uses_or_extends",
    "compares_supports",
    "compares_contrasts",
)


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def verify_calibrator_dict(data: Mapping[str, Any]) -> CalibratorParams:
    """Validate a calibrator JSON object and verify its canonical sha256 checksum."""
    payload = {k: v for k, v in data.items() if k != "sha256"}
    expected = data.get("sha256")
    if not isinstance(expected, str) or _canonical_sha256(payload) != expected:
        raise PackageInvalid("calibrator.json checksum mismatch")
    params = CalibratorParams.model_validate(data)
    if not (len(params.labels) == len(params.a) == len(params.b) == len(params.positives)):
        raise PackageInvalid("calibrator.json parameter lengths do not match labels")
    return params


def _sigmoid(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Numerically stable sigmoid matching scipy.special.expit without a scipy dependency."""
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_neg = np.exp(x[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def apply_calibrator(
    params: CalibratorParams, logits: npt.NDArray[np.float32] | npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Apply affine per-class calibration ``sigmoid(a * z + b)`` in float64."""
    z = np.asarray(logits, dtype=np.float64)
    a = np.asarray(params.a, dtype=np.float64)
    b = np.asarray(params.b, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != len(params.labels):
        raise ValueError(
            f"Expected logits of shape [N, {len(params.labels)}], got {tuple(z.shape)}"
        )
    return _sigmoid(z * a + b)


def decode_roles(
    probs: npt.NDArray[np.float64] | npt.NDArray[np.float32], threshold: float = 0.5
) -> npt.NDArray[np.bool_]:
    """Decode calibrated probabilities: background fires iff no other role reaches ``threshold``."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected probabilities of shape [N, C>=2], got {tuple(arr.shape)}")
    pred: npt.NDArray[np.bool_] = arr >= threshold
    pred[:, 0] = ~pred[:, 1:].any(axis=1)
    return pred


def project_7_to_4(probs_7: Mapping[str, float]) -> dict[Role4, float]:
    """Project 7-class probabilities to the 4-class taxonomy.

    ``uses_or_extends = max(U, E)``; ``background = 1 - max(UE, S, D)``.
    Decoding the projected probabilities at one common threshold equals mapping decoded 7-class
    roles deterministically.
    """
    missing = [code for code in ROLES_7 if code not in probs_7]
    if missing:
        raise ValueError(f"Missing 7-class probabilities: {missing}")
    ue = max(float(probs_7["U"]), float(probs_7["E"]))
    cs = float(probs_7["S"])
    cc = float(probs_7["D"])
    bg = 1.0 - max(ue, cs, cc)
    return {
        "background": bg,
        "uses_or_extends": ue,
        "compares_supports": cs,
        "compares_contrasts": cc,
    }
