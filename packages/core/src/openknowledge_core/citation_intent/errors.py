"""Failures of citation intent scoring."""

from openknowledge_core.ingestion.errors import IngestionError


class CitationIntentError(IngestionError):
    """Base error for citation intent scoring."""


class PackageInvalid(CitationIntentError):
    """The packaged model manifest, calibrator or file checksums failed verification."""


class ScorerUnavailable(CitationIntentError):
    """The requested scoring device or model runtime is unavailable."""
