"""Failures of the duplicate input export."""

from openknowledge_core.ingestion.errors import IngestionError


class ExportRefused(IngestionError):
    """A dataset has no live rows, so the export would not describe the corpus."""
