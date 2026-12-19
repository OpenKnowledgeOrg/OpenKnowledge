"""Failures of duplicate input export and detection."""

from openknowledge_core.ingestion.errors import ExportRefused, IngestionError


class DetectionRefused(IngestionError):
    """Detection could not proceed due to invalid inputs, options, or quality-gate failure."""


class DetectionMemoryError(DetectionRefused):
    """Detection exceeded its Python or DuckDB memory budget."""


__all__ = ["DetectionMemoryError", "DetectionRefused", "ExportRefused"]
