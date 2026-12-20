"""Failures of duplicate input export, detection, and publication."""

from openknowledge_core.ingestion.errors import ExportRefused, IngestionError


class DetectionRefused(IngestionError):
    """Detection could not proceed due to invalid inputs, options, or quality-gate failure."""


class DetectionMemoryError(DetectionRefused):
    """Detection exceeded its Python or DuckDB memory budget."""


class PublishRefused(IngestionError):
    """Publication to ClickHouse was refused by the audit gate or integrity checks."""


__all__ = ["DetectionMemoryError", "DetectionRefused", "ExportRefused", "PublishRefused"]
