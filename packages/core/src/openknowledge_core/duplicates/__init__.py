"""Inputs, rules, quality gate, and Batch orchestration for duplicate detection."""

from openknowledge_core.duplicates.commands import (
    DetectBatch,
    DetectDuplicates,
    DetectResult,
    ExportDuplicateInputs,
    ExportResult,
)
from openknowledge_core.duplicates.detect_service import DuplicateBatchDetection
from openknowledge_core.duplicates.errors import (
    DetectionMemoryError,
    DetectionRefused,
    ExportRefused,
)
from openknowledge_core.duplicates.models import (
    DATASETS,
    DEFAULT_RULE_VERSION,
    DEFAULT_SAMPLE_SEED,
    DETECT_FAMILY,
    OUTPUT_PREFIX,
    PREFIX,
    DetectCandidateCounts,
    DetectJob,
    DetectOptions,
    DetectPaths,
    DetectSubsetInfo,
    DetectTelemetry,
    ExportDataset,
    ExportFile,
    ExportManifest,
    KeyRange,
    LiveTable,
    key_ranges,
    select_subset_parts,
)
from openknowledge_core.duplicates.ports import (
    DetectJobs,
    DuplicateDetector,
    ExportSource,
    ExportStore,
)
from openknowledge_core.duplicates.service import DuplicateInputExport

__all__ = [
    "DATASETS",
    "DEFAULT_RULE_VERSION",
    "DEFAULT_SAMPLE_SEED",
    "DETECT_FAMILY",
    "OUTPUT_PREFIX",
    "PREFIX",
    "DetectBatch",
    "DetectCandidateCounts",
    "DetectDuplicates",
    "DetectJob",
    "DetectJobs",
    "DetectOptions",
    "DetectPaths",
    "DetectResult",
    "DetectSubsetInfo",
    "DetectTelemetry",
    "DetectionMemoryError",
    "DetectionRefused",
    "DuplicateBatchDetection",
    "DuplicateDetector",
    "DuplicateInputExport",
    "ExportDataset",
    "ExportDuplicateInputs",
    "ExportFile",
    "ExportManifest",
    "ExportRefused",
    "ExportResult",
    "ExportSource",
    "ExportStore",
    "KeyRange",
    "LiveTable",
    "key_ranges",
    "select_subset_parts",
]
