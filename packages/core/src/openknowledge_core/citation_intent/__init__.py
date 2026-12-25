"""Citation intent scoring domain models, calibration, projection and orchestration."""

from openknowledge_core.citation_intent.calibration import (
    ROLES_4,
    ROLES_7,
    decode_roles,
    project_7_to_4,
    verify_calibrator_dict,
)
from openknowledge_core.citation_intent.commands import (
    ScoreCitationIntentFile,
    ScoreCitationIntentResult,
)
from openknowledge_core.citation_intent.errors import (
    CitationIntentError,
    PackageInvalid,
    ScorerUnavailable,
)
from openknowledge_core.citation_intent.io import (
    check_output_writable,
    file_kind,
    read_mentions_file,
    records_to_mentions,
    write_scores_file,
)
from openknowledge_core.citation_intent.models import (
    APPROVED_PACKAGES,
    PACKAGE_FORMAT,
    WEIGHTS_FILE,
    ArchKind,
    BaseModelRef,
    CalibratorParams,
    CitationIntentScore,
    CitationMentionInput,
    DecodeRule,
    PackageManifest,
    Role4,
    Role7,
    ScoreStatus,
    ScoringSummary,
    SentenceTargets,
    TrainingData,
    VerifiedPackage,
)
from openknowledge_core.citation_intent.ports import CitationIntentScorer
from openknowledge_core.citation_intent.service import (
    CitationIntentScoringService,
    group_mentions,
)

__all__ = [
    "APPROVED_PACKAGES",
    "ArchKind",
    "BaseModelRef",
    "CalibratorParams",
    "CitationIntentError",
    "CitationIntentScore",
    "CitationIntentScorer",
    "CitationIntentScoringService",
    "CitationMentionInput",
    "DecodeRule",
    "PACKAGE_FORMAT",
    "PackageInvalid",
    "PackageManifest",
    "ROLES_4",
    "ROLES_7",
    "Role4",
    "Role7",
    "ScoreCitationIntentFile",
    "ScoreCitationIntentResult",
    "ScoreStatus",
    "ScorerUnavailable",
    "ScoringSummary",
    "SentenceTargets",
    "TrainingData",
    "VerifiedPackage",
    "WEIGHTS_FILE",
    "check_output_writable",
    "decode_roles",
    "file_kind",
    "group_mentions",
    "project_7_to_4",
    "read_mentions_file",
    "records_to_mentions",
    "verify_calibrator_dict",
    "write_scores_file",
]
