"""Failures of embedding runs."""

from openknowledge_core.ingestion.errors import IngestionError


class RunRefused(IngestionError):
    """The command would mix configs or images, exceed a cap, or act on a missing step."""


class ShardInvalid(IngestionError):
    """A shard's input or output disagrees with its receipt or breaks the run's rules."""


class EncoderUnavailable(IngestionError):
    """The task found no GPU or no model weights; a retry on the same image will not help."""


class VectorStoreInvalid(IngestionError):
    """A vector store answered with data this code cannot use, as of another dimension."""
