"""Vector indexing and retrieval failures, on the ingestion error base."""

from openknowledge_core.ingestion.errors import IngestionError, TransientError


class VectorUnavailable(TransientError):
    """Vector store cannot be reached, timed out, or answered with a transient status."""


class VectorRejected(IngestionError):
    """Vector store or source refused a call in a way a retry will not fix."""


class VectorBatchRefused(IngestionError):
    """A vector write batch was rejected by the vector store."""
