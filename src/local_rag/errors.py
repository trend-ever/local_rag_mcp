"""Structured domain exceptions for local-rag."""

from __future__ import annotations


class LocalRagError(Exception):
    """Base error with machine-readable code."""

    code: str = "LOCAL_RAG_ERROR"

    def __init__(self, message: str, code: str = "") -> None:
        super().__init__(message)
        if code:
            self.code = code


class ValidationError(LocalRagError):
    code = "VALIDATION_ERROR"


class EncryptedDocumentError(LocalRagError):
    code = "ENCRYPTED_DOCUMENT"


class OcrRequiredError(LocalRagError):
    code = "OCR_REQUIRED"


class ExtractorMissingError(LocalRagError):
    code = "EXTRACTOR_MISSING"


class UnsafeDocumentError(LocalRagError):
    code = "UNSAFE_DOCUMENT"


class EmptyDocumentError(LocalRagError):
    code = "EMPTY_DOCUMENT"


class EmbeddingError(LocalRagError):
    code = "EMBEDDING_ERROR"


class IdempotencyConflictError(LocalRagError):
    code = "IDEMPOTENCY_CONFLICT"


class ComparisonStateError(LocalRagError):
    code = "COMPARISON_STATE_ERROR"
