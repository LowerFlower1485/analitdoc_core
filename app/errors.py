"""Ошибки API. Каждая ошибка имеет HTTP-статус, машинный код и понятное пользователю сообщение."""
from typing import Any, Optional

from core.errors import (
    ExtractionError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    OCRError,
    OCRUnavailableError,
)


class AppError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, *, details: Optional[Any] = None):
        super().__init__(message)
        self.message = message
        self.details = details


class UnsupportedFormat(AppError):
    status_code = 415
    code = "unsupported_format"


class PayloadTooLarge(AppError):
    status_code = 413
    code = "payload_too_large"


class ValidationFailed(AppError):
    status_code = 422
    code = "validation_failed"


class UnreadableScan(AppError):
    status_code = 422
    code = "unreadable_scan"


class NotEligible(AppError):
    status_code = 422
    code = "not_eligible"


class NotFound(AppError):
    status_code = 404
    code = "not_found"


class Conflict(AppError):
    status_code = 409
    code = "conflict"


class Busy(AppError):
    status_code = 503
    code = "busy"


class DependencyUnavailable(AppError):
    status_code = 503
    code = "dependency_unavailable"


class DependencyTimeout(AppError):
    status_code = 504
    code = "timeout"


class BadGateway(AppError):
    """Внешняя система (мок «1С») ответила ошибкой или отказала."""
    status_code = 502
    code = "bad_gateway"


def from_core_error(exc: BaseException) -> AppError:
    """Переводит исключения ядра в ошибки API. Причина (LLMTimeoutError и т.п.) берётся из __cause__."""
    cause = exc.__cause__ if isinstance(exc, ExtractionError) else exc
    if isinstance(cause, LLMTimeoutError):
        return DependencyTimeout(str(cause))
    if isinstance(cause, LLMUnavailableError) or isinstance(exc, OCRUnavailableError):
        return DependencyUnavailable(str(cause if cause is not exc else exc))
    if isinstance(cause, LLMResponseError) or isinstance(exc, ExtractionError):
        return BadGateway(str(exc))
    if isinstance(exc, OCRError):
        return UnreadableScan(str(exc))
    return AppError(str(exc))
