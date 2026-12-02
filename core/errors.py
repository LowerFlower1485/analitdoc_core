"""Исключения вычислительного ядра. Сервисный слой переводит их в HTTP-ошибки."""


class CoreError(Exception):
    """Базовое исключение ядра."""


class OCRUnavailableError(CoreError):
    """PaddleOCR не установлен или его модели не удалось загрузить."""


class OCRError(CoreError):
    """Ошибка во время распознавания изображения."""


class LLMError(CoreError):
    """Базовая ошибка обращения к языковой модели."""


class LLMUnavailableError(LLMError):
    """Сервер LLM недоступен (не запущен, неверный адрес)."""


class LLMTimeoutError(LLMError):
    """LLM не ответила за отведённое время."""


class LLMResponseError(LLMError):
    """LLM ответила ошибкой, отсутствующей моделью или невалидным JSON/вектором."""


class ExtractionError(CoreError):
    """Не удалось извлечь поля из распознанного текста."""
