"""Вычислительное ядро: OCR, извлечение полей, клиент LLM. Без HTTP и БД."""
from .errors import (
    CoreError,
    ExtractionError,
    LLMError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    OCRError,
    OCRUnavailableError,
)
from .extractor import (
    DOCUMENT_SCHEMAS,
    BaseVehicleSchema,
    EPTSSchema,
    FieldExtractor,
    PTSSchema,
    STSSchema,
    compute_confidence_score,
    detect_document_type,
    detect_page_side,
    find_vin_in_lines,
    is_valid_vin,
    normalize_plate,
    normalize_vin,
    parse_epts_fastpath,
)
from .llm import OllamaLLM
from .ocr_engine import OCREngine
from .vision_ocr import VisionOCREngine

__all__ = [
    "CoreError", "ExtractionError", "LLMError", "LLMResponseError", "LLMTimeoutError",
    "LLMUnavailableError", "OCRError", "OCRUnavailableError",
    "DOCUMENT_SCHEMAS", "BaseVehicleSchema", "EPTSSchema", "FieldExtractor", "PTSSchema", "STSSchema",
    "compute_confidence_score", "detect_document_type", "detect_page_side", "find_vin_in_lines", "is_valid_vin",
    "normalize_plate", "normalize_vin", "parse_epts_fastpath", "OllamaLLM", "OCREngine", "VisionOCREngine",
]
