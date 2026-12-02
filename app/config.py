"""Настройки приложения. Читаются из переменных окружения ANALITDOC_* и OLLAMA_HOST."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OCR_ENGINES = ("paddle", "vision")


@dataclass(frozen=True)
class Settings:
    storage_dir: Path = ROOT / "storage"          # рантайм: БД, состояние моков
    mock_data_dir: Path = ROOT / "data" / "mock"  # исходные данные моков (редактируются вручную)
    web_dir: Path = ROOT / "web"

    ollama_host: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen2.5:3b"
    embedding_model: str = "bge-m3"
    # Таймаут одного обращения к LLM/эмбеддингам. Ollama без GPU может отвечать медленно.
    llm_timeout_sec: float = 300.0
    # Таймаут всего распознавания скана (OCR + LLM).
    recognition_timeout_sec: float = 300.0
    max_output_tokens: int = 1024

    # OCR-движок: "paddle" (PaddleOCR + текстовая LLM для полей) или "vision" (vision-LLM в Ollama читает скан).
    ocr_engine: str = "paddle"
    vision_ocr_model: str = "glm-ocr"
    # Подсказка для vision-модели. Для разных моделей нужна своя (см. карточку модели в Ollama).
    vision_ocr_prompt: str = "Text Recognition:"
    vision_ocr_max_output_tokens: int = 2048  # ответ по целой странице длиннее, чем JSON с полями

    max_upload_bytes: int = 12 * 1024 * 1024
    semantic_min_score: float = 0.45

    # Моки: сколько минут рейса проходит за одну реальную секунду и с какого отставания считать «задерживается».
    mock_time_scale: float = 10.0
    delay_threshold_minutes: float = 10.0
    mock_views_enabled: bool = True

    def __post_init__(self):
        if self.ocr_engine not in OCR_ENGINES:
            raise ValueError(f"ANALITDOC_OCR_ENGINE должен быть одним из: {', '.join(OCR_ENGINES)} (получено {self.ocr_engine!r}).")

    @property
    def db_path(self) -> Path:
        return self.storage_dir / "analitdoc.db"

    @property
    def mock_state_dir(self) -> Path:
        return self.storage_dir / "mock_state"

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ

        def flt(name: str, default: float) -> float:
            return float(env.get(name, default))

        base = cls()
        return cls(
            storage_dir=Path(env.get("ANALITDOC_STORAGE_DIR", base.storage_dir)),
            mock_data_dir=Path(env.get("ANALITDOC_MOCK_DATA_DIR", base.mock_data_dir)),
            ollama_host=env.get("OLLAMA_HOST", base.ollama_host),
            llm_model=env.get("ANALITDOC_LLM_MODEL", base.llm_model),
            embedding_model=env.get("ANALITDOC_EMBEDDING_MODEL", base.embedding_model),
            llm_timeout_sec=flt("ANALITDOC_LLM_TIMEOUT_SEC", base.llm_timeout_sec),
            recognition_timeout_sec=flt("ANALITDOC_RECOGNITION_TIMEOUT_SEC", base.recognition_timeout_sec),
            max_output_tokens=int(env.get("ANALITDOC_MAX_OUTPUT_TOKENS", base.max_output_tokens)),
            ocr_engine=env.get("ANALITDOC_OCR_ENGINE", base.ocr_engine).strip().lower(),
            vision_ocr_model=env.get("ANALITDOC_VISION_OCR_MODEL", base.vision_ocr_model),
            vision_ocr_prompt=env.get("ANALITDOC_VISION_OCR_PROMPT", base.vision_ocr_prompt),
            vision_ocr_max_output_tokens=int(env.get("ANALITDOC_VISION_OCR_MAX_TOKENS",
                                                     base.vision_ocr_max_output_tokens)),
            semantic_min_score=flt("ANALITDOC_SEMANTIC_MIN_SCORE", base.semantic_min_score),
            mock_time_scale=flt("ANALITDOC_MOCK_TIME_SCALE", base.mock_time_scale),
            delay_threshold_minutes=flt("ANALITDOC_DELAY_THRESHOLD_MIN", base.delay_threshold_minutes),
            mock_views_enabled=env.get("ANALITDOC_MOCK_VIEWS", "1") not in ("0", "false", "no"),
        )
