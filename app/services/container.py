"""Сборка зависимостей приложения. Единственное место, где связываются слои."""
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from app.config import Settings
from app.integrations.external_system import ExternalSystem
from app.integrations.mock_external_system import MockExternalSystem
from app.services.documents import DocumentService
from app.services.health import HealthService
from app.services.recognition import RecognitionService
from app.services.search import SearchService
from app.services.vehicles import VehicleService
from app.storage.database import Database
from app.storage.dispatches import DispatchRepository
from app.storage.documents import DocumentRepository
from core import FieldExtractor, OCREngine, OllamaLLM, VisionOCREngine


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Services:
    settings: Settings
    db: Database
    llm: OllamaLLM
    recognition: RecognitionService
    documents: DocumentService
    search: SearchService
    vehicles: VehicleService
    health: HealthService
    external: ExternalSystem
    vision_llm: Optional[OllamaLLM] = None  # клиент vision-модели, только при ANALITDOC_OCR_ENGINE=vision

    def close(self) -> None:
        self.db.close()


def build_services(
    settings: Settings,
    *,
    llm: Optional[OllamaLLM] = None,
    ocr_factory: Optional[Callable[[], Any]] = None,
    external_system: Optional[ExternalSystem] = None,
    clock: Optional[Callable[[], datetime]] = None,
) -> Services:
    """llm, ocr_factory, external_system и clock подменяются в тестах; по умолчанию — реальные реализации."""
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    clock = clock or utc_now  # create_app передаёт None, если часы не подменены
    db = Database(settings.db_path)
    llm = llm or OllamaLLM(
        host=settings.ollama_host,
        chat_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        timeout_sec=settings.llm_timeout_sec,
        max_output_tokens=settings.max_output_tokens,
    )
    vision_llm = None
    if ocr_factory is None:
        if settings.ocr_engine == "vision":
            vision_llm = OllamaLLM(
                host=settings.ollama_host,
                chat_model=settings.vision_ocr_model,
                embedding_model=settings.embedding_model,
                timeout_sec=settings.llm_timeout_sec,
                max_output_tokens=settings.vision_ocr_max_output_tokens,
            )
            ocr_factory = lambda: VisionOCREngine(vision_llm, settings.vision_ocr_prompt)  # noqa: E731
        else:
            ocr_factory = OCREngine
    recognition = RecognitionService(FieldExtractor(llm), ocr_factory, settings.recognition_timeout_sec)
    external = external_system or MockExternalSystem(
        settings.mock_data_dir,
        settings.mock_state_dir,
        time_scale=settings.mock_time_scale,
        delay_threshold_minutes=settings.delay_threshold_minutes,
        clock=clock,
    )
    docs = DocumentRepository(db)
    dispatches = DispatchRepository(db)
    search = SearchService(docs, llm, min_semantic_score=settings.semantic_min_score)
    return Services(
        settings=settings,
        db=db,
        llm=llm,
        recognition=recognition,
        documents=DocumentService(docs, recognition, llm,
                                  max_upload_bytes=settings.max_upload_bytes, clock=clock),
        search=search,
        vehicles=VehicleService(docs, dispatches, external, search, clock),
        health=HealthService(db, recognition, llm, external, vision_llm=vision_llm,
                             ocr_engine=settings.ocr_engine),
        external=external,
        vision_llm=vision_llm,
    )
