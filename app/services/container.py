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
from core import FieldExtractor, OCREngine, OllamaLLM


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
    recognition = RecognitionService(
        FieldExtractor(llm),
        ocr_factory or OCREngine,
        settings.recognition_timeout_sec,
    )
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
        health=HealthService(db, recognition, llm, external),
        external=external,
    )
