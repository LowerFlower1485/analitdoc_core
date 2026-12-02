"""Схемы тел запросов. Ответы возвращаются словарями, которые формируют сервисы."""
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field

DocumentType = Literal["ПТС", "СТС", "ЭПТС"]


class ConfirmDocumentRequest(BaseModel):
    document_type: DocumentType
    fields: Dict[str, Any]
    scan_sha256: Optional[str] = Field(default=None, description="Хеш скана из ответа recognize")
    confidence_score: Optional[float] = Field(default=None, description="Уверенность из ответа recognize")


class DispatchRequest(BaseModel):
    route_id: str = Field(min_length=1)
