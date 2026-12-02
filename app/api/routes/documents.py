from typing import List

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile, status

from app.api.deps import get_services
from app.api.schemas import ConfirmDocumentRequest, DocumentType
from app.services.container import Services

router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.post("/recognize")
def recognize(
    response: Response,
    document_type: DocumentType = Form(...),
    scans: List[UploadFile] = File(...),
    services: Services = Depends(get_services),
):
    """Распознаёт один или несколько файлов одного документа и возвращает черновик полей. Ничего не сохраняет.

    СТС принимает 1–2 файла (лицевая сторона и оборот), остальные типы — один.
    """
    services.documents.check_files_count(document_type, len(scans))  # до чтения файлов в память
    limit = services.settings.max_upload_bytes
    files = []
    for upload in scans:
        try:
            files.append((upload.filename or "", upload.file.read(limit + 1)))
        finally:
            upload.file.close()
    response.headers["Cache-Control"] = "no-store"
    return services.documents.recognize(files, document_type)


@router.post("/confirm", status_code=status.HTTP_201_CREATED)
def confirm(body: ConfirmDocumentRequest, services: Services = Depends(get_services)):
    """Сохраняет проверенный оператором документ."""
    return services.documents.confirm(body.document_type, body.fields, body.scan_sha256, body.confidence_score)


@router.get("/{doc_id}")
def get_document(doc_id: str, services: Services = Depends(get_services)):
    return services.documents.get(doc_id)
