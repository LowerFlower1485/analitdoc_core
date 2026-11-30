import os
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

import trip_mock
from core.extractor import DOCUMENT_SCHEMAS, FieldExtractor, compute_confidence_score, is_valid_vin
from core.ocr_engine import OCREngine

DocumentType = Literal["ПТС", "СТС", "ЭПТС"]
MAX_SCAN_BYTES = 12 * 1024 * 1024
WEB_DIR = Path(__file__).resolve().parent / "web"
RECOGNITION_LOCK = Lock()

app = FastAPI(title="AnalitDoc")
app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")


class DocumentReview(BaseModel):
    document_type: DocumentType
    fields: dict[str, Any]


@lru_cache(maxsize=1)
def recognition_engines():
    return (
        OCREngine(allow_fallback=False),
        FieldExtractor(os.getenv("OLLAMA_MODEL", "qwen2.5:3b"), allow_fallback=False),
    )


def recognize_scan(scan_bytes: bytes, suffix: str, document_type: DocumentType):
    with TemporaryDirectory(prefix="analitdoc-") as directory:
        path = Path(directory) / ("scan" + suffix)
        path.write_bytes(scan_bytes)

        # Один экземпляр PaddleOCR выполняет по одному распознаванию за раз.
        with RECOGNITION_LOCK:
            ocr, extractor = recognition_engines()
            lines = ocr.extract_lines(str(path))
            grouped = ocr.group_lines(lines)
            if not grouped:
                raise HTTPException(422, "На скане не удалось прочитать текст. Проверьте качество изображения.")
            fields = extractor.extract_fields(lines, grouped, document_type=document_type)

    confidence = compute_confidence_score(lines, fields)
    fields.pop("document_type")
    return fields, confidence


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.post("/api/documents/recognize")
def recognize(response: Response, document_type: DocumentType = Form(...), scan: UploadFile = File(...)):
    try:
        scan_bytes = scan.file.read(MAX_SCAN_BYTES + 1)
    finally:
        scan.file.close()
    if len(scan_bytes) > MAX_SCAN_BYTES:
        raise HTTPException(413, "Размер скана должен быть не больше 12 МБ.")

    if scan_bytes.startswith(b"\xff\xd8\xff"):
        suffix = ".jpg"
    elif scan_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        suffix = ".png"
    else:
        raise HTTPException(415, "Загрузите изображение в формате JPG или PNG.")

    try:
        fields, confidence = recognize_scan(scan_bytes, suffix, document_type)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc

    response.headers["Cache-Control"] = "no-store"
    return {
        "document_type": document_type,
        "fields": fields,
        "field_schema": DOCUMENT_SCHEMAS[document_type].model_json_schema()["properties"],
        "confidence_score": confidence,
    }


@app.post("/api/documents/confirm")
def confirm(review: DocumentReview, response: Response):
    schema = DOCUMENT_SCHEMAS[review.document_type]
    extra_fields = review.fields.keys() - schema.model_fields.keys()
    if extra_fields:
        raise HTTPException(422, "Лишние поля для выбранного документа: " + ", ".join(sorted(extra_fields)))

    try:
        fields = schema.model_validate(review.fields, strict=True)
    except ValidationError as exc:
        names = {str(error["loc"][0]) for error in exc.errors()}
        labels = [schema.model_fields[name].description for name in sorted(names)]
        raise HTTPException(422, "Проверьте значения полей: " + ", ".join(labels)) from exc

    if fields.vin and not is_valid_vin(fields.vin):
        raise HTTPException(422, "Проверьте VIN. Он должен содержать 17 латинских букв и цифр, без I, O и Q.")

    document = {"document_type": review.document_type, "fields": fields.model_dump(mode="json")}
    admission = trip_mock.check_admission(fields.vin)
    waybill = None
    if admission["allowed"]:
        waybill = {**trip_mock.get_waybill(admission["trip_id"]), "vin": fields.vin}

    response.headers["Cache-Control"] = "no-store"
    return {
        "document": document,
        "admission": admission,
        "waybill": waybill,
    }


@app.get("/api/trips/{trip_id}/positions")
def positions(trip_id: str, offset: int = Query(0, ge=0)):
    try:
        return trip_mock.get_position(trip_id, offset)
    except KeyError as exc:
        raise HTTPException(404, "Рейс не найден.") from exc
