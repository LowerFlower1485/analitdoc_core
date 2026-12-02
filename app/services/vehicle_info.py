"""Сводка о ТС по его документам: VIN, название, тип, госномер, владелец."""
from typing import Any, Dict, List, Optional

from app.storage.documents import StoredDocument

TYPE_ORDER = {"СТС": 0, "ПТС": 1, "ЭПТС": 2}


def _first(values) -> Optional[Any]:
    return next((v for v in values if v not in (None, "", [])), None)


def summarize(vin: Optional[str], docs: List[StoredDocument]) -> Dict[str, Any]:
    ordered = sorted(docs, key=lambda d: TYPE_ORDER.get(d.document_type, 9))
    return {
        "vin": vin,
        "name": _first(d.vehicle_model for d in ordered),
        "vehicle_type": _first(
            d.fields.get("vehicle_type") or d.fields.get("category") for d in ordered
        ),
        "plate_number": _first(d.plate_number for d in ordered),
        "owner_name": _first(d.owner_name for d in ordered),
        "document_types": [d.document_type for d in ordered],
        "documents_count": len(docs),
    }


def public_document(doc: StoredDocument) -> Dict[str, Any]:
    return {
        "id": doc.id,
        "document_type": doc.document_type,
        "vin": doc.vin,
        "plate_number": doc.plate_number,
        "owner_name": doc.owner_name,
        "vehicle_model": doc.vehicle_model,
        "fields": doc.fields,
        "confidence_score": doc.confidence_score,
        "created_at": doc.created_at,
        "semantic_indexed": doc.embedding is not None,
    }
