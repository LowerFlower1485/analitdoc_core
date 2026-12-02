"""Поиск ТС по документам.

Три режима, которые можно комбинировать:
  * структурные фильтры (vin, plate_number, owner_name, document_type) — точное совпадение, без LLM;
  * свободный текст q — лексическое совпадение (VIN, госномер, часть владельца/модели) и,
    если доступны эмбеддинги, семантическое сходство (bge-m3 через Ollama);
  * результат группируется по ТС (VIN), чтобы один автомобиль с ПТС и СТС был одной строкой.

Если семантика запрошена, а Ollama недоступна или модель не загружена, возвращается явная ошибка,
а не результат без семантики.
"""
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.errors import ValidationFailed, from_core_error
from app.services.vehicle_info import summarize
from app.storage.documents import DocumentRepository, StoredDocument
from core import LLMError, OllamaLLM, normalize_vin

MIN_PARTIAL_LEN = 3


def _plate(value: str) -> str:
    return re.sub(r"\s+", "", value).upper()


def _matches_filters(doc: StoredDocument, filters: Dict[str, Optional[str]]) -> bool:
    if filters.get("vin") and doc.vin != normalize_vin(filters["vin"]):
        return False
    if filters.get("plate_number") and (not doc.plate_number or _plate(doc.plate_number) != _plate(filters["plate_number"])):
        return False
    if filters.get("owner_name") and filters["owner_name"].casefold() not in (doc.owner_name or "").casefold():
        return False
    if filters.get("document_type") and doc.document_type != filters["document_type"]:
        return False
    return True


def _lexical(doc: StoredDocument, tokens: List[str]) -> Tuple[float, str]:
    """Лучший балл по токенам: 1.0 точное совпадение ключа, 0.7 часть владельца/модели, 0.5 любое поле."""
    best, kind = 0.0, ""
    for token in tokens:
        if doc.vin and normalize_vin(token) == doc.vin:
            return 1.0, "exact"
        if doc.plate_number and _plate(token) == _plate(doc.plate_number):
            return 1.0, "exact"
        if token == doc.id:
            return 1.0, "exact"
        if len(token) < MIN_PARTIAL_LEN:
            continue
        low = token.casefold()
        if low in (doc.owner_name or "").casefold() or low in (doc.vehicle_model or "").casefold():
            if best < 0.7:
                best, kind = 0.7, "partial"
        elif low in doc.search_text.casefold() and best < 0.5:
            best, kind = 0.5, "partial"
    return best, kind


class SearchService:
    def __init__(self, repo: DocumentRepository, embedder: Optional[OllamaLLM], *, min_semantic_score: float):
        self.repo = repo
        self.embedder = embedder
        self.min_semantic_score = min_semantic_score

    def search(self, *, q: Optional[str] = None, vin: Optional[str] = None, plate_number: Optional[str] = None,
               owner_name: Optional[str] = None, document_type: Optional[str] = None,
               limit: int = 20) -> Dict[str, Any]:
        filters = {"vin": vin, "plate_number": plate_number, "owner_name": owner_name,
                   "document_type": document_type}
        filters = {k: v.strip() for k, v in filters.items() if v and v.strip()}
        q = q.strip() if q and q.strip() else None
        if not q and not filters:
            raise ValidationFailed("Укажите хотя бы один параметр: q, vin, plate_number, owner_name или document_type.")

        docs = self.repo.list_all()
        by_vin: Dict[str, List[StoredDocument]] = {}
        for d in docs:
            if d.vin:
                by_vin.setdefault(d.vin, []).append(d)

        scores: Dict[str, Tuple[float, str]] = {}
        semantic_info = {"status": "not_requested"}
        if q:
            tokens = [t for t in re.split(r"[\s,;]+", q) if t]
            for d in docs:
                score, kind = _lexical(d, tokens)
                if score > 0:
                    scores[d.id] = (score, kind)
            semantic_info = self._semantic(q, docs, scores)
        else:
            for d in docs:
                scores[d.id] = (1.0, "filter")

        results = []
        for d in docs:
            if d.id not in scores or not _matches_filters(d, filters):
                continue
            score, kind = scores[d.id]
            results.append((d, score, kind))

        vehicles: Dict[str, Dict[str, Any]] = {}
        for d, score, kind in sorted(results, key=lambda r: -r[1]):
            key = d.vin or f"doc:{d.id}"
            group = vehicles.setdefault(key, {"score": 0.0, "matches": []})
            group["score"] = max(group["score"], score)
            group["matches"].append({"document_id": d.id, "document_type": d.document_type,
                                     "match_type": kind, "score": round(score, 4)})
        ranked = sorted(vehicles.items(), key=lambda kv: -kv[1]["score"])[:limit]

        items = []
        for key, group in ranked:
            vin_key = key if not key.startswith("doc:") else None
            docs_of_vehicle = by_vin.get(vin_key, []) if vin_key else [d for d in docs if d.id == key[4:]]
            summary = summarize(vin_key, docs_of_vehicle)
            items.append({**summary, "score": round(group["score"], 4), "matches": group["matches"]})

        return {"query": {"q": q, **filters}, "semantic": semantic_info, "count": len(items), "vehicles": items}

    def _semantic(self, q: str, docs: List[StoredDocument], scores: Dict[str, Tuple[float, str]]) -> Dict[str, Any]:
        if self.embedder is None:
            return {"status": "disabled"}
        indexed = [d for d in docs if d.embedding is not None and d.embedding_model == self.embedder.embedding_model]
        if not indexed:
            return {"status": "no_embeddings", "documents_without_embedding": len(docs)}
        try:
            query_vec = np.asarray(self.embedder.embed(q), dtype=np.float32)
        except LLMError as e:
            raise from_core_error(e) from e

        query_vec = query_vec / (np.linalg.norm(query_vec) + 1e-8)
        matrix = np.vstack([d.embedding for d in indexed])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        sims = (matrix / norms) @ query_vec
        for d, sim in zip(indexed, sims):
            sim = float(sim)
            if sim >= self.min_semantic_score and sim > scores.get(d.id, (0.0, ""))[0]:
                scores[d.id] = (sim, "semantic")
        return {"status": "ok", "documents_indexed": len(indexed),
                "documents_without_embedding": len(docs) - len(indexed)}
