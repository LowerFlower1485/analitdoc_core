"""Проверка готовности: БД, OCR, Ollama (и наличие моделей), внешняя система."""
from typing import Any, Dict

from app.storage.database import Database
from core import LLMError, OllamaLLM


class HealthService:
    def __init__(self, db: Database, recognition, llm: OllamaLLM, external):
        self.db = db
        self.recognition = recognition
        self.llm = llm
        self.external = external

    def _database(self) -> Dict[str, Any]:
        try:
            self.db.ping()
            return {"status": "ok"}
        except Exception as e:
            return {"status": "error", "detail": str(e)}

    def _ocr(self) -> Dict[str, Any]:
        state = self.recognition.ocr_status()
        # not_loaded — нормально: PaddleOCR загружается лениво при первом распознавании
        status = "error" if state["status"] == "unavailable" else "ok"
        return {"status": status, "state": state["status"], **({"detail": state["detail"]} if "detail" in state else {})}

    def _llm(self) -> Dict[str, Any]:
        try:
            models = self.llm.list_models()
        except LLMError as e:
            return {"status": "error", "reachable": False, "detail": str(e)}

        def available(name: str) -> bool:
            return any(m == name or m == f"{name}:latest" for m in models)

        chat_ok = available(self.llm.chat_model)
        emb_ok = available(self.llm.embedding_model)
        return {
            "status": "ok" if chat_ok and emb_ok else "error",
            "reachable": True,
            "host": self.llm.host,
            "chat_model": {"name": self.llm.chat_model, "available": chat_ok},
            "embedding_model": {"name": self.llm.embedding_model, "available": emb_ok,
                                "hint": None if emb_ok else f"ollama pull {self.llm.embedding_model}"},
        }

    def report(self) -> Dict[str, Any]:
        components = {
            "database": self._database(),
            "ocr": self._ocr(),
            "llm": self._llm(),
            "external_system": self.external.health(),
        }
        overall = "ok" if all(c["status"] == "ok" for c in components.values()) else "degraded"
        return {"status": overall, "components": components}
