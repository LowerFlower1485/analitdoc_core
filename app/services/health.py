"""Проверка готовности: БД, OCR, Ollama (и наличие моделей), внешняя система."""
from typing import Any, Dict, Optional

from app.storage.database import Database
from core import LLMError, OllamaLLM


class HealthService:
    def __init__(self, db: Database, recognition, llm: OllamaLLM, external, *,
                 vision_llm: Optional[OllamaLLM] = None, ocr_engine: str = "paddle"):
        self.db = db
        self.recognition = recognition
        self.llm = llm
        self.external = external
        self.vision_llm = vision_llm
        self.ocr_engine = ocr_engine

    def _database(self) -> Dict[str, Any]:
        try:
            self.db.ping()
            return {"status": "ok"}
        except Exception as e:
            return {"status": "error", "detail": str(e)}

    def _ocr(self) -> Dict[str, Any]:
        state = self.recognition.ocr_status()
        # not_loaded — нормально: движок загружается лениво при первом распознавании
        status = "error" if state["status"] == "unavailable" else "ok"
        result = {"status": status, "engine": self.ocr_engine, "state": state["status"],
                  **({"detail": state["detail"]} if "detail" in state else {})}
        if self.vision_llm is not None:  # vision-движку нужна модель в Ollama
            try:
                models = self.vision_llm.list_models()
            except LLMError as e:
                return {**result, "status": "error", "detail": str(e)}
            name = self.vision_llm.chat_model
            available = any(m == name or m == f"{name}:latest" for m in models)
            result["model"] = {"name": name, "available": available,
                               "hint": None if available else f"ollama pull {name}"}
            if not available:
                result["status"] = "error"
        return result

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
