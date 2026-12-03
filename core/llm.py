"""Клиент локальной LLM (Ollama): structured output для полей и эмбеддинги для поиска.

Все сетевые ошибки и таймауты переводятся в исключения LLMError, чтобы вызывающий код
мог явно сообщить пользователю о причине, а не получить «выдуманный» результат.
"""
import json
import logging
from typing import Any, Dict, List, Optional

import httpx
import ollama

from .errors import LLMResponseError, LLMTimeoutError, LLMUnavailableError

logger = logging.getLogger("OllamaLLM")

PROBE_TIMEOUT_SEC = 5.0


class OllamaLLM:
    def __init__(
        self,
        host: str,
        chat_model: str,
        embedding_model: str,
        timeout_sec: float,
        max_output_tokens: int = 1024,
    ):
        self.host = host
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.timeout_sec = timeout_sec
        # Лимит токенов защищает от зацикливания модели: ответ обрывается, а не генерируется бесконечно.
        self.max_output_tokens = max_output_tokens
        self._client = ollama.Client(host=host, timeout=timeout_sec)
        self._probe = ollama.Client(host=host, timeout=PROBE_TIMEOUT_SEC)

    def _call(self, fn, model: str, /, *args, **kwargs):
        """Вызов Ollama с переводом сетевых ошибок в LLMError."""
        try:
            return fn(*args, **kwargs)
        except httpx.TimeoutException as e:
            raise LLMTimeoutError(f"Ollama не ответила за {self.timeout_sec:.0f} с (модель {model}).") from e
        except (httpx.TransportError, ConnectionError) as e:  # клиент ollama заменяет ConnectError на ConnectionError
            raise LLMUnavailableError(f"Ollama недоступна по адресу {self.host}.") from e
        except ollama.ResponseError as e:
            if e.status_code == 404:
                raise LLMResponseError(f"Модель {model} не найдена в Ollama. Загрузите её командой ollama pull.") from e
            raise LLMResponseError(f"Ошибка Ollama ({model}): {e.error}") from e

    def list_models(self) -> List[str]:
        """Имена моделей, загруженных в Ollama. Короткий таймаут — для проверки здоровья."""
        response = self._call(self._probe.list, "ollama-list")
        return [m.model for m in response.models]

    def chat_json(self, *, system: str, user: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        """Запрос с JSON-схемой: модель обязана вернуть объект по этой схеме."""
        response = self._call(
            self._client.chat, self.chat_model,
            model=self.chat_model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            think=False,
            format=schema,
            options={"temperature": 0.0, "num_predict": self.max_output_tokens},
            keep_alive="30m",
        )
        content = response.message.content or ""
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            raise LLMResponseError(
                "Модель вернула некорректный JSON (возможно, ответ обрезан лимитом токенов)."
            ) from e
        if not isinstance(data, dict):
            raise LLMResponseError("Модель вернула JSON, который не является объектом.")
        return data

    def chat_text(self, *, prompt: str, images: Optional[List[bytes]] = None) -> str:
        """Свободный текстовый ответ, в том числе по изображениям (для vision-моделей)."""
        message: Dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            message["images"] = images
        response = self._call(
            self._client.chat, self.chat_model,
            model=self.chat_model,
            messages=[message],
            options={"temperature": 0.0, "num_predict": self.max_output_tokens},
            keep_alive="30m",
        )
        return response.message.content or ""

    def embed(self, text: str) -> List[float]:
        response = self._call(self._client.embed, self.embedding_model,
                              model=self.embedding_model, input=text)
        if not response.embeddings or not response.embeddings[0]:
            raise LLMResponseError(f"Модель {self.embedding_model} вернула пустой эмбеддинг.")
        return [float(x) for x in response.embeddings[0]]
