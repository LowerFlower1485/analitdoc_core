"""OCR-движок на базе vision-LLM в Ollama (например, glm-ocr или deepseek-ocr).

Интерфейс тот же, что у OCREngine: extract_lines(путь) и group_lines(строки), поэтому движки
взаимозаменяемы (выбор — переменной окружения ANALITDOC_OCR_ENGINE).

Отличия от PaddleOCR:
  * модель возвращает текст/markdown целиком, без координат и оценок уверенности: у строк
    confidence=None, bounding_box=[0, 0, 0, 0]; порядок строк — как в ответе модели;
  * табличные строки markdown («| метка | значение |») приводятся к виду «метка | значение»,
    как после группировки Paddle, чтобы дальнейшее извлечение полей не зависело от движка;
  * пустой ответ — это «текст не найден» (пустой список), а не ошибка; сбои сети и таймауты
    поднимаются как LLMError и не маскируются.
"""
import logging
import re
from typing import Any, Dict, List

import cv2

from .errors import OCRError
from .llm import OllamaLLM

logger = logging.getLogger("VisionOCREngine")

# Теги разметки deepseek-ocr: <|ref|>текст<|/ref|><|det|>[[x1, y1, x2, y2]]<|/det|>
_GROUNDING = re.compile(r"<\|ref\|>(.*?)<\|/ref\|><\|det\|>.*?<\|/det\|>", re.S)
_MARKDOWN_RULE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")
_CODE_FENCE = re.compile(r"^```\w*$")


class VisionOCREngine:
    def __init__(self, llm: OllamaLLM, prompt: str, max_side: int = 1800):
        self.llm = llm
        self.prompt = prompt
        self.max_side = max_side

    def _load_jpeg(self, image_path: str) -> bytes:
        img = cv2.imread(image_path)
        if img is None:
            raise OCRError("Файл не читается как изображение.")
        h, w = img.shape[:2]
        if max(h, w) > self.max_side:
            scale = self.max_side / max(h, w)
            img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise OCRError("Не удалось подготовить изображение для модели.")
        return encoded.tobytes()

    def extract_lines(self, image_path: str) -> List[Dict[str, Any]]:
        answer = self.llm.chat_text(prompt=self.prompt, images=[self._load_jpeg(image_path)])
        lines = [
            {"text": text, "confidence": None, "bounding_box": [0, 0, 0, 0], "page": 0}
            for text in self.parse_answer(answer)
        ]
        logger.info(f"Vision OCR ({self.llm.chat_model}): {len(lines)} строк.")
        return lines

    @staticmethod
    def parse_answer(answer: str) -> List[str]:
        """Ответ модели -> список строк текста (без разметки, пустых строк и разделителей таблиц)."""
        answer = _GROUNDING.sub(r"\1", answer)
        result: List[str] = []
        for raw in answer.splitlines():
            line = raw.strip()
            if not line or _CODE_FENCE.match(line) or _MARKDOWN_RULE.match(line):
                continue
            line = re.sub(r"^#+\s*", "", line)  # заголовки markdown
            if line.startswith("|"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                line = " | ".join(c for c in cells if c)
            if line:
                result.append(line)
        return result

    @staticmethod
    def group_lines(lines: List[Dict[str, Any]], y_tolerance: Any = None) -> List[str]:
        """Строки уже упорядочены моделью; страницы (если есть) идут по возрастанию."""
        ordered = sorted(lines, key=lambda l: l.get("page", 0))  # sorted устойчива: порядок внутри страницы сохраняется
        return [l["text"] for l in ordered if l["text"].strip()]
