"""Замер этапов распознавания одного скана: OCR, группировка, извлечение полей.

Запуск из корня проекта:
    .venv/bin/python scripts/benchmark_recognition.py <ПТС|СТС|ЭПТС> скан1.jpg [скан2.jpg]

Движок выбирается так же, как у сервера: ANALITDOC_OCR_ENGINE=paddle|vision (и ANALITDOC_VISION_OCR_*).
Пример сравнения: запустить скрипт дважды на одних и тех же сканах с разными значениями переменной.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from core import FieldExtractor, OCREngine, OllamaLLM, VisionOCREngine  # noqa: E402


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit("Использование: benchmark_recognition.py <ПТС|СТС|ЭПТС> <скан> [второй скан]")
    doc_type, scans = sys.argv[1], sys.argv[2:]
    settings = Settings.from_env()
    llm = OllamaLLM(settings.ollama_host, settings.llm_model, settings.embedding_model,
                    settings.llm_timeout_sec, settings.max_output_tokens)

    t0 = time.perf_counter()
    if settings.ocr_engine == "vision":
        vision = OllamaLLM(settings.ollama_host, settings.vision_ocr_model, settings.embedding_model,
                           settings.llm_timeout_sec, settings.vision_ocr_max_output_tokens)
        ocr = VisionOCREngine(vision, settings.vision_ocr_prompt)
    else:
        ocr = OCREngine()
    t_init = time.perf_counter() - t0

    lines, grouped = [], []
    t0 = time.perf_counter()
    for number, scan in enumerate(scans, start=1):
        part = ocr.extract_lines(scan)
        if len(scans) > 1:
            grouped.append(f"--- Файл {number} ---")
        grouped.extend(ocr.group_lines(part))
        lines.extend(part)
    t_ocr = time.perf_counter() - t0

    t0 = time.perf_counter()
    fields = FieldExtractor(llm).extract_fields(lines, grouped, document_type=doc_type)
    t_extract = time.perf_counter() - t0

    print(f"движок: {settings.ocr_engine} | init: {t_init:.2f} c | ocr: {t_ocr:.2f} c | "
          f"извлечение: {t_extract:.2f} c | строк: {len(grouped)}")
    for key, value in fields.items():
        if value not in (None, "", []):
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
