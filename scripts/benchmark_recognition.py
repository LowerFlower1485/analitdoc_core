"""Замер этапов распознавания одного скана: OCR, группировка, извлечение полей.

Запуск из корня проекта:
    .venv/bin/python scripts/benchmark_recognition.py путь/к/скану.jpg СТС
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from core import FieldExtractor, OCREngine, OllamaLLM  # noqa: E402


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("Использование: benchmark_recognition.py <скан> <ПТС|СТС|ЭПТС>")
    scan, doc_type = sys.argv[1], sys.argv[2]
    settings = Settings.from_env()

    t0 = time.perf_counter()
    ocr = OCREngine()
    t_init = time.perf_counter() - t0

    t0 = time.perf_counter()
    lines = ocr.extract_lines(scan)
    grouped = ocr.group_lines(lines)
    t_ocr = time.perf_counter() - t0

    llm = OllamaLLM(settings.ollama_host, settings.llm_model, settings.embedding_model,
                    settings.llm_timeout_sec, settings.max_output_tokens)
    t0 = time.perf_counter()
    fields = FieldExtractor(llm).extract_fields(lines, grouped, document_type=doc_type)
    t_extract = time.perf_counter() - t0

    print(f"init: {t_init:.2f} c | ocr: {t_ocr:.2f} c | извлечение: {t_extract:.2f} c | строк: {len(grouped)}")
    for key, value in fields.items():
        if value not in (None, "", []):
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
