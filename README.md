# AnalitDoc Core

Сервис распознавания автомобильных документов (ПТС, СТС, выписка из ЭПТС) и работы с ТС:
поиск по документам, допуск и отправка на маршрут, статус на маршруте.

Распознавание: PaddleOCR + локальная LLM (Ollama, `qwen2.5:3b`). Поиск: структурные фильтры и гибрид
«лексика + семантика» (эмбеддинги `bge-m3`). Внешняя система (состояние ТС и ТО, маршруты, отправка) пока замокана файлами в `data/mock/`.

Справочник моделей документов, хранения в БД и форматов ответов для фронтенда — [SPEC.md](SPEC.md).

## Запуск

Нужны Python 3.11+ и Ollama.

```sh
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull bge-m3          # нужна для семантического поиска (q=...)
python -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
```

Интерфейс: <http://127.0.0.1:8000>. Swagger: <http://127.0.0.1:8000/docs>.
Первое распознавание дольше остальных: PaddleOCR загружает модели при первом обращении.

Второй OCR-движок, `ANALITDOC_OCR_ENGINE=vision`, не требует PaddleOCR: скан читает vision-модель из Ollama, а поля по-прежнему извлекает текстовая LLM. Оба движка имеют один интерфейс (`extract_lines`, `group_lines`). Движок не проверялся на реальных моделях: качество и подходящая подсказка подбираются экспериментом (`scripts/benchmark_recognition.py`).

## Настройка (переменные окружения)

| Переменная | По умолчанию | Назначение |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Адрес Ollama |
| `ANALITDOC_LLM_MODEL` | `qwen2.5:3b` | Модель для полей ПТС и СТС |
| `ANALITDOC_EMBEDDING_MODEL` | `bge-m3` | Модель эмбеддингов для поиска |
| `ANALITDOC_LLM_TIMEOUT_SEC` | `300` | Таймаут одного обращения к Ollama |
| `ANALITDOC_RECOGNITION_TIMEOUT_SEC` | `300` | Таймаут распознавания скана (OCR + LLM) |
| `ANALITDOC_MAX_OUTPUT_TOKENS` | `1024` | Лимит ответа LLM (защита от зацикливания) |
| `ANALITDOC_OCR_ENGINE` | `paddle` | OCR-движок: `paddle` (PaddleOCR + текстовая LLM) или `vision` (vision-модель в Ollama читает скан) |
| `ANALITDOC_VISION_OCR_MODEL` | `glm-ocr` | Модель для `vision` (например, `glm-ocr`, `deepseek-ocr`); загрузить `ollama pull` |
| `ANALITDOC_VISION_OCR_PROMPT` | `Text Recognition:` | Подсказка модели; у разных моделей своя, см. их карточки в Ollama |
| `ANALITDOC_VISION_OCR_MAX_TOKENS` | `2048` | Лимит ответа vision-модели |
| `ANALITDOC_SEMANTIC_MIN_SCORE` | `0.45` | Минимальное косинусное сходство для семантического совпадения |
| `ANALITDOC_STORAGE_DIR` | `storage/` | БД и состояние моков |
| `ANALITDOC_MOCK_DATA_DIR` | `data/mock/` | Исходные данные мока внешней системы |
| `ANALITDOC_MOCK_TIME_SCALE` | `10` | Минут рейса за одну реальную секунду |
| `ANALITDOC_DELAY_THRESHOLD_MIN` | `10` | Отставание, с которого ТС «задерживается» |
| `ANALITDOC_MOCK_VIEWS` | `1` | Тестовые эндпоинты `/api/mock/*` (0 — выключить) |

## Поток работы

1. `POST /api/documents/recognize` — скан → черновик полей (ничего не сохраняет). Если выбранный тип не совпал с типом по тексту скана, в ответе есть `warnings`. СТС принимает один или два файла (лицевая сторона и оборот): `scans` можно повторить. Если на одном фото два документа рядом, при PaddleOCR они распознаются по отдельности.
2. Оператор проверяет поля.
3. `POST /api/documents/confirm` — сохраняет документ. Каждый документ хранится отдельной записью,
   документы разных типов одного ТС не перетираются. Повторно сохранить тот же скан нельзя (409).
4. `GET /api/vehicles/search` — поиск ТС, `GET /api/vehicles/{vin}/documents` — документы ТС.
5. `GET /api/vehicles/{vin}/routes` — допуск (по состоянию ТС во внешней системе и правилам приложения) и маршруты из внешней системы.
6. `POST /api/vehicles/{vin}/dispatches` — отправка на маршрут. Факт отправки пишется во внешнюю систему (мок),
   а в БД приложения — только запись в журнал, чтобы не отправить ТС на тот же маршрут повторно.
7. `GET /api/vehicles/{vin}/status` — статус на маршруте и местоположение из внешней системы. `GET /api/vehicles/on-route` — то же для всех ТС, которые сейчас на маршрутах.

## Эндпоинты

| Метод и путь | Назначение |
| --- | --- |
| `POST /api/documents/recognize` | Распознавание скана, возвращает черновик полей и `scan_sha256` |
| `POST /api/documents/confirm` | Сохранение проверенного документа (201) |
| `GET /api/documents/{id}` | Один документ |
| `GET /api/vehicles/search` | Поиск: `q` (текст), `vin`, `plate_number`, `owner_name`, `document_type`, `limit` |
| `GET /api/vehicles/{vin}` | Базовая информация о ТС по документам |
| `GET /api/vehicles/{vin}/documents` | Все документы ТС для просмотра |
| `GET /api/vehicles/{vin}/status` | Статус: `not_on_route` (не в пути), `on_time` (в пути по графику), `delayed` (в пути, задерживается) и местоположение |
| `GET /api/vehicles/on-route` | Массив статусов ТС, которые находятся на маршруте |
| `GET /api/vehicles/{vin}/routes` | Допуск к отправке, список маршрутов, признак `already_sent` |
| `POST /api/vehicles/{vin}/dispatches` | Отправка на маршрут `{"route_id": "R-001"}` (201; 409 — уже отправлено) |
| `GET /api/vehicles/{vin}/dispatches` | Журнал отправок ТС в этом приложении |
| `GET /api/health` | Состояние БД, OCR, Ollama и моделей, мока внешней системы |
| `GET /api/mock/{state,vehicles,routes,dispatches}` | Просмотр данных мока (только для разработки) |

### Ошибки

Все ошибки приложения в одном формате:

```json
{"error": {"code": "conflict", "message": "Этот скан уже сохранён (документ doc_…).", "details": {...}}}
```

| HTTP | code | Когда |
| --- | --- | --- |
| 404 | `not_found` | ТС, документ или маршрут не найдены |
| 409 | `conflict` | Повтор скана или повторная отправка на маршрут |
| 413 | `payload_too_large` | Скан больше 12 МБ |
| 415 | `unsupported_format` | Не JPG и не PNG |
| 422 | `validation_failed` / `unreadable_scan` / `not_eligible` | Поля не прошли проверку / на скане нет текста / ТС не допущено |
| 502 | `bad_gateway` | Внешняя система отказала или вернула ошибку, ошибка модели |
| 503 | `dependency_unavailable` | Ollama или OCR недоступны |
| 503 | `busy` | Предыдущее распознавание ещё выполняется |
| 504 | `timeout` | Распознавание или обращение к LLM не уложилось в таймаут |

Таймаут распознавания не отменяет задачу: она продолжает работать, а новые скан-запросы получают 503 `busy`,
пока она не завершится. Очередь не копится.

## Структура

```
core/           вычисления без HTTP и БД: OCR (ocr_engine.py — PaddleOCR, vision_ocr.py — vision-LLM), извлечение полей, клиент Ollama (llm.py)
app/
  config.py     настройки из переменных окружения
  errors.py     ошибки API с кодами и HTTP-статусами
  main.py       create_app(): сборка приложения
  api/          маршруты FastAPI и схемы запросов (без логики)
  services/     бизнес-логика: распознавание, документы, поиск, ТС, допуск, health
  storage/      SQLite: документы и журнал отправок, миграции
  integrations/ протокол ExternalSystem и его мок (файлы в data/mock и storage/mock_state)
data/mock/      состояние ТС, ТО, маршруты для мока (редактируется вручную)
web/            демо-страница поверх API (будет заменена React-приложением)
tests/          unittest: сценарии API, ошибки и таймауты, мок, экстрактор
scripts/        benchmark_recognition.py — замер этапов распознавания одного скана;
                seed_mock_documents.py — импорт СТС из мока в базу (см. ниже)
```

Тестовые VIN в моке: `XTA217030G0123456` — допущен; `X96C41R13LEH00006` — допущен, в мок-рейсе задерживается;
`Z8T4C1FS0N1234567` — не допущен (предрейсовая проверка и просроченное ТО).

## Тесты

```sh
python -m unittest discover -s tests -t .
```

Тесты не требуют PaddleOCR и Ollama: OCR, LLM и часы подменяются заглушками (`tests/support.py`).

## Замер распознавания

```sh
python scripts/benchmark_recognition.py СТС test_data/sample.jpg
python scripts/benchmark_recognition.py СТС левая.jpg правая.jpg   # два файла СТС
```

Движок берётся из `ANALITDOC_OCR_ENGINE`, поэтому замер двух движков на одних сканах — это два запуска с разным значением переменной.

## Тестовые СТС из мока

`scripts/seed_mock_documents.py` создаёт по одному СТС на каждое ТС из `data/mock/vehicles.json`, чтобы поиск и просмотр документов работали без сканов. Поля берутся из `data/seed/sts_fields.json` (VIN → поля СТС) и дополняются названием и типом ТС из мока.

```sh
python scripts/seed_mock_documents.py
```

- Работает с существующей базой (`storage/analitdoc.db`); если её нет, завершается с ошибкой и ничего не создаёт. Сначала запустите сервер хотя бы раз, чтобы база появилась.
- Эмбеддинги обязательны (`require_embedding`): без доступной модели `bge-m3` импорт прерывается, а не сохраняет документы без поиска по смыслу.
- Повторный запуск безопасен: ТС, для которых документ уже загружен, пропускаются (по стабильному хешу `analitdoc:mock:vehicle:sts:<VIN>`).
- Выход: `0` — успех, `1` — импорт прерван с сообщением в stderr.
