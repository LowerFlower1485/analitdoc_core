# AnalitDoc — справочник моделей и API

Статический референс для фронтенда: модели документов, их хранение в БД и формат ответов API.
Интерактивная документация — `/docs` (Swagger). Все тела — JSON в UTF-8, время — ISO 8601 (UTC).

## 1. Модели документов

Три типа документов: `ПТС`, `СТС`, `ЭПТС`. Каждый — своя схема: общие поля (`BaseVehicleSchema`, 16) плюс свои.
Все поля необязательны и могут быть `null`. При сохранении строки обрезаются по краям, пустая строка становится `null`.
`vin` нормализуется при сохранении: кириллица → латиница, верхний регистр, без пробелов; формат — 17 символов, без I, O, Q.
Даты хранятся строкой как напечатаны или распознаны, единого формата нет.

### Общие поля (все типы, 16)

| Поле | Тип (всегда может быть `null`) | Описание |
| --- | --- | --- |
| `vin` | string | VIN номер (17 символов, латиница и цифры) |
| `vehicle_model` | string | Марка и модель транспортного средства |
| `manufacture_year` | integer | Год выпуска/изготовления |
| `category` | string | Категория ТС (A, B, C, N2, ...) |
| `color` | string | Цвет кузова |
| `engine_model` | string | Модель двигателя |
| `engine_number` | string | Номер двигателя |
| `chassis_number` | string | Номер шасси (рамы) |
| `body_number` | string | Номер кузова (кабины, прицепа) |
| `power_kw` | number | Мощность двигателя, кВт |
| `power_hp` | number | Мощность двигателя, л.с. |
| `engine_volume_cm3` | integer | Рабочий объём двигателя, см3 |
| `engine_type` | string | Тип двигателя |
| `eco_class` | string | Экологический класс |
| `max_mass` | integer | Разрешённая максимальная масса, кг |
| `unladen_mass` | integer | Масса без нагрузки, кг |

### СТС — общие + 13

| Поле | Тип (всегда может быть `null`) | Описание |
| --- | --- | --- |
| `plate_number` | string | Государственный регистрационный знак (госномер) |
| `vehicle_type` | string | Тип ТС (легковой, грузовой, ...) |
| `owner_name` | string | Собственник (ФИО или наименование юрлица) |
| `owner_region` | string | Регион собственника |
| `owner_district` | string | Район собственника |
| `owner_city` | string | Населённый пункт собственника |
| `owner_street` | string | Улица/дом собственника |
| `owner_house` | string | Дом, корпус, квартира собственника |
| `special_marks` | string | Особые отметки |
| `series_number` | string | Серия и номер свидетельства |
| `pts_series_number` | string | Серия и номер паспорта ТС (ПТС), указанные в СТС |
| `issue_date` | string | Дата выдачи свидетельства |
| `issued_by` | string | Кем выдано (подразделение ГИБДД) |

### ПТС — общие + 11

| Поле | Тип (всегда может быть `null`) | Описание |
| --- | --- | --- |
| `vehicle_type` | string | Наименование (тип) ТС |
| `manufacturer` | string | Изготовитель ТС |
| `country` | string | Страна изготовления |
| `approval_number` | string | Одобрение типа ТС № |
| `export_country` | string | Страна вывоза |
| `customs_td_number` | string | Серия/номер ТД, ТПО |
| `customs_restrictions` | string | Таможенные ограничения |
| `owners_history` | string[] | История собственников |
| `series_number` | string | Серия и номер ПТС |
| `issue_date` | string | Дата выдачи ПТС |
| `issued_by` | string | Кем выдан ПТС |

### ЭПТС — общие + 4

| Поле | Тип (всегда может быть `null`) | Описание |
| --- | --- | --- |
| `status` | string | Статус ЭПТС |
| `statement_number` | string | Номер выписки |
| `issue_date` | string | Дата оформления |
| `statement_date` | string | Дата формирования выписки |

Итого полей: СТС 29, ПТС 27, ЭПТС 20. Значение типа документа везде — строка `"ПТС" | "СТС" | "ЭПТС"`.

## 2. Хранение в БД

SQLite, файл `storage/analitdoc.db`, версия схемы — `PRAGMA user_version`. Один документ — одна строка.
Документы разных типов одного ТС хранятся отдельными строками, связь между ними — по `vin`.

### Таблица `documents`

| Колонка | Тип | Описание |
| --- | --- | --- |
| `id` | TEXT PK | `doc_` + 10 hex-символов |
| `document_type` | TEXT | `ПТС` / `СТС` / `ЭПТС` (CHECK) |
| `vin` | TEXT, индекс | Нормализованный VIN (обязателен при сохранении через API) |
| `plate_number`, `owner_name`, `vehicle_model` | TEXT | Копии одноимённых полей для поиска (у ПТС и ЭПТС часть из них `NULL`) |
| `fields_json` | TEXT | JSON со **всеми** полями схемы документа (отсутствующие — `null`) |
| `scan_sha256` | TEXT, уникальный | Хеш скана (набора файлов). Один скан нельзя сохранить дважды (`NULL` не ограничивается) |
| `confidence_score` | REAL | Уверенность распознавания 0..1 (если клиент передал) |
| `search_text` | TEXT | Текст, из которого построен эмбеддинг |
| `embedding` | BLOB | Вектор `bge-m3`, 1024 × float32; в API не отдаётся. `NULL`, если эмбеддинг не удалось построить |
| `embedding_model` | TEXT | Модель эмбеддинга (при смене модели старые векторы в поиске не участвуют) |
| `created_at` | TEXT | Время сохранения |

### Таблица `dispatches` — журнал отправок на маршрут

Рейс и состояние ТС хранятся во внешней системе. Здесь только журнал, защищающий от повторной отправки.

| Колонка | Тип | Описание |
| --- | --- | --- |
| `id` | TEXT PK | `disp_` + 12 hex-символов |
| `vin`, `route_id` | TEXT | ТС и маршрут. Уникальна пара, пока `status` ∈ `pending`, `sent` |
| `status` | TEXT | `pending` (запрос идёт) · `sent` (принято внешней системой) · `failed` (отказ, повтор разрешён) |
| `external_dispatch_id` | TEXT | Номер отправки во внешней системе |
| `error` | TEXT | Причина отказа при `failed` |
| `created_at`, `updated_at` | TEXT | Время создания и обновления |

## 3. API: документы

### `POST /api/documents/recognize` — распознавание скана

Запрос `multipart/form-data`:

| Поле | Описание |
| --- | --- |
| `document_type` | `ПТС` / `СТС` / `ЭПТС` |
| `scans` | Файл JPG или PNG, до 12 МБ. Поле можно повторить: **СТС принимает 1–2 файла** (лицевая сторона и оборот, порядок любой), ПТС и ЭПТС — ровно один |

Пример (JS): `for (const f of files) form.append('scans', f)`. Ничего не сохраняет.
Распознавание всех файлов вместе идёт до 5 минут (общий таймаут).

> **Изменение контракта.** Раньше поле называлось `scan` (один файл), в ответе был числовой `pages`.
> Теперь поле `scans` (повторяемое), а `pages` заменён списком `files`. Остальные поля ответа и `confirm` не изменились.

```json
{
  "document_type": "СТС",
  "detected_document_type": "СТС",
  "files": [
    { "index": 0, "filename": "front.jpg", "side": "front", "pages": 1, "lines": 42 },
    { "index": 1, "filename": "back.jpg", "side": "back", "pages": 1, "lines": 31 }
  ],
  "warnings": [],
  "fields": { "vin": "XTA217030G0123456", "vehicle_model": "LADA PRIORA", "...": null },
  "field_schema": { "vin": { "description": "VIN номер (17 символов...)", "anyOf": [{"type": "string"}, {"type": "null"}] }, "...": {} },
  "confidence_score": 0.878,
  "scan_sha256": "df4f7b1d..."
}
```

- `fields` — все поля схемы выбранного типа (`null` у ненайденных), объединённые по всем файлам. Показывать в форме для проверки оператором.
- `field_schema` — свойства JSON Schema выбранного типа: `description` — подпись поля, тип — в `type` или `anyOf` (`string`, `integer`, `number`, `array`).
- `files` — по одному элементу на загруженный файл, в порядке загрузки. `side` — только для СТС: `front` (есть заголовок «Свидетельство о регистрации»), `back`, `unknown`; для ПТС и ЭПТС `null`. `pages` — 2, если на одном фото два документа рядом и они распознаны по отдельности (только при PaddleOCR). `lines` — число распознанных строк.
- `detected_document_type` — тип по тексту всех файлов (`ПТС`/`СТС`/`ЭПТС`/`"Неизвестно"`). Если он не совпал с выбранным, в `warnings` приходит текст предупреждения.
- `warnings` — предупреждения для оператора: тип не совпал; два файла похожи на одну сторону; для СТС загружен один файл (поля с другой стороны останутся пустыми).
- `scan_sha256` — хеш набора файлов: для одного файла — его sha256, для двух — sha256 от отсортированных хешей файлов (не зависит от порядка загрузки). Вместе с `confidence_score` возвращается в `confirm`; по нему запрещено повторное сохранение того же набора.
- `confidence_score` — при OCR без оценок уверенности (`ANALITDOC_OCR_ENGINE=vision`) считается только по заполненности полей и валидности VIN.

Ошибки: `422 validation_failed` — нет файлов, больше файлов, чем разрешено для типа (`details: {max_files, received}`), или один и тот же файл загружен дважды · `415 unsupported_format` — любой из файлов не JPG/PNG · `413 payload_too_large` — любой файл больше лимита · `422 unreadable_scan` — в файле нет текста (в сообщении указан номер файла).

### `POST /api/documents/confirm` — сохранение проверенного документа

Запрос JSON: `{"document_type": "СТС", "fields": {...}, "scan_sha256": "...", "confidence_score": 0.878}`.
Последние два поля необязательны. Валидация строгая: типы значений должны точно совпадать со схемой (числа — числами), лишние поля запрещены, `vin` обязателен.

Ответ `201`:

```json
{
  "document": {
    "id": "doc_4d6e3f9e36", "document_type": "СТС", "vin": "XTA217030G0123456",
    "plate_number": "А123ВС777", "owner_name": "Иванов Иван Иванович", "vehicle_model": "LADA PRIORA",
    "fields": { "...": "все поля схемы документа" },
    "confidence_score": 0.878, "created_at": "2026-12-02T05:01:44+00:00", "semantic_indexed": true
  },
  "indexing": { "semantic": "ok" }
}
```

`indexing.semantic`: `ok` · `skipped: <причина>` (документ сохранён, но не участвует в семантическом поиске) · `disabled`.
Повторный скан — `409` с `error.details.existing_document_id`.

### `GET /api/documents/{id}`

Возвращает объект `document` (как выше). `404`, если документа нет.

## 4. API: ТС

Ключ ТС — VIN. Информация о ТС собирается из его документов.

### `GET /api/vehicles/search` — поиск

Параметры (нужен хотя бы один): `q` — текст (VIN, госномер, часть ФИО или модели, смысловой запрос), `vin`, `plate_number`,
`owner_name` (подстрока), `document_type`, `limit` (1–100, по умолчанию 20). Фильтры объединяются через И.

```json
{
  "query": { "q": "белая легковая машина" },
  "semantic": { "status": "ok" },
  "count": 1,
  "vehicles": [{
    "vin": "XTA217030G0123456", "name": "LADA PRIORA", "vehicle_type": "Легковой",
    "plate_number": "А123ВС777", "owner_name": "Иванов Иван Иванович",
    "document_types": ["СТС", "ПТС"], "documents_count": 2, "score": 0.56,
    "matches": [{ "document_id": "doc_4d6e3f9e36", "document_type": "СТС", "match_type": "semantic", "score": 0.56 }]
  }]
}
```

- `match_type`: `exact` (VIN, госномер, id) · `partial` (часть ФИО/модели/любого поля) · `semantic` · `filter` (только фильтры).
- `semantic.status`: `not_requested` (нет `q`) · `ok` · `no_embeddings` (в базе нет проиндексированных документов) · `disabled`.
  Если семантика нужна, а Ollama недоступна, приходит `503 dependency_unavailable`.
- Результаты по убыванию `score`.

### `GET /api/vehicles/{vin}`

`{"vin", "name", "vehicle_type", "plate_number", "owner_name", "document_types", "documents_count"}` — как элемент `vehicles` выше, без `score` и `matches`. `404`, если документов нет.

### `GET /api/vehicles/{vin}/documents`

Массив объектов `document` (формат из раздела 3), порядок: СТС, ПТС, ЭПТС. `404`, если документов нет.

### `GET /api/vehicles/{vin}/status` — статус на маршруте

Данные берутся из внешней системы. `404`, если внешняя система не знает ТС.
В моке статус, маршрут, координаты и время в пути задаются в `tracking` в `data/mock/vehicles.json` и меняются при редактировании файла. `checked_at` отражает время запроса. Журнал отправок ведётся независимо.

```json
{
  "vin": "XTA217030G0123457",
  "vehicle": null,
  "status": "on_time",
  "status_label": "В пути, успевает",
  "route_id": "R-001",
  "location": { "latitude": 55.524, "longitude": 38.02 },
  "elapsed_minutes": 35,
  "checked_at": "2026-12-02T05:02:39+00:00"
}
```

`status`: `not_on_route` · `on_time` · `delayed`. Вне рейса `route_id` и `elapsed_minutes` равны `null`,
а `location` содержит последнее известное место или `null`. Поле `vehicle` содержит сводку по документам или `null`, если документов нет.

### `GET /api/vehicles/on-route` — ТС на маршрутах

Возвращает массив объектов в формате `GET /api/vehicles/{vin}/status`. В него входят ТС с указанным `tracking.route_id` и `tracking.status`, отличным от `not_on_route`. Сводка `vehicle` равна `null`, если у ТС нет сохранённых документов. Если подходящих ТС нет, ответ — `[]`.

### `GET /api/vehicles/{vin}/routes` — допуск и маршруты

```json
{
  "vin": "XTA217030G0123456",
  "vehicle": { "name": "LADA PRIORA", "vehicle_type": "Легковой автомобиль", "pretrip_passed": true,
               "maintenance_status": "ok", "next_due_date": "2027-03-01" },
  "eligibility": { "allowed": true, "reasons": [], "warnings": [] },
  "routes": [{
    "id": "R-001", "name": "Москва → Коломна", "planned_minutes": 95.0, "already_sent": false,
    "start": { "name": "Москва", "latitude": 55.7558, "longitude": 37.6176 },
    "destination": { "name": "Коломна", "latitude": 55.1028, "longitude": 38.7533 },
    "points": [{ "latitude": 55.7558, "longitude": 37.6176, "elapsed_minutes": 0 }]
  }]
}
```

`vehicle` — `null`, если внешняя система не знает ТС (тогда `allowed: false`). `maintenance_status`: `ok` · `due_soon` · `overdue`.
`eligibility.reasons` — почему отправка запрещена, `warnings` — предупреждения при разрешённой отправке.
`already_sent: true` — ТС уже отправлено на этот маршрут.

### `POST /api/vehicles/{vin}/dispatches` — отправка на маршрут

Запрос: `{"route_id": "R-001"}`. Ответ `201`:

```json
{ "dispatch_id": "disp_01184670a4e7", "vin": "XTA217030G0123456", "route_id": "R-001", "status": "sent",
  "external_dispatch_id": "EXT-96E43A82", "dispatched_at": "2026-12-02T05:02:39+00:00", "warnings": [] }
```

Ошибки: `404` — нет маршрута · `409` — уже отправлено на этот маршрут · `422 not_eligible` (`details.reasons`) — ТС не допущено · `502` — отказ внешней системы.

### `GET /api/vehicles/{vin}/dispatches`

Журнал отправок этого приложения: массив `{dispatch_id, route_id, status, external_dispatch_id, error, created_at, updated_at}`, `status` — `pending`/`sent`/`failed`.

### `GET /api/health`

`{"status": "ok" | "degraded", "components": {"database", "ocr", "llm", "external_system"}}`. У каждого компонента есть `status` (`ok`/`error`) и подробности.
`ocr.engine`: `paddle` | `vision` (выбирается на сервере). `ocr.state`: `not_loaded` (загрузится при первом скане — это нормально) · `ready` · `unavailable`.
При `vision` в `ocr` есть ещё `model` (`name`, `available`, `hint`): нужна ли модель загрузить в Ollama.
`llm` содержит `reachable`, а также `chat_model` и `embedding_model` с флагом `available` (для отсутствующей — подсказка `hint`).

## 5. Формат ошибок

```json
{ "error": { "code": "conflict", "message": "Понятный текст для пользователя", "details": { } } }
```

`details` есть не всегда. Ошибки разбора параметров запроса (неверный тип, пропущено поле) приходят в стандартном формате FastAPI: `{"detail": [...]}`, статус 422.

| HTTP | `code` | Когда |
| --- | --- | --- |
| 404 | `not_found` | ТС, документ или маршрут не найдены |
| 409 | `conflict` | Повторное сохранение скана или повторная отправка на маршрут |
| 413 | `payload_too_large` | Скан больше 12 МБ |
| 415 | `unsupported_format` | Не JPG и не PNG |
| 422 | `validation_failed` | Поля не прошли проверку (`details.fields` — имена полей) |
| 422 | `unreadable_scan` | На скане не найден текст |
| 422 | `not_eligible` | ТС не допущено к отправке (`details.reasons`) |
| 502 | `bad_gateway` | Отказ внешней системы или ошибка языковой модели |
| 503 | `dependency_unavailable` | Недоступны Ollama или OCR |
| 503 | `busy` | Предыдущее распознавание ещё выполняется, повторить позже |
| 504 | `timeout` | Распознавание или обращение к модели не уложилось в таймаут (по умолчанию 300 с) |
