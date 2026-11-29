"""
Извлечение структурированных полей из результатов OCR.

Каждому типу документа соответствует своя Pydantic-схема:
  * BaseVehicleSchema — общие поля;
  * STSSchema — свидетельство о регистрации ТС;
  * PTSSchema — паспорт транспортного средства;
  * EPTSSchema — электронный ПТС / выписка.

Полностью автономно (on-premises), без внешних API.
"""
import json
import logging
import re
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, field_validator

try:
    import ollama
except ImportError:  # pragma: no cover
    ollama = None

logger = logging.getLogger("FieldExtractor")

# Кириллические символы-двойники латиницы, типичные для ошибок OCR в VIN
_VIN_TRANSLIT = str.maketrans({
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M",
    "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T",
    "У": "Y", "Х": "X", "а": "A", "в": "B", "е": "E",
    "к": "K", "м": "M", "н": "H", "о": "O", "р": "P",
    "с": "C", "т": "T", "у": "Y", "х": "X",
})


# ---------------------------------------------------------------------------
# Схемы
# ---------------------------------------------------------------------------
class BaseVehicleSchema(BaseModel):
    """Общие поля автомобильных документов (ПТС/СТС/ЭПТС)."""
    vin: Optional[str] = Field(default=None, description="VIN номер (17 символов, латиница и цифры)")
    vehicle_model: Optional[str] = Field(default=None, description="Марка и модель транспортного средства")
    manufacture_year: Optional[int] = Field(default=None, description="Год выпуска/изготовления")
    category: Optional[str] = Field(default=None, description="Категория ТС (A, B, C, N2, ...)")
    color: Optional[str] = Field(default=None, description="Цвет кузова")
    engine_number: Optional[str] = Field(default=None, description="Номер двигателя")
    chassis_number: Optional[str] = Field(default=None, description="Номер шасси (рамы)")
    body_number: Optional[str] = Field(default=None, description="Номер кузова (кабины, прицепа)")
    power_kw: Optional[float] = Field(default=None, description="Мощность двигателя, кВт")
    power_hp: Optional[float] = Field(default=None, description="Мощность двигателя, л.с.")
    engine_volume_cm3: Optional[int] = Field(default=None, description="Рабочий объём двигателя, см3")
    engine_type: Optional[str] = Field(default=None, description="Тип двигателя")
    eco_class: Optional[str] = Field(default=None, description="Экологический класс")
    max_mass: Optional[int] = Field(default=None, description="Разрешённая максимальная масса, кг")
    unladen_mass: Optional[int] = Field(default=None, description="Масса без нагрузки, кг")

    @field_validator("vin", mode="before")
    @classmethod
    def _normalize_vin(cls, v):
        return normalize_vin(v)


class STSSchema(BaseVehicleSchema):
    """Свидетельство о регистрации ТС (СТС)."""
    plate_number: Optional[str] = Field(default=None, description="Государственный регистрационный знак (госномер)")
    vehicle_type: Optional[str] = Field(default=None, description="Тип ТС (легковой, грузовой, ...)")
    owner_name: Optional[str] = Field(default=None, description="Собственник (ФИО или наименование юрлица)")
    owner_region: Optional[str] = Field(default=None, description="Регион собственника")
    owner_district: Optional[str] = Field(default=None, description="Район собственника")
    owner_city: Optional[str] = Field(default=None, description="Населённый пункт собственника")
    owner_street: Optional[str] = Field(default=None, description="Улица/дом собственника")
    special_marks: Optional[str] = Field(default=None, description="Особые отметки")
    series_number: Optional[str] = Field(default=None, description="Серия и номер свидетельства")
    issue_date: Optional[str] = Field(default=None, description="Дата выдачи свидетельства")
    issued_by: Optional[str] = Field(default=None, description="Кем выдано (подразделение ГИБДД)")


class PTSSchema(BaseVehicleSchema):
    """Паспорт транспортного средства (ПТС)."""
    vehicle_type: Optional[str] = Field(default=None, description="Наименование (тип) ТС")
    manufacturer: Optional[str] = Field(default=None, description="Изготовитель ТС")
    country: Optional[str] = Field(default=None, description="Страна изготовления")
    approval_number: Optional[str] = Field(default=None, description="Одобрение типа ТС №")
    export_country: Optional[str] = Field(default=None, description="Страна вывоза")
    customs_td_number: Optional[str] = Field(default=None, description="Серия/номер ТД, ТПО")
    customs_restrictions: Optional[str] = Field(default=None, description="Таможенные ограничения")
    owners_history: Optional[List[str]] = Field(default=None, description="История собственников")
    series_number: Optional[str] = Field(default=None, description="Серия и номер ПТС")
    issue_date: Optional[str] = Field(default=None, description="Дата выдачи ПТС")
    issued_by: Optional[str] = Field(default=None, description="Кем выдан ПТС")


class EPTSSchema(BaseVehicleSchema):
    """Электронный ПТС / выписка из ЭПТС."""
    status: Optional[str] = Field(default=None, description="Статус ЭПТС")
    statement_number: Optional[str] = Field(default=None, description="Номер выписки")
    issue_date: Optional[str] = Field(default=None, description="Дата оформления")
    statement_date: Optional[str] = Field(default=None, description="Дата формирования выписки")


# ---------------------------------------------------------------------------
# Утилиты
# ---------------------------------------------------------------------------
def _json_type(prop: Dict[str, Any]) -> str:
    """JSON-тип свойства схемы (учитывая anyOf [T, null])."""
    if "anyOf" in prop:
        for sub in prop["anyOf"]:
            if sub.get("type") != "null":
                return sub.get("type")
    return prop.get("type", "string")


def _flat_json_schema(schema_cls) -> Dict[str, Any]:
    """
    Плоская упрощённая JSON-схема (без anyOf/null/$defs).
    Небольшие локальные LLM воспринимают её надёжнее, чем Pydantic-схему по умолчанию.
    """
    raw = schema_cls.model_json_schema()
    properties = {}
    for name, prop in raw.get("properties", {}).items():
        p = {"type": _json_type(prop)}
        if prop.get("description"):
            p["description"] = prop["description"]
        properties[name] = p
    return {"type": "object", "properties": properties, "required": list(properties)}


def normalize_vin(value: Optional[str]) -> Optional[str]:
    """Исправляет типичные опечатки OCR в VIN: кириллица -> латиница, upper, без пробелов."""
    if not value:
        return None
    normalized = value.translate(_VIN_TRANSLIT)
    normalized = normalized.upper().replace(" ", "").replace("-", "")
    return normalized or None


def _looks_like_vin(token: str) -> bool:
    if len(token) != 17:
        return False
    if not token.isalnum():
        return False
    if any(c in token for c in "IOQ"):  # запрещённые в ISO 3779 символы
        return False
    return any(c.isalpha() for c in token) and any(c.isdigit() for c in token)


def _valid_vin(value: Optional[str]) -> bool:
    return bool(value) and _looks_like_vin(normalize_vin(value) or "")


def find_vin_in_lines(ocr_lines: List[Any]) -> Optional[str]:
    """Детерминированный поиск VIN в строках OCR (принимает dict {"text": ...} или строки).

    Отбраковывает номера шасси/кузова/двигателя/бланка и запрещённые символы I/O/Q.
    """
    candidates = []
    for line in ocr_lines:
        text = line.get("text", "") if isinstance(line, dict) else str(line)
        for token in re.split(r"[^A-Za-zА-Яа-я0-9]+", text):
            norm = normalize_vin(token)
            if norm and _looks_like_vin(norm):
                candidates.append((norm, text.upper()))

    if not candidates:
        return None

    for norm, text in candidates:
        if re.search(r"VIN|ИДЕНТИФИКАЦИОН", text):
            return norm

    for norm, text in candidates:
        if re.search(r"ШАССИ|КУЗОВ|ДВИГАТЕЛ|РАМА|БЛАНК|СЕРИЯ", text):
            continue
        return norm

    return None


# ---------------------------------------------------------------------------
# Определение типа документа
# ---------------------------------------------------------------------------
def detect_document_type(lines: List[str]) -> str:
    """
    Определяет тип документа по маркерам в распознанном тексте.
    Возвращает 'СТС', 'ПТС', 'ЭПТС' или 'Неизвестно'.
    """
    text = " ".join(lines).upper()
    if "ЭЛЕКТРОННОГО ПАСПОРТА" in text or ("ВЫПИСКА" in text and "ЭПТС" in text):
        return "ЭПТС"
    if "СВИДЕТЕЛЬСТВО О РЕГИСТРАЦИИ" in text or "СВИДЕТЕЛЬСТВООРЕГИСТРАЦИИ" in text:
        return "СТС"
    if "ПАСПОРТ ТРАНСПОРТНОГО СРЕДСТВА" in text or "ПАСПОРТТРАНСПОРТНОГОСРЕДСТВА" in text:
        return "ПТС"
    return "Неизвестно"


# ---------------------------------------------------------------------------
# Быстрый детерминированный парсер выписок ЭПТС (fast-path, без LLM)
# ---------------------------------------------------------------------------
def _normalize_key(s: str) -> str:
    return re.sub(r"[^A-Za-zА-Яа-я0-9]", "", str(s).upper())


# Нормализованные подписи полей -> имя поля схемы ЭПТС
_EPTS_LABELS = {
    "vin": ["ИДЕНТИФИКАЦИОННЫЙНОМЕР", "VIN"],
    "brand": ["МАРКА"],
    "vehicle_model": ["КОММЕРЧЕСКОЕНАИМЕНОВАНИЕ"],
    "category": ["КАТЕГОРИЯВСООТВЕТСТВИИ"],
    "manufacture_year": ["ГОДИЗГОТОВЛЕНИЯ", "ГОДВЫПУСКА"],
    "engine_number": ["НОМЕРДВИГАТЕЛЯ"],
    "chassis_number": ["НОМЕРШАССИ", "НОМЕРРАМЫ"],
    "body_number": ["НОМЕРКУЗОВА", "НОМЕРКАБИНЫ"],
    "color": ["ЦВЕТ"],
    "eco_class": ["ЭКОЛОГИЧЕСКИЙКЛАСС"],
    "max_mass": ["ТЕХНИЧЕСКИДОПУСТИМАЯМАКСИМАЛЬНАЯМАССА"],
    "engine_volume_cm3": ["РАБОЧИЙОБЪЕМ"],
    "power_kw": ["МАКСИМАЛЬНАЯМОЩНОСТЬ"],
    "status": ["СТАТУС"],
    "issue_date": ["ДАТАОФОРМЛЕНИЯ"],
    "statement_date": ["ДАТАИВРЕМЯФОРМИРОВАНИЯ"],
}

_INT_FIELDS = {"manufacture_year", "max_mass", "engine_volume_cm3"}
_FLOAT_FIELDS = {"power_kw"}


def _match_label(token: str) -> Optional[str]:
    """Возвращает имя поля, если токен является подписью (label) в ЭПТС."""
    norm = _normalize_key(token)
    if not norm:
        return None
    for field, keys in _EPTS_LABELS.items():
        for key in keys:
            if norm == key or norm.startswith(key):
                return field
    return None


def _clean_value(v: str) -> Optional[str]:
    v = (v or "").strip()
    if not v:
        return None
    if _normalize_key(v) in ("ОТСУТСТВУЕТ", "НЕУСТАНОВЛЕН", "НЕТДАННЫХ"):
        return None
    return v


def _to_int(v: Optional[str]) -> Optional[int]:
    if v is None:
        return None
    m = re.search(r"\d+", str(v))
    return int(m.group()) if m else None


def _to_float(v: Optional[str]) -> Optional[float]:
    if v is None:
        return None
    m = re.search(r"\d+(?:[.,]\d+)?", str(v))
    return float(m.group().replace(",", ".")) if m else None


def _inline_value(token: str, field: str) -> Optional[str]:
    """Извлекает значение из самого токена вида 'подпись - значение' или 'подпись: значение'."""
    parts = re.split(r"[-–—:]\s*", token, maxsplit=1)
    if len(parts) == 2 and _match_label(parts[0].strip()) == field:
        return _clean_value(parts[1].strip())
    return None


def parse_epts_fastpath(grouped_lines: List[str]) -> Dict[str, Any]:
    """
    Детерминированное извлечение полей выписки ЭПТС из пар 'Ключ | Значение'.
    Работает за доли миллисекунды без вызова LLM.
    """
    data: Dict[str, Any] = {}
    brand = None
    model = None

    for line in grouped_lines:
        tokens = [t.strip() for t in line.split("|")]
        for i, tok in enumerate(tokens):
            field = _match_label(tok)
            if field is None:
                continue
            val = None
            if i + 1 < len(tokens) and _match_label(tokens[i + 1]) is None:
                val = _clean_value(tokens[i + 1])
            if val is None:
                val = _inline_value(tok, field)

            if field == "brand":
                brand = val or brand
            elif field == "vehicle_model":
                model = val or model
            elif field in _INT_FIELDS:
                data[field] = _to_int(val)
            elif field in _FLOAT_FIELDS:
                data[field] = _to_float(val)
            elif data.get(field) in (None, ""):
                data[field] = val

    data["vehicle_model"] = model or brand
    return EPTSSchema(**data).model_dump()


# ---------------------------------------------------------------------------
# Оценка уверенности
# ---------------------------------------------------------------------------
def compute_confidence_score(ocr_lines: List[Dict[str, Any]], fields: Dict[str, Any]) -> float:
    """
    Оценка уверенности итогового извлечения: 50% — средний confidence OCR,
    50% — доля заполненных значимых полей + валидность VIN.
    """
    avg_ocr = (
        sum(l.get("confidence", 0.0) for l in ocr_lines) / len(ocr_lines)
        if ocr_lines else 0.0
    )
    vin_ok = 1.0 if _valid_vin(fields.get("vin")) else 0.0
    significant = [k for k in fields if k != "document_type"]
    filled = sum(1 for k in significant if fields.get(k) not in (None, "", []))
    ratio = (vin_ok + (filled / len(significant) if significant else 0.0)) / 2.0
    score = 0.5 * avg_ocr + 0.5 * ratio
    return round(min(max(score, 0.0), 1.0), 3)


# ---------------------------------------------------------------------------
# Извлечение
# ---------------------------------------------------------------------------
_SCHEMA_BY_TYPE = {"СТС": STSSchema, "ПТС": PTSSchema, "ЭПТС": EPTSSchema}


class FieldExtractor:
    def __init__(self, model_name: str = "qwen2.5:7b"):
        self.model_name = model_name
        self._ensure_model()

    def _ensure_model(self):
        """Автоматически выбирает доступную модель qwen2.5 из ollama.list()."""
        if ollama is None:
            logger.warning("Библиотека ollama не установлена. Извлечение будет работать в режиме заглушки.")
            return
        try:
            available = self._parse_model_list(ollama.list())
            logger.info(f"Доступные модели Ollama: {available}")
            if self.model_name in available:
                return
            qwen_variants = [m for m in available if "qwen2.5" in m.lower() or "qwen2" in m.lower()]
            if qwen_variants:
                self.model_name = qwen_variants[0]
                logger.info(f"Выбрана доступная модель qwen: {self.model_name}")
            elif available:
                self.model_name = available[0]
                logger.info(f"Выбрана первая доступная модель Ollama: {self.model_name}")
        except Exception as e:
            logger.warning(f"Не удалось получить список моделей Ollama ({e}). Используется: {self.model_name}")

    @staticmethod
    def _parse_model_list(response) -> List[str]:
        if response is None:
            return []
        if hasattr(response, "models"):
            return [getattr(m, "model", str(m)) for m in response.models]
        if isinstance(response, dict) and "models" in response:
            return [m.get("model", "") if isinstance(m, dict) else getattr(m, "model", "") for m in response["models"]]
        if isinstance(response, list):
            return [m.get("model", "") if isinstance(m, dict) else getattr(m, "model", "") for m in response]
        return []

    @staticmethod
    def _system_prompt(doc_type: str) -> str:
        type_hint = {
            "СТС": "Это свидетельство о регистрации ТС (СТС).",
            "ПТС": "Это паспорт транспортного средства (ПТС).",
            "ЭПТС": "Это выписка из электронного ПТС (ЭПТС).",
        }.get(doc_type, "Это автомобильный документ (ПТС/СТС/ЭПТС).")
        return (
            "Ты — эксперт по извлечению данных из автомобильных документов РФ.\n"
            f"{type_hint}\n"
            "Проанализируй распознанный OCR-текст и заполни структуру строго по JSON-схеме.\n"
            "Правила:\n"
            "1. VIN: исправляй опечатки OCR (кириллица -> латиница), ровно 17 символов, без I, O, Q.\n"
            "2. Если поле отсутствует на скане — строго ставь null. Ничего не выдумывай.\n"
            "3. owner_name (только для СТС) заполняй ТОЛЬКО из явного поля 'Собственник'/'Владелец'.\n"
            "   Запрещено брать: организацию-изготовителя ('Паспорт оформил') и данные штампа "
            "электронной подписи (ЭЦП). Если явного блока 'Собственник' нет — null.\n"
            "4. Числовые поля (год, мощность, объём, масса) — числами, без единиц измерения.\n"
            "5. 'отсутствует' / 'не установлен' -> null.\n"
        )

    def extract_fields(
        self,
        ocr_lines: List[Dict[str, Any]],
        grouped_lines: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Извлекает структурированные поля по схеме, соответствующей типу документа:
        1) ЭПТС -> fast-path парсер (без LLM);
        2) СТС/ПТС -> локальная LLM с JSON-схемой нужного типа;
        3) детерминированный поиск VIN в OCR.
        """
        context = grouped_lines if grouped_lines is not None else [l.get("text", "") for l in ocr_lines]
        doc_type = detect_document_type(context)
        raw_text = "\n".join(context)

        # 1) Fast-path для выписок ЭПТС
        if doc_type == "ЭПТС":
            data = parse_epts_fastpath(context)
            data["document_type"] = "ЭПТС"
            logger.info("Fast-path: выписка ЭПТС извлечена детерминированным парсером (без LLM).")
            return self._postprocess(data, context)

        schema_cls = _SCHEMA_BY_TYPE.get(doc_type, BaseVehicleSchema)

        # 2) Локальная LLM по схеме нужного типа
        if ollama is None:
            data = self._dummy_fields(doc_type)
        else:
            data = self._extract_local(raw_text, schema_cls, doc_type)

        data["document_type"] = doc_type
        return self._postprocess(data, context)

    def _postprocess(self, data: Dict[str, Any], context: List[str]) -> Dict[str, Any]:
        """Детерминированный fallback VIN из OCR + очистка chassis_number."""
        if not _valid_vin(data.get("vin")):
            recovered = find_vin_in_lines(context)
            if recovered:
                data["vin"] = recovered
                logger.info(f"VIN восстановлен из OCR: {recovered}")
        if data.get("vin") and data.get("chassis_number") == data.get("vin"):
            data["chassis_number"] = None
        return data

    def _extract_local(self, raw_text: str, schema_cls, doc_type: str) -> Dict[str, Any]:
        schema_json = _flat_json_schema(schema_cls)
        prompt = f"Распознанный текст документа:\n{raw_text}\n\nИзвлеки структурированные данные:"
        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self._system_prompt(doc_type)},
                    {"role": "user", "content": prompt},
                ],
                format=schema_json,
                options={"temperature": 0.0},
                keep_alive="30m",
            )
            parsed = json.loads(response.message.content)
            # Нормализация: строки "null"/"None"/"" -> None (LLM иногда отдаёт их для пустых полей)
            parsed = {
                k: (None if isinstance(v, str) and v.strip().lower() in ("null", "none", "") else v)
                for k, v in parsed.items()
            }
            return schema_cls(**parsed).model_dump()
        except Exception as e:
            logger.error(f"Ошибка при извлечении полей через Ollama: {e}")
            return schema_cls().model_dump()

    @staticmethod
    def _dummy_fields(doc_type: str) -> Dict[str, Any]:
        if doc_type == "СТС":
            return STSSchema(
                vin="XTA217030G1234567", vehicle_model="LADA PRIORA",
                manufacture_year=2021, color="Белый", plate_number="А123ВС777",
                owner_name="Иванов Иван Иванович",
            ).model_dump()
        if doc_type == "ПТС":
            return PTSSchema(
                vin="XTA217030G1234567", vehicle_model="LADA PRIORA",
                manufacture_year=2021,
            ).model_dump()
        return BaseVehicleSchema().model_dump()
