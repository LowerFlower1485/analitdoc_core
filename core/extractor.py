"""
Извлечение структурированных полей из результатов OCR.

Каждому типу документа соответствует своя Pydantic-схема:
  * BaseVehicleSchema — общие поля;
  * STSSchema — свидетельство о регистрации ТС;
  * PTSSchema — паспорт транспортного средства;
  * EPTSSchema — электронный ПТС / выписка.

Полностью автономно (on-premises), без внешних API.
"""
import logging
import re
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .errors import ExtractionError, LLMError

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
    model_config = ConfigDict(allow_inf_nan=False)

    vin: Optional[str] = Field(default=None, description="VIN номер (17 символов, латиница и цифры)")
    vehicle_model: Optional[str] = Field(default=None, description="Марка и модель транспортного средства")
    manufacture_year: Optional[int] = Field(default=None, description="Год выпуска/изготовления")
    category: Optional[str] = Field(default=None, description="Категория ТС (A, B, C, N2, ...)")
    color: Optional[str] = Field(default=None, description="Цвет кузова")
    engine_model: Optional[str] = Field(default=None, description="Модель двигателя")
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
        return normalize_vin(v) if isinstance(v, str) else v


class STSSchema(BaseVehicleSchema):
    """Свидетельство о регистрации ТС (СТС)."""
    plate_number: Optional[str] = Field(default=None, description="Государственный регистрационный знак (госномер)")
    vehicle_type: Optional[str] = Field(default=None, description="Тип ТС (легковой, грузовой, ...)")
    owner_name: Optional[str] = Field(default=None, description="Собственник (ФИО или наименование юрлица)")
    owner_region: Optional[str] = Field(default=None, description="Регион собственника")
    owner_district: Optional[str] = Field(default=None, description="Район собственника")
    owner_city: Optional[str] = Field(default=None, description="Населённый пункт собственника")
    owner_street: Optional[str] = Field(default=None, description="Улица/дом собственника")
    owner_house: Optional[str] = Field(default=None, description="Дом, корпус, квартира собственника")
    special_marks: Optional[str] = Field(default=None, description="Особые отметки")
    series_number: Optional[str] = Field(default=None, description="Серия и номер свидетельства")
    pts_series_number: Optional[str] = Field(default=None, description="Серия и номер паспорта ТС (ПТС), указанные в СТС")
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
def normalize_vin(value: Optional[str]) -> Optional[str]:
    """Исправляет типичные опечатки OCR в VIN: кириллица -> латиница, upper, без пробелов."""
    if not value:
        return None
    normalized = value.translate(_VIN_TRANSLIT)
    normalized = normalized.upper().replace(" ", "").replace("-", "")
    return normalized or None


# Буквы российских госномеров и их латинские двойники (OCR часто путает раскладки)
_PLATE_LATIN_TO_CYR = str.maketrans("ABEKMHOPCTYX", "АВЕКМНОРСТУХ")
_PLATE_RE = re.compile(r"^[АВЕКМНОРСТУХ]\d{3}[АВЕКМНОРСТУХ]{2}\d{2,3}$")


def normalize_plate(value: Optional[str]) -> Optional[str]:
    """Госномер РФ в нормализованном виде (кириллица, без пробелов) или None, если формат не совпал.

    Нужен, чтобы серия и номер СТС («47 ОА 245663») не попадали в поле госномера.
    """
    if not value:
        return None
    candidate = re.sub(r"[\s\-]", "", value).upper().translate(_PLATE_LATIN_TO_CYR)
    return candidate if _PLATE_RE.match(candidate) else None


def _looks_like_vin(token: str) -> bool:
    if not re.fullmatch(r"[A-HJ-NPR-Z0-9]{17}", token):
        return False
    return any(c.isalpha() for c in token) and any(c.isdigit() for c in token)


def is_valid_vin(value: Optional[str]) -> bool:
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


def detect_page_side(lines: List[str]) -> str:
    """Сторона СТС по тексту одного файла: 'front' (есть заголовок «Свидетельство о регистрации»),
    'back' (заголовка нет, но есть блок владельца/отметок) или 'unknown'."""
    text = _normalize_key(" ".join(lines))
    if "СВИДЕТЕЛЬСТВООРЕГИСТРАЦИИ" in text:
        return "front"
    if any(marker in text for marker in ("СОБСТВЕННИК", "ОСОБЫЕОТМЕТКИ", "ВЛАДЕЛЕЦ")):
        return "back"
    return "unknown"


# ---------------------------------------------------------------------------
# Быстрый детерминированный парсер выписок ЭПТС (fast-path, без LLM)
# ---------------------------------------------------------------------------
def _normalize_key(s: str) -> str:
    return re.sub(r"[^A-ZА-Я0-9]", "", str(s).upper().replace("Ё", "Е"))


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
    "statement_number": ["НОМЕРВЫПИСКИ"],
    "issue_date": ["ДАТАОФОРМЛЕНИЯ"],
    "statement_date": ["ДАТАИВРЕМЯФОРМИРОВАНИЯ"],
}

_INT_FIELDS = {"manufacture_year", "max_mass", "engine_volume_cm3"}
_FLOAT_FIELDS = {"power_kw"}


def _match_label(token: str) -> Optional[str]:
    """Возвращает имя поля, если токен является подписью (label) в ЭПТС."""
    # нумерация строк в выписке («12. Цвет», «3) Марка») не должна мешать распознаванию подписи
    norm = _normalize_key(re.sub(r"^\s*\d{1,2}(?:\.\d+)*\s*[.)]\s*|^\s*\d{1,2}\s+(?=[A-Za-zА-Яа-я])", "", token))
    if not norm:
        return None
    for field, keys in _EPTS_LABELS.items():
        for key in keys:
            if norm == key or norm.startswith(key):
                return field
    return None


def is_epts_label(token: str) -> bool:
    """Является ли текст подписью поля ЭПТС (используется движками OCR при сборке строк)."""
    return _match_label(token) is not None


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


def _header_statement_number(grouped_lines: List[str]) -> Optional[str]:
    """Номер выписки в шапке документа печатается как «№ 164301000121588» без подписи «Номер выписки»."""
    for line in grouped_lines[:8]:
        m = re.match(r"^\s*[№NН#]\s*[:.\-]?\s*(\d{8,})\b", line)
        if m:
            return m.group(1)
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
    if not data.get("statement_number"):
        data["statement_number"] = _header_statement_number(grouped_lines)
    return EPTSSchema(**data).model_dump()


# ---------------------------------------------------------------------------
# Оценка уверенности
# ---------------------------------------------------------------------------
def compute_confidence_score(ocr_lines: List[Dict[str, Any]], fields: Dict[str, Any]) -> float:
    """
    Оценка уверенности итогового извлечения: 50% — средний confidence OCR,
    50% — доля заполненных значимых полей + валидность VIN.
    Если движок не даёт оценок (vision-OCR: confidence=None), считается только вторая часть.
    """
    vin_ok = 1.0 if is_valid_vin(fields.get("vin")) else 0.0
    significant = [k for k in fields if k != "document_type"]
    filled = sum(1 for k in significant if fields.get(k) not in (None, "", []))
    ratio = (vin_ok + (filled / len(significant) if significant else 0.0)) / 2.0
    scores = [l["confidence"] for l in ocr_lines if l.get("confidence") is not None]
    if scores:
        score = 0.5 * (sum(scores) / len(scores)) + 0.5 * ratio
    else:
        score = ratio if ocr_lines else 0.0
    return round(min(max(score, 0.0), 1.0), 3)


# ---------------------------------------------------------------------------
# Извлечение
# ---------------------------------------------------------------------------
DOCUMENT_SCHEMAS = {"ПТС": PTSSchema, "СТС": STSSchema, "ЭПТС": EPTSSchema}


MAX_TEXT_LEN = 150
_NUMERIC_FIELDS = ("manufacture_year", "max_mass", "unladen_mass", "engine_volume_cm3", "power_kw", "power_hp")
_PLACEHOLDERS = {"null", "none", "", "-", "—", "не указано", "не указан", "не указана", "нет", "отсутствует"}


def build_llm_schema(schema_cls) -> Dict[str, Any]:
    """JSON-схема для structured output.

    Все поля обязательны: иначе небольшая модель пропускает ключи (на скане СТС заполнялось 7 полей из 26).
    Длина строк ограничена: иначе модель может зациклиться в одной строке и выдавать мусор до лимита токенов.
    """
    schema = schema_cls.model_json_schema()
    properties = schema["properties"]
    for prop in properties.values():
        for option in prop.get("anyOf", [prop]):
            if option.get("type") == "string":
                option["maxLength"] = MAX_TEXT_LEN
            elif option.get("type") == "array":
                option["maxItems"] = 10
                if isinstance(option.get("items"), dict) and option["items"].get("type") == "string":
                    option["items"]["maxLength"] = MAX_TEXT_LEN
    schema["required"] = list(properties)
    return schema


def ground_numbers(data: Dict[str, Any], text: str) -> Dict[str, Any]:
    """Обнуляет числа, которых нет в OCR-тексте: модель может «додумать» значение, а оператор не заметит."""
    tokens = set(re.findall(r"\d+", text))
    for name in _NUMERIC_FIELDS:
        value = data.get(name)
        if value is None:
            continue
        if str(int(value)) not in tokens:
            logger.warning(f"Поле {name}={value} отсутствует в OCR-тексте и сброшено.")
            data[name] = None
    return data


class FieldExtractor:
    """Извлекает поля: ЭПТС — детерминированным парсером, ПТС/СТС — через LLM по JSON-схеме.

    Ошибки не маскируются: если LLM недоступна или вернула мусор, поднимается ExtractionError.
    """

    def __init__(self, llm=None):
        self.llm = llm  # экземпляр core.llm.OllamaLLM (нужен только для ПТС и СТС)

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
            "2. Если поля нет на скане или значение не читается — строго ставь null "
            "(не пиши «не указано», «нет» и т.п.). Ничего не выдумывай и не вычисляй.\n"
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
        *,
        document_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        context = grouped_lines if grouped_lines is not None else [l.get("text", "") for l in ocr_lines]
        if document_type is not None and document_type not in DOCUMENT_SCHEMAS:
            raise ValueError(f"Неизвестный тип документа: {document_type}")
        doc_type = document_type or detect_document_type(context)

        if doc_type == "ЭПТС":
            data = parse_epts_fastpath(context)
            logger.info("ЭПТС извлечена детерминированным парсером (без LLM).")
        else:
            if self.llm is None:
                raise ExtractionError("Для извлечения полей ПТС и СТС не настроена языковая модель.")
            raw_text = "\n".join(context)
            data = self._extract_with_llm(raw_text, DOCUMENT_SCHEMAS[doc_type], doc_type)

        data["document_type"] = doc_type
        return self._postprocess(data, context)

    def _postprocess(self, data: Dict[str, Any], context: List[str]) -> Dict[str, Any]:
        """Детерминированный fallback VIN из OCR + очистка chassis_number."""
        if not is_valid_vin(data.get("vin")):
            recovered = find_vin_in_lines(context)
            if recovered:
                data["vin"] = recovered
                logger.info("VIN восстановлен из OCR.")
        if data.get("vin") and data.get("chassis_number") == data.get("vin"):
            data["chassis_number"] = None
        if data.get("plate_number"):
            plate = normalize_plate(data["plate_number"])
            if plate is None:
                logger.warning(f"Госномер {data['plate_number']!r} не похож на российский номер и сброшен.")
            data["plate_number"] = plate
        return data

    def _extract_with_llm(self, raw_text: str, schema_cls, doc_type: str) -> Dict[str, Any]:
        prompt = f"Распознанный текст документа:\n{raw_text}\n\nИзвлеки структурированные данные:"
        try:
            parsed = self.llm.chat_json(
                system=self._system_prompt(doc_type),
                user=prompt,
                schema=build_llm_schema(schema_cls),
            )
        except LLMError as e:
            raise ExtractionError(f"Не удалось извлечь поля через языковую модель: {e}") from e
        # LLM иногда отдаёт строки "null"/"None" вместо пустых значений
        parsed = {
            k: (None if isinstance(v, str) and v.strip().lower() in _PLACEHOLDERS else v)
            for k, v in parsed.items()
        }
        try:
            data = schema_cls(**parsed).model_dump()
        except ValidationError as e:
            raise ExtractionError(f"Ответ модели не соответствует схеме {doc_type}: {e.errors()[0]['msg']}") from e
        return ground_numbers(data, raw_text)
