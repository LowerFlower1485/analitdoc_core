"""OCR-движок на базе PaddleOCR 3.x (onnxruntime).

Предобработка: ресайз, подавление синего канала (печати и штампы), CLAHE.
Группировка OCR-блоков в строки по Y-координатам сохраняет табличную структуру «метка | значение».

Ошибки не подменяются заглушками: если OCR недоступен или упал, поднимается OCRError/OCRUnavailableError.
"""
import logging
import os
from typing import Any, Dict, List, Optional

from .errors import OCRError, OCRUnavailableError

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

try:
    from paddleocr import PaddleOCR
except ImportError:  # pragma: no cover
    PaddleOCR = None

logger = logging.getLogger("OCREngine")

DEFAULT_DET = "PP-OCRv5_mobile_det"
DEFAULT_REC = "eslav_PP-OCRv5_mobile_rec"
SERVER_DET = "PP-OCRv5_server_det"

# Разделение скана с двумя сторонами/копиями рядом (одна фотография, два документа слева и справа).
MIN_ASPECT_FOR_TWO_PAGES = 1.3   # у фото двух документов рядом ширина заметно больше высоты
WHITE_GAP_BRIGHTNESS = 240       # столбец считается белым фоном, если почти вся его высота светлее
MIN_GAP_FRACTION = 0.008         # минимальная ширина белой полосы (доля ширины кадра), но не меньше 8 px
MIN_SIDE_CONTENT_FRACTION = 0.3  # слева и справа от полосы должно быть по ≥30% ширины кадра с содержимым


class OCREngine:
    def __init__(
        self,
        det_model: str = "mobile",  # "mobile" (быстро) или "server" (точно)
        max_side: int = 1800,
        blue_suppression: float = 0.6,
    ):
        if PaddleOCR is None:
            raise OCRUnavailableError("PaddleOCR не установлен.")
        self.max_side = max_side
        self.blue_suppression = blue_suppression
        self.det_name = SERVER_DET if det_model == "server" else DEFAULT_DET
        self.ocr = self._init_ocr()

    def _init_ocr(self):
        base = dict(
            text_detection_model_name=self.det_name,
            text_recognition_model_name=DEFAULT_REC,
            use_textline_orientation=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
        )
        try:
            return PaddleOCR(engine="onnxruntime", **base)
        except Exception as e:
            logger.warning(f"PaddleOCR (onnxruntime) не инициализирован: {e}. Пробую paddle engine.")
        try:
            return PaddleOCR(enable_mkldnn=False, **base)
        except Exception as e:
            raise OCRUnavailableError(f"Не удалось инициализировать PaddleOCR: {e}") from e

    # ------------------------------------------------------------- preprocess
    def _preprocess(self, img: Any) -> Any:
        h, w = img.shape[:2]
        long_side = max(h, w)
        if long_side > self.max_side:
            scale = self.max_side / long_side
            img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                             interpolation=cv2.INTER_AREA)

        b, g, r = cv2.split(img)
        b = cv2.multiply(b, self.blue_suppression)
        img = cv2.merge([b, g, r])

        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, bb = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l, a, bb]), cv2.COLOR_LAB2BGR)

    # ------------------------------------------------------------ page split
    @staticmethod
    def find_page_gap(img: Any) -> Optional[int]:
        """x-координата разреза, если на фото два документа рядом, разделённые белой полосой; иначе None.

        Осторожная эвристика: нужны альбомная ориентация, белая полоса в центральной трети
        на всю высоту кадра и содержимое по обе стороны от неё. Одиночные документы не режутся.
        """
        h, w = img.shape[:2]
        if w / h < MIN_ASPECT_FOR_TWO_PAGES:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        darkest = np.percentile(gray, 5, axis=0)  # яркость «тёмной части» каждого столбца
        lo, hi = int(w * 0.35), int(w * 0.65)
        best, start = (0, 0), None
        for x in range(lo, hi + 1):
            white = x < hi and darkest[x] > WHITE_GAP_BRIGHTNESS
            if white and start is None:
                start = x
            elif not white and start is not None:
                if x - start > best[1] - best[0]:
                    best = (start, x)
                start = None
        if best[1] - best[0] < max(8, MIN_GAP_FRACTION * w):
            return None
        content = darkest <= WHITE_GAP_BRIGHTNESS
        if content[:best[0]].sum() < MIN_SIDE_CONTENT_FRACTION * w or content[best[1]:].sum() < MIN_SIDE_CONTENT_FRACTION * w:
            return None
        return (best[0] + best[1]) // 2

    # --------------------------------------------------------------- extract
    def extract_lines(self, image_path: str) -> List[Dict[str, Any]]:
        """Возвращает [{"text", "confidence", "bounding_box": [x1, y1, x2, y2], "page": 0}, ...].

        Если на фото два документа рядом, каждый распознаётся отдельно (page 0 — левый, 1 — правый),
        координаты блоков — внутри своей страницы.
        """
        img = cv2.imread(image_path)
        if img is None:
            raise OCRError("Файл не читается как изображение.")
        cut = self.find_page_gap(img)
        pages = [img] if cut is None else [img[:, :cut], img[:, cut:]]
        lines: List[Dict[str, Any]] = []
        for number, page_img in enumerate(pages):
            for line in self._recognize(page_img):
                line["page"] = number
                lines.append(line)
        return lines

    def _recognize(self, img: Any) -> List[Dict[str, Any]]:
        try:
            pred = self.ocr.predict(input=self._preprocess(img))
        except Exception as e:
            raise OCRError(f"PaddleOCR завершился с ошибкой: {e}") from e
        if not pred:
            return []

        page = pred[0]
        texts = page.get("rec_texts")
        if texts is None:
            return []
        scores = page.get("rec_scores")
        boxes = page.get("rec_boxes", None)
        polys = page.get("rec_polys")

        results = []
        for i, text in enumerate(texts):
            conf = float(scores[i]) if scores is not None and i < len(scores) else 0.0
            results.append({
                "text": str(text).strip(),
                "confidence": round(conf, 3),
                "bounding_box": self._to_bbox(boxes, polys, i),
            })
        return results

    @staticmethod
    def _to_bbox(boxes, polys, idx) -> List[int]:
        if boxes is not None:
            try:
                row = boxes[idx]
                if len(row) == 4:
                    return [int(float(v)) for v in row]
            except (IndexError, TypeError):
                pass
        if polys is not None and idx < len(polys):
            poly = polys[idx]
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
        return [0, 0, 0, 0]

    # --------------------------------------------------------------- grouping
    @staticmethod
    def group_lines(lines: List[Dict[str, Any]], y_tolerance: Optional[float] = None) -> List[str]:
        """Группирует OCR-блоки по строкам по Y; внутри строки — слева направо, через ' | '.

        Порог по умолчанию — 60% медианной высоты блока.
        """
        if not lines:
            return []

        pages = sorted({l.get("page", 0) for l in lines})
        if len(pages) > 1:  # строки разных страниц не должны склеиваться по Y
            return [row for page in pages
                    for row in OCREngine.group_lines([l for l in lines if l.get("page", 0) == page], y_tolerance)]

        ordered = sorted(lines, key=lambda l: l["bounding_box"][1])
        if y_tolerance is None:
            heights = [l["bounding_box"][3] - l["bounding_box"][1] for l in ordered]
            heights = [h for h in heights if h > 0]
            med = sorted(heights)[len(heights) // 2] if heights else 20
            y_tolerance = max(med * 0.6, 4.0)

        rows: List[List[Dict[str, Any]]] = []
        for line in ordered:
            cy = (line["bounding_box"][1] + line["bounding_box"][3]) / 2.0
            for row in rows:
                row_cys = [(l["bounding_box"][1] + l["bounding_box"][3]) / 2.0 for l in row]
                if abs(cy - sum(row_cys) / len(row_cys)) <= y_tolerance:
                    row.append(line)
                    break
            else:
                rows.append([line])

        grouped: List[str] = []
        for row in sorted(rows, key=lambda r: min(l["bounding_box"][1] for l in r)):
            row.sort(key=lambda l: l["bounding_box"][0])
            text = " | ".join(l["text"].strip() for l in row if l["text"].strip())
            if text:
                grouped.append(text)
        return grouped
