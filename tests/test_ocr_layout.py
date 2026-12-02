import unittest

import numpy as np

from core import OCREngine


def page(width=500, height=700, shade=150):
    """Серый «документ» на белом фоне с тёмными вкраплениями, как текст."""
    img = np.full((height, width, 3), shade, dtype=np.uint8)
    img[::20, :] = 40
    return img


def canvas(pages, gap, margin=10, height=700):
    parts = [np.full((height, margin, 3), 255, np.uint8)]
    for i, p in enumerate(pages):
        parts.append(p)
        parts.append(np.full((height, gap if i < len(pages) - 1 else margin, 3), 255, np.uint8))
    return np.hstack(parts)


class PageSplitTest(unittest.TestCase):
    def test_two_documents_side_by_side_are_split_at_the_gap(self):
        img = canvas([page(), page()], gap=30)
        cut = OCREngine.find_page_gap(img)
        self.assertIsNotNone(cut)
        self.assertTrue(500 < cut < 560)  # посередине белой полосы между документами

    def test_narrow_gap_is_still_found(self):
        self.assertIsNotNone(OCREngine.find_page_gap(canvas([page(), page()], gap=17)))

    def test_single_landscape_document_is_not_split(self):
        self.assertIsNone(OCREngine.find_page_gap(canvas([page(width=900, height=600)], gap=0, height=600)))

    def test_portrait_document_is_not_split(self):
        self.assertIsNone(OCREngine.find_page_gap(canvas([page(width=500, height=700)], gap=0)))

    def test_white_area_with_content_on_one_side_only_is_not_split(self):
        img = canvas([page(width=300), np.full((700, 500, 3), 255, np.uint8)], gap=10)
        self.assertIsNone(OCREngine.find_page_gap(img))


class GroupLinesTest(unittest.TestCase):
    def test_rows_of_different_pages_are_not_merged(self):
        lines = [
            {"text": "Марка", "bounding_box": [0, 10, 50, 30], "page": 0},
            {"text": "Mercedes", "bounding_box": [60, 10, 140, 30], "page": 0},
            {"text": "Собственник", "bounding_box": [0, 10, 90, 30], "page": 1},
        ]
        self.assertEqual(OCREngine.group_lines(lines), ["Марка | Mercedes", "Собственник"])

    def test_lines_without_page_are_one_page(self):
        lines = [{"text": "A", "bounding_box": [0, 0, 10, 10]}, {"text": "B", "bounding_box": [20, 0, 30, 10]}]
        self.assertEqual(OCREngine.group_lines(lines), ["A | B"])


if __name__ == "__main__":
    unittest.main()
