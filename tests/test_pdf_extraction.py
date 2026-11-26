"""Regression checks for mixed/scanned PDF reading and failed extraction."""

import ast
from collections import defaultdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pymupdf

import pdf_extraction as pdf
from database import Database


class PDFExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cache_patch = patch.object(pdf, 'CACHE_DIR', self.root / 'cache')
        self.cache_patch.start()
        self.addCleanup(self.cache_patch.stop)
        self.addCleanup(self.temp.cleanup)

    def make_pdf(self, scanned_page=None, count=1, encrypted=False):
        path = self.root / 'report.pdf'
        with pymupdf.open() as doc:
            for number in range(count):
                page = doc.new_page()
                if number == scanned_page:
                    image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
                    image.clear_with(255)
                    page.insert_image(page.rect, stream=image.tobytes('png'))
                    page.insert_text((50, 50), 'Scanned page header')
                else:
                    page.insert_text((50, 50), ('Readable building inspection and foundation condition.\n') * 5)
            if encrypted:
                doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_128, owner_pw='owner', user_pw='')
            else:
                doc.save(path)
        return path

    def test_native_pdf_does_not_require_tesseract(self):
        path = self.make_pdf()
        with patch.object(pdf, '_ocr_config', side_effect=AssertionError('OCR not expected')):
            result = pdf.extract_pdf(path)
        self.assertTrue(result['complete'])
        self.assertEqual(result['ocr_pages'], [])

    def test_aes_pdf_read_without_pypdf(self):
        path = self.make_pdf(encrypted=True)
        with patch.object(pdf.pypdf, 'PdfReader', side_effect=AssertionError('pypdf not needed')):
            result = pdf.extract_pdf(path)
        self.assertIn('foundation', result['full_text'])

    def test_mixed_pdf_ocr_beyond_page_30(self):
        path = self.make_pdf(scanned_page=31, count=32)
        with patch.object(pdf, '_ocr_config', return_value=('configured', [])), patch.object(
            pdf, '_recognize', return_value='Scanned foundation observations and concrete corrosion. ' * 5,
        ) as ocr:
            result = pdf.extract_pdf(path)
        self.assertEqual(result['ocr_pages'], [32])
        self.assertEqual(result['total_pages'], 32)
        self.assertIn('concrete corrosion', result['pages'][31]['text'])
        ocr.assert_called_once()

    def test_missing_ocr_does_not_report_success(self):
        path = self.make_pdf(scanned_page=0)
        with patch.object(pdf, 'find_tesseract', return_value=None):
            with self.assertRaises(pdf.PDFExtractionError):
                pdf.extract_pdf(path)
        self.assertFalse((self.root / 'cache').exists())

    def test_successful_cache_avoids_repeating_ocr(self):
        path = self.make_pdf(scanned_page=0)
        with patch.object(pdf, '_ocr_config', return_value=('configured', [])), patch.object(
            pdf, '_recognize', return_value='Recognized building inspection and foundation condition. ' * 5,
        ) as ocr:
            first = pdf.extract_pdf(path)
            second = pdf.extract_pdf(path)
        self.assertEqual(first, second)
        ocr.assert_called_once()

    def test_ocr_failure_is_not_cached_and_can_be_retried(self):
        path = self.make_pdf(scanned_page=0)
        with patch.object(pdf, '_ocr_config', return_value=('configured', [])), patch.object(
            pdf, '_recognize', side_effect=[RuntimeError('OCR failed'), 'Foundation inspection result. ' * 10],
        ):
            with self.assertRaises(pdf.PDFExtractionError):
                pdf.extract_pdf(path)
            result = pdf.extract_pdf(path)
        self.assertTrue(result['complete'])

    def test_blank_pdf_is_error(self):
        path = self.root / 'blank.pdf'
        with pymupdf.open() as doc:
            doc.new_page()
            doc.save(path)
        with self.assertRaises(pdf.PDFExtractionError):
            pdf.extract_pdf(path)

    def test_password_required_is_explicit_error(self):
        path = self.root / 'locked.pdf'
        with pymupdf.open() as doc:
            doc.new_page()
            doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_128, user_pw='secret', owner_pw='owner')
        with self.assertRaises(pdf.PDFExtractionError):
            pdf.extract_pdf(path)

    def test_empty_analysis_cannot_receive_health_100(self):
        # Load the pure priority function without loading ML models or Streamlit.
        tree = ast.parse(Path('main.py').read_text(encoding='utf-8-sig'))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'calculate_priority']
        namespace = {'defaultdict': defaultdict}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'priority', 'exec'), namespace)
        with self.assertRaises(ValueError):
            namespace['calculate_priority']({'has_collapse': False, 'sections': {}, 'all_constructs': []})

    def test_reanalysis_replaces_construct_rows(self):
        db = Database(str(self.root / 'reports.db'))
        key = '\u041a\u043e\u043d\u0441\u0442\u0440\u0443\u043a\u0446\u0438\u044f'
        record = {'hash': 'report-id', 'building_id': 'building', 'constructs': [{key: 'foundation'}]}
        db.save_report(record)
        record['constructs'] = [{key: 'wall'}]
        db.save_report(record)
        rows = db.load_report('report-id')['constructs']
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['name'], 'wall')


if __name__ == '__main__':
    unittest.main()
