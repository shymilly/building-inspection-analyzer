"""Shared PDF reading with per-page OCR and explicit extraction failures."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Callable, Optional

import pymupdf
import pypdf


class PDFExtractionError(RuntimeError):
    """The report could not be read completely enough to analyse."""


EXTRACTION_VERSION = "pages-ocr-v1"
CACHE_DIR = Path(__file__).resolve().parent / "llm_cache/pdf_text"


def find_tesseract() -> Optional[str]:
    configured = os.getenv("TESSERACT_CMD")
    candidates = [configured] if configured else []
    candidates.extend([
        shutil.which("tesseract"),
        str(Path(os.getenv("ProgramFiles", r"C:\Program Files")) / "Tesseract-OCR/tesseract.exe"),
        str(Path(os.getenv("LOCALAPPDATA", "")) / "Programs/Tesseract-OCR/tesseract.exe"),
    ])
    return next((str(Path(p)) for p in candidates if p and Path(p).is_file()), None)


def _ocr_config():
    command = find_tesseract()
    if command is None:
        raise PDFExtractionError(
            "В PDF есть сканированные страницы. Установите Tesseract OCR "
            "с русским языком или задайте TESSERACT_CMD."
        )
    data_dir = os.getenv("TESSDATA_DIR")
    local_data = Path(__file__).resolve().parent / "tools/tessdata"
    if not data_dir and (local_data / "rus.traineddata").is_file():
        data_dir = str(local_data)
    data_args = ["--tessdata-dir", data_dir] if data_dir else []
    try:
        response = subprocess.run(
            [command, "--list-langs", *data_args],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=15, check=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        languages = response.stdout.splitlines()
    except Exception as exc:
        raise PDFExtractionError(f"Не удалось запустить Tesseract: {exc}") from exc
    if "rus" not in languages:
        raise PDFExtractionError("В Tesseract отсутствует русский язык rus.traineddata.")
    return [command], data_args


def _recognize(pixmap, settings) -> str:
    command, data_args = settings
    image_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as file:
            image_path = Path(file.name)
        pixmap.save(image_path)
        environment = dict(os.environ, OMP_THREAD_LIMIT="1")
        for attempt in range(3):
            response = subprocess.run(
                [*command, str(image_path), "stdout", "-l", "rus", *data_args],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=120, env=environment,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            # The Windows runtime can fail while starting a native process.
            # Retry this crash only, not missing languages or other OCR errors.
            if response.returncode not in {-1073741819, 3221225477}:
                break
        if response.returncode:
            raise PDFExtractionError(
                response.stderr.strip() or f"Ошибка Tesseract (код {response.returncode})"
            )
        return response.stdout
    finally:
        if image_path is not None:
            image_path.unlink(missing_ok=True)


def _needs_ocr(page, text: str) -> bool:
    images = page.get_image_info()
    if not images:
        return False
    letters = len(re.findall(r"[^\W\d_]", text, re.UNICODE))
    page_area = max(page.rect.get_area(), 1)
    largest_image = max(
        ((pymupdf.Rect(image["bbox"]) & page.rect).get_area() / page_area for image in images),
        default=0,
    )
    # Header/footer text must not hide a scanned body. A small logo does not
    # require OCR on otherwise readable pages.
    return letters < 40 or (largest_image >= 0.6 and letters < 400)


def extract_pdf(
    pdf_path: str,
    progress: Optional[Callable[[int, int], None]] = None,
) -> dict:
    """Read every page; cache only successful, complete extraction by content."""
    path = Path(pdf_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    settings = {
        "version": EXTRACTION_VERSION,
        "pdf": digest,
        "tesseract": find_tesseract(),
        "tessdata": os.getenv("TESSDATA_DIR"),
    }
    cache_key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    cache_dir = CACHE_DIR
    cache_path = cache_dir / (cache_key + ".json")
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and cached.get("complete") and cached.get("source_sha256") == digest:
            return cached
    except (OSError, ValueError):
        pass

    try:
        document = pymupdf.open(path)
    except Exception as exc:
        raise PDFExtractionError(f"Не удалось открыть PDF: {exc}") from exc

    pages = []
    fallback_reader = None
    ocr_settings = None
    with document:
        if document.needs_pass:
            raise PDFExtractionError("PDF требует пароль для открытия.")
        for number, page in enumerate(document, 1):
            try:
                text = page.get_text("text") or ""
                method = "pymupdf"
            except Exception as exc:
                try:
                    if fallback_reader is None:
                        fallback_reader = pypdf.PdfReader(path)
                    text = fallback_reader.pages[number - 1].extract_text() or ""
                    method = "pypdf"
                except Exception as fallback_exc:
                    raise PDFExtractionError(
                        f"Не прочитана страница {number}: {fallback_exc}"
                    ) from exc

            if _needs_ocr(page, text):
                if ocr_settings is None:
                    ocr_settings = _ocr_config()
                pixmap = page.get_pixmap(dpi=250, colorspace=pymupdf.csRGB, alpha=False)
                try:
                    recognized = _recognize(pixmap, ocr_settings)
                except Exception as exc:
                    raise PDFExtractionError(
                        f"Не удалось распознать страницу {number}: {exc}"
                    ) from exc
                if len(recognized.strip()) > len(text.strip()):
                    text = recognized
                method = "ocr"
            pages.append({"pdf_page": number, "text": text, "method": method})
            if progress:
                progress(number, len(document))

    full_text = "\n\n".join(page["text"] for page in pages)
    if len(re.findall(r"[^\W\d_]", full_text, re.UNICODE)) < 100:
        raise PDFExtractionError("Из PDF не получен содержательный текст. Анализ не выполнен.")
    result = {
        "version": EXTRACTION_VERSION,
        "source_sha256": digest,
        "complete": True,
        "total_pages": len(pages),
        "ocr_pages": [p["pdf_page"] for p in pages if p["method"] == "ocr"],
        "pages": pages,
        "full_text": full_text,
    }
    # Atomic cache writes; a cache failure must not discard a readable report.
    temporary_path = None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache_dir, delete=False) as file:
            temporary_path = Path(file.name)
            json.dump(result, file, ensure_ascii=False)
        temporary_path.replace(cache_path)
    except OSError:
        pass
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return result
