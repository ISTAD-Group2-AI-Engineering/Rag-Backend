"""Step 1: Validate PDF bytes and extract slide/document pages with PyMuPDF + optional OCR fallback."""
from __future__ import annotations

import io
import logging
import re

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]

from app.core.models import Page

logger = logging.getLogger("rag_backend.pdf_loader")

PDF_MAGIC = b"%PDF-"
MIN_TEXT_CHARS_BEFORE_OCR = 20


class PDFExtractionError(ValueError):
    """Raised when an uploaded file is not a valid or readable PDF."""


def validate_pdf_bytes(pdf_bytes: bytes) -> None:
    if not pdf_bytes or not pdf_bytes.startswith(PDF_MAGIC):
        raise PDFExtractionError("Uploaded file is not a valid PDF document.")


def _clean_page_text(raw: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
    cleaned: list[str] = []
    for line in lines:
        if line:
            cleaned.append(line)
        elif cleaned and cleaned[-1] != "":
            cleaned.append("")
    return "\n".join(cleaned).strip()


def _extract_layout_text(page) -> str:
    """Extract text preserving reading order for slide text boxes and multi-column layouts."""
    blocks = page.get_text("blocks", sort=True)
    text_parts: list[str] = []
    for block in blocks:
        # block tuple: (x0, y0, x1, y1, text, block_no, block_type); block_type == 0 is text
        if len(block) >= 7 and block[6] == 0:
            piece = str(block[4]).strip()
            if piece:
                text_parts.append(piece)
    combined = "\n\n".join(text_parts)
    if not combined.strip():
        combined = page.get_text("text")
    return _clean_page_text(combined)


def _ocr_page(page) -> str:
    """Fallback OCR for image-based/scanned slides (English + Khmer when tesseract is installed)."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""

    try:
        pix = page.get_pixmap(dpi=200, alpha=False)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        try:
            text = pytesseract.image_to_string(img, lang="eng+khm")
        except Exception:
            text = pytesseract.image_to_string(img, lang="eng")
        return _clean_page_text(text)
    except Exception as exc:
        logger.debug("OCR fallback skipped on page: %s", exc)
        return ""


def is_slide_pdf(pdf_bytes: bytes) -> bool:
    """Detect whether a PDF is a landscape presentation / slide deck."""
    validate_pdf_bytes(pdf_bytes)
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
            if len(document) == 0:
                return False
            sample_count = min(len(document), 5)
            landscape = sum(
                1
                for idx in range(sample_count)
                if document[idx].rect.width > document[idx].rect.height * 1.05
            )
            return landscape >= (sample_count + 1) // 2
    except Exception:
        return False


def render_page_png(pdf_bytes: bytes, page_number: int, dpi: int = 150) -> bytes:
    """Render a 1-based PDF page/slide as PNG bytes for visual preview."""
    validate_pdf_bytes(pdf_bytes)
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
            if page_number < 1 or page_number > len(document):
                raise IndexError("Page number out of range.")
            page = document[page_number - 1]
            # Clamp scale so large slide canvases stay crisp and fast
            zoom = min(max(dpi, 72), 220) / 72.0
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            return pix.tobytes("png")
    except IndexError:
        raise
    except Exception as exc:
        raise PDFExtractionError("Unable to render PDF page image.") from exc


def extract_pages(filename: str, pdf_bytes: bytes, enable_ocr: bool = True) -> list[Page]:
    """Return one Page per non-empty PDF page/slide, using block-sorted text + OCR fallback."""
    validate_pdf_bytes(pdf_bytes)
    pages: list[Page] = []
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
            for number, page in enumerate(document, start=1):
                text = _extract_layout_text(page)
                # Run OCR fallback when a slide has little/no text layer (image/scanned slide)
                if enable_ocr and len(text) < MIN_TEXT_CHARS_BEFORE_OCR:
                    ocr_text = _ocr_page(page)
                    if len(ocr_text) > len(text):
                        text = ocr_text
                if text:
                    pages.append(Page(source=filename, page=number, text=text))
    except Exception as exc:
        raise PDFExtractionError("Unable to parse the PDF file.") from exc
    return pages
