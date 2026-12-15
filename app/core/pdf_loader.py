"""Step 1: Validate PDF bytes and extract non-empty pages with PyMuPDF."""
from __future__ import annotations

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]

from app.core.models import Page

PDF_MAGIC = b"%PDF-"


class PDFExtractionError(ValueError):
    """Raised when an uploaded file is not a valid or readable PDF."""


def validate_pdf_bytes(pdf_bytes: bytes) -> None:
    if not pdf_bytes or not pdf_bytes.startswith(PDF_MAGIC):
        raise PDFExtractionError("Uploaded file is not a valid PDF document.")


def extract_pages(filename: str, pdf_bytes: bytes) -> list[Page]:
    """Return one Page per non-empty PDF page, keeping filename and 1-based page number."""
    validate_pdf_bytes(pdf_bytes)
    pages: list[Page] = []
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
            for number, page in enumerate(document, start=1):
                text = page.get_text("text").strip()
                if text:
                    pages.append(Page(source=filename, page=number, text=text))
    except Exception as exc:
        raise PDFExtractionError("Unable to parse the PDF file.") from exc
    return pages
