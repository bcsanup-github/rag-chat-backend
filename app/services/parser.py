from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePath

from pypdf import PdfReader


class ParseError(Exception):
    """Base class. The router maps subclasses to 4xx responses."""


class UnsupportedFileTypeError(ParseError):
    pass


class EmptyDocumentError(ParseError):
    pass


class CorruptDocumentError(ParseError):
    pass


@dataclass(frozen=True)
class Page:
    page_number: int  
    text: str


def parse_document(filename: str, data: bytes) -> list[Page]:
    suffix = PurePath(filename).suffix.lower()
    if suffix == ".pdf":
        pages = _parse_pdf(data)
    elif suffix == ".txt":
        pages = _parse_txt(data)
    else:
        raise UnsupportedFileTypeError(f"Unsupported file type '{suffix}'. Use .pdf or .txt.")
    if not pages:
        raise EmptyDocumentError(
            "No extractable text found. Scanned/image-only PDFs are not supported (no OCR)."
        )
    return pages


def _parse_txt(data: bytes) -> list[Page]:
    try:
        text = data.decode("utf-8-sig").strip()  
    except UnicodeDecodeError as exc:
        raise CorruptDocumentError("Text file is not valid UTF-8.") from exc
    return [Page(page_number=1, text=text)] if text else []


def _parse_pdf(data: bytes) -> list[Page]:
    if b"%PDF-" not in data[:1024]:
        raise CorruptDocumentError("File does not look like a PDF.")
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise CorruptDocumentError("Encrypted PDFs are not supported.")
        pages: list[Page] = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(Page(page_number=number, text=text))
        return pages
    except ParseError:
        raise
    except Exception as exc:  
        raise CorruptDocumentError("Could not read PDF.") from exc