"""PDF validation (Phase 3) aur Text extraction (Phase 4)."""
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import DependencyError

MAX_SIZE_MB = 10
MAX_PAGES = 100


def validate_pdf(file_name: str, data: bytes) -> int:
    """Valid PDF par page count return karta hai, warna ValueError."""
    if not file_name.lower().endswith(".pdf"):
        raise ValueError("Sirf PDF file upload karein.")
    if not data:
        raise ValueError("File khali hai.")
    if len(data) > MAX_SIZE_MB * 1024 * 1024:
        raise ValueError(f"File {MAX_SIZE_MB} MB se bari hai.")
    if b"%PDF-" not in data[:1024]:
        raise ValueError("Ye asli PDF file nahi hai.")

    protected = "PDF password-protected ya encrypted hai."
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise ValueError(protected)
        page_count = len(reader.pages)
    except DependencyError:
        raise ValueError(protected)
    except ValueError:
        raise
    except Exception:
        raise ValueError("PDF kharab (corrupted) hai ya parhi nahi ja sakti.")

    if page_count == 0:
        raise ValueError("PDF mein koi page nahi hai.")
    if page_count > MAX_PAGES:
        raise ValueError(f"PDF mein {MAX_PAGES} se zyada pages hain.")
    return page_count


def extract_pages(data: bytes) -> list[dict]:
    """Har text wale page ke liye {"page": number, "text": ...} (page 1 se shuru)."""
    pages = []
    try:
        for number, page in enumerate(PdfReader(BytesIO(data)).pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append({"page": number, "text": text})
    except Exception:
        raise ValueError("PDF se text nikalne mein masla aaya.")

    if not pages:
        raise ValueError("Koi text nahi mila. Ye shayad scanned (image wali) PDF hai.")
    return pages
