"""Settings .env file se load hoti hain."""
import os
from pathlib import Path

from dotenv import load_dotenv

# utf-8-sig: Windows Notepad ka BOM bhi handle ho jata hai
load_dotenv(Path(__file__).resolve().parent.parent / ".env", encoding="utf-8-sig")

EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMENSIONS = 768   # Pinecone index bhi isi size ka banega


def require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"{name} .env file mein set nahi hai.")
    return value
