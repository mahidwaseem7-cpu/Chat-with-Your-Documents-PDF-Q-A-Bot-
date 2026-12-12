"""Gemini answer generation (Phase 9)."""
import os

from google import genai
from google.genai import errors, types

from utils.config import require

DEFAULT_MODEL = "gemini-3.5-flash-lite"  # .env mein GEMINI_MODEL se badal sakte hain


def generate(system: str, prompt: str) -> str:
    model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
    client = genai.Client(api_key=require("GOOGLE_API_KEY"))
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system),
        )
    except errors.APIError as error:
        if error.code == 429:
            raise ValueError("Gemini quota/rate limit khatam. Thori der baad try karein.")
        if error.code == 503:
            raise ValueError("Gemini abhi busy hai. Dobara try karein.")
        raise ValueError(f"Gemini API error {error.code}. API key aur settings check karein.")
    except Exception as error:
        raise ValueError(f"Gemini se connect nahi ho saka: {type(error).__name__}")

    if not response.text:
        raise ValueError("Gemini ne khali jawab diya. Dobara try karein.")
    return response.text.strip()
