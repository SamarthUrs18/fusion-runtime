"""Sarvam's speech APIs, for Indian languages and Indian English."""
from typing import Optional

from fusion_runtime_core.runtimes.hosted import base_language


def language_code(language: Optional[str], odia: str) -> Optional[str]:
    """Sarvam's code for a language: "hi" → "hi-IN". Its two APIs write Odia differently (`odia`)."""
    base = base_language(language)
    if base is None or base == "auto":
        return None
    return odia if base in ("or", "od") else f"{base}-IN"
