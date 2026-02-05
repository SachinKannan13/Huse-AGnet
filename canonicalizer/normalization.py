from __future__ import annotations

import re
import unicodedata

_MULTI_SPACE = re.compile(r"\s+")
_STRIP_PUNCT = re.compile(r"[^\w\s-]+", re.UNICODE)


def normalize_keyword(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    normalized = normalized.strip().lower()
    normalized = _STRIP_PUNCT.sub(" ", normalized)
    normalized = _MULTI_SPACE.sub(" ", normalized)
    return normalized.strip()
