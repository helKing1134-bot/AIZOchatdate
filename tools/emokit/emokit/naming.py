"""파일·폴더 이름 다듬기 (Windows 에서도 안전한 이름으로)."""

from __future__ import annotations

import re
import unicodedata

_FORBIDDEN = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
MAX_COMPONENT = 80


def sanitize_component(name: str, fallback: str = "_") -> str:
    """폴더명이나 파일명(확장자 제외) 한 토막을 안전하게 바꾼다."""
    text = unicodedata.normalize("NFC", str(name)).strip()
    text = _FORBIDDEN.sub("_", text)
    text = text.rstrip(". ")
    text = re.sub(r"\s+", " ", text)
    if not text:
        return fallback
    if text.split(".")[0].upper() in _RESERVED:
        text = "_" + text
    if len(text) > MAX_COMPONENT:
        text = text[:MAX_COMPONENT].rstrip(". ")
    return text or fallback


def normalize_label(name: str) -> str:
    """표정 이름 정리. 파일명으로 쓰이므로 같은 규칙을 적용한다."""
    return sanitize_component(name, fallback="")


def normalize_ext(suffix: str) -> str:
    ext = suffix.lower().lstrip(".")
    return "jpg" if ext == "jpeg" else ext


def variant_filename(label: str, variant: int, ext: str) -> str:
    """variant 0 → 웃음.png, 1 → 웃음_2.png, 2 → 웃음_3.png"""
    stem = sanitize_component(label)
    if variant > 0:
        stem = f"{stem}_{variant + 1}"
    return f"{stem}.{ext}"
