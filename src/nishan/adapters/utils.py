from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

TARGET_SIZE = 896

_PHI_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?im)^(\s*(?:patient(?:\s+name)?|subject(?:\s+name|\s+id)?|"
            r"name|mrn|dob|date\s+of\s+birth|clinician|physician|operator|"
            r"experimenter|hospital|institution)\s*[:=]\s*).*$"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\d)"),
        "[REDACTED_PHONE]",
    ),
    (
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_ID]",
    ),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_path(path: Path) -> str:
    if path.is_file():
        return sha256_file(path)
    h = hashlib.sha256()
    for p in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(p.name.encode("utf-8"))
        h.update(sha256_file(p).encode("ascii"))
    return h.hexdigest()


def norm_window(arr: np.ndarray, low: float, high: float) -> np.ndarray:
    clipped = np.clip(arr.astype(np.float32), low, high)
    scaled = (clipped - low) / max(high - low, 1e-6)
    return (scaled * 255.0).round().astype(np.uint8)


def save_letterbox_png(rgb: np.ndarray, out_path: Path, size: int = TARGET_SIZE) -> str:
    img = Image.fromarray(rgb, mode="RGB")
    if img.size != (size, size):
        img = ImageOps.pad(
            img,
            (size, size),
            method=Image.Resampling.BICUBIC,
            color=(0, 0, 0),
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return sha256_file(out_path)


def scrub_text_phi(text: str) -> str:
    """Deterministically redact common labeled PHI fields, emails, phones, and IDs."""
    cleaned = text
    for pattern, repl in _PHI_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned