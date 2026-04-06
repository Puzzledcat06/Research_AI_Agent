"""Shared utilities: logging, timing, and text cleaning."""

import re
import time
import logging
from contextlib import contextmanager

# ── Logging Setup ─────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(name)-18s │ %(message)s",
    datefmt="%H:%M:%S",
)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger with consistent formatting."""
    return logging.getLogger(name)


# ── Timer ─────────────────────────────────────────────────
@contextmanager
def timer(step_name: str, logger: logging.Logger | None = None):
    """Context manager that logs elapsed time for a pipeline step."""
    log = logger or get_logger("timer")
    log.info(f"⏳ Starting: {step_name}")
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    log.info(f"✅ Finished: {step_name} ({elapsed:.2f}s)")


# ── Text Cleaning ─────────────────────────────────────────
def clean_text(text: str) -> str:
    """Normalize whitespace and remove control characters."""
    # Remove control chars except newlines
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    # Collapse multiple whitespace/newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def truncate(text: str, max_length: int = 200) -> str:
    """Truncate text for logging purposes."""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."
