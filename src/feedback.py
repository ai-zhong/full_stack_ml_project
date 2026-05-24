"""User feedback persistence utilities.

Phase 5 implementation:
- validate feedback inputs
- timestamp entries
- append to local CSV storage
"""

from __future__ import annotations

import csv
from datetime import UTC, datetime
from pathlib import Path

FEEDBACK_DIR = Path("data")
FEEDBACK_FILE = FEEDBACK_DIR / "feedback_log.csv"
MIN_RATING = 1
MAX_RATING = 5
MAX_FEEDBACK_LENGTH = 2000


class FeedbackError(Exception):
    """Raised when feedback validation or persistence fails."""


def _validate_ticker(ticker: str) -> str:
    """Validate and normalize ticker input."""
    clean_ticker = (ticker or "").strip().upper()
    if not clean_ticker:
        raise FeedbackError("Ticker is required.")

    # Keep validation simple and beginner-friendly.
    allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-")
    if any(ch not in allowed for ch in clean_ticker):
        raise FeedbackError("Ticker contains unsupported characters.")

    return clean_ticker


def _validate_feedback_text(feedback_text: str) -> str:
    """Validate feedback text and return a cleaned version."""
    clean_text = (feedback_text or "").strip()
    if not clean_text:
        raise FeedbackError("Feedback text cannot be empty.")

    if len(clean_text) > MAX_FEEDBACK_LENGTH:
        raise FeedbackError(
            f"Feedback text is too long (max {MAX_FEEDBACK_LENGTH} characters)."
        )

    return clean_text


def _validate_rating(rating: int | None) -> int | None:
    """Validate optional rating."""
    if rating is None:
        return None

    if not isinstance(rating, int):
        raise FeedbackError("Rating must be an integer.")

    if rating < MIN_RATING or rating > MAX_RATING:
        raise FeedbackError(f"Rating must be between {MIN_RATING} and {MAX_RATING}.")

    return rating


def save_feedback(ticker: str, feedback_text: str, rating: int | None = None) -> Path:
    """Append a validated feedback entry to local CSV storage.

    Fields written:
    - timestamp_utc
    - ticker
    - rating
    - feedback

    Returns:
        Path to feedback CSV file.
    """
    clean_ticker = _validate_ticker(ticker)
    clean_text = _validate_feedback_text(feedback_text)
    clean_rating = _validate_rating(rating)

    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)

    timestamp_utc = datetime.now(UTC).isoformat(timespec="seconds")

    write_header = not FEEDBACK_FILE.exists()

    try:
        with FEEDBACK_FILE.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["timestamp_utc", "ticker", "rating", "feedback"])
            writer.writerow([timestamp_utc, clean_ticker, clean_rating, clean_text])
    except OSError as exc:
        raise FeedbackError(f"Failed to write feedback file: {exc}") from exc

    return FEEDBACK_FILE
