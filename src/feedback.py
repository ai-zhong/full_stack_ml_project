"""User feedback persistence utilities.

This module will save user feedback locally in a simple format.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path


def save_feedback(ticker: str, feedback_text: str, rating: int | None = None) -> Path:
    """Append a feedback entry to local storage.

    TODO:
    - Add input validation (non-empty feedback, rating bounds).
    - Consider moving to CSV/JSON format as project grows.
    - Add basic exception handling/logging.
    """
    feedback_dir = Path("data")
    feedback_dir.mkdir(parents=True, exist_ok=True)

    feedback_file = feedback_dir / "feedback_log.txt"
    timestamp = datetime.now().isoformat(timespec="seconds")

    line = f"{timestamp}\tticker={ticker}\trating={rating}\tfeedback={feedback_text}\n"
    with feedback_file.open("a", encoding="utf-8") as f:
        f.write(line)

    return feedback_file
