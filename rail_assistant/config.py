"""Central configuration and reproducible IST clock management."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

IST = timezone(timedelta(hours=5, minutes=30))
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


@dataclass(frozen=True)
class AppConfig:
    """Application settings loaded from environment variables or defaults."""

    intent_confidence_threshold: float = float(
        os.getenv("RAIL_INTENT_CONFIDENCE_THRESHOLD", "0.17")
    )
    fuzzy_match_threshold: int = int(os.getenv("RAIL_FUZZY_MATCH_THRESHOLD", "74"))
    reference_datetime_iso: str | None = os.getenv("RAIL_REFERENCE_DATETIME")


def get_config() -> AppConfig:
    """Return current configuration snapshot."""
    return AppConfig(
        intent_confidence_threshold=float(
            os.getenv("RAIL_INTENT_CONFIDENCE_THRESHOLD", "0.17")
        ),
        fuzzy_match_threshold=int(os.getenv("RAIL_FUZZY_MATCH_THRESHOLD", "74")),
        reference_datetime_iso=os.getenv("RAIL_REFERENCE_DATETIME"),
    )


def get_now_ist(override_now: datetime | None = None) -> datetime:
    """Return current IST datetime, honoring override or RAIL_REFERENCE_DATETIME."""
    if override_now is not None:
        return (
            override_now.astimezone(IST)
            if override_now.tzinfo
            else override_now.replace(tzinfo=IST)
        )
    ref = os.getenv("RAIL_REFERENCE_DATETIME")
    if ref:
        dt = datetime.fromisoformat(ref)
        return dt.astimezone(IST) if dt.tzinfo else dt.replace(tzinfo=IST)
    return datetime.now(IST)
