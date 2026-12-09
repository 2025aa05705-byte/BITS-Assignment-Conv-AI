"""Shared pytest fixtures with pinned IST reference timestamp for deterministic testing."""

from __future__ import annotations

from datetime import datetime
from typing import Any
import pytest

from rail_assistant.config import IST


@pytest.fixture
def ref_now() -> datetime:
    # Thursday, 10 Dec 2026, 09:00 IST
    return datetime(2026, 12, 10, 9, 0, 0, tzinfo=IST)


@pytest.fixture
def dialogue_manager(ref_now: datetime, monkeypatch: pytest.MonkeyPatch) -> Any:
    from rail_assistant.dialogue.manager import DialogueManager

    monkeypatch.setenv("RAIL_REFERENCE_DATETIME", ref_now.isoformat())
    dm = DialogueManager()
    dm.booking_service.reset(now_override=ref_now)
    return dm
