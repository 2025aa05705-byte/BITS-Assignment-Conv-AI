"""Unit & Component Tests for Module 2: Multi-Turn Dialogue State Tracker & Validator.

Owned by Member 2: Sourav Agarwal (BITS ID: 2025aa05978 | GitHub: hapsourav)
"""

from __future__ import annotations

from datetime import datetime

from rail_assistant.dialogue.manager import DialogueManager


def test_mid_conversation_user_correction_invalidates_stale_confirmation(
    dialogue_manager: DialogueManager, ref_now: datetime
) -> None:
    sid = "test-dst-correction"
    r1 = dialogue_manager.process_turn(
        sid,
        "Book 2 Chair Car tickets on Vande Bharat from KSR Bengaluru to Chennai Central this Thursday",
        now_override=ref_now,
    )
    assert r1.pending_confirmation == "book_ticket"
    assert r1.dialogue_state["travel_date_iso"] == "2026-12-10"
    assert r1.dialogue_state["selected_class"] == "CC"
    assert r1.dialogue_state["total_passengers"] == 2

    # User changes date, class, and passenger count mid-confirmation
    r2 = dialogue_manager.process_turn(
        sid,
        "Actually make it Friday instead and switch to Executive Class for 3 passengers",
        now_override=ref_now,
    )
    assert r2.pending_confirmation == "book_ticket"
    assert r2.dialogue_state["travel_date_iso"] == "2026-12-11"
    assert r2.dialogue_state["selected_class"] == "EC"
    assert r2.dialogue_state["total_passengers"] == 3
    assert "Updated State Applied" in r2.reply
    assert "Executive Chair Car" in r2.reply


def test_validation_rejects_past_date_and_same_origin_destination(
    dialogue_manager: DialogueManager, ref_now: datetime
) -> None:
    sid = "test-dst-validation"
    r_past = dialogue_manager.process_turn(
        sid,
        "Book 2 tickets from New Delhi to Mumbai Central yesterday",
        now_override=ref_now,
    )
    assert "Invalid Travel Date" in r_past.reply
    assert r_past.awaiting_slot == "travel_date"

    r_same = dialogue_manager.process_turn(
        "test-same-ep",
        "Show trains from New Delhi to NDLS tomorrow",
        now_override=ref_now,
    )
    assert "cannot be the same station" in r_same.reply


def test_validation_rejects_excess_passengers_and_insufficient_inventory(
    dialogue_manager: DialogueManager, ref_now: datetime
) -> None:
    r_max = dialogue_manager.process_turn(
        "test-max-pax",
        "Book 8 tickets in 3A from New Delhi to Mumbai Central tomorrow",
        now_override=ref_now,
    )
    assert "maximum of **6 passengers**" in r_max.reply

    # Train 12028 Shatabdi only has 2 EC seats in base_inventory
    r_inv = dialogue_manager.process_turn(
        "test-low-inv",
        "Book 3 tickets in Executive Class on 12028 from KSR Bengaluru to Chennai Central this Friday",
        now_override=ref_now,
    )
    assert "Insufficient seats" in r_inv.reply
    assert "only **2** seat(s) remain" in r_inv.reply
    assert "20608" in r_inv.reply  # Recommends alternate Vande Bharat with 14 EC seats
