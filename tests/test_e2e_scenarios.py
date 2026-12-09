"""End-to-End Conversational Scenario & Negative/Edge Tests (Deliverables D3 & D4).

Verifies all 6 documented conversational use cases (UC-01 through UC-06) plus
negative/edge inputs across multi-turn sessions.
"""

from __future__ import annotations

from datetime import datetime

from rail_assistant.dialogue.manager import DialogueManager


def test_uc01_ambiguous_stations_disambiguation_and_fare_lookup(
    dialogue_manager: DialogueManager, ref_now: datetime
) -> None:
    sid = "uc01"
    t1 = dialogue_manager.process_turn(
        sid,
        "What trains run from Delhi to Mumbai this Saturday and how much is 3A?",
        now_override=ref_now,
    )
    assert t1.awaiting_slot == "origin_disambiguation"
    assert "Delhi NCR" in t1.reply

    t2 = dialogue_manager.process_turn(sid, "New Delhi", now_override=ref_now)
    assert t2.awaiting_slot == "destination_disambiguation"
    assert "Mumbai Metropolitan Region" in t2.reply

    t3 = dialogue_manager.process_turn(sid, "Mumbai Central", now_override=ref_now)
    assert t3.awaiting_slot is None
    assert "12952" in t3.reply
    assert "22210" in t3.reply
    assert "Fare (3A" in t3.reply


def test_uc02_multiturn_booking_with_slot_filling_and_confirmation(
    dialogue_manager: DialogueManager, ref_now: datetime
) -> None:
    sid = "uc02"
    t1 = dialogue_manager.process_turn(
        sid,
        "Book 2 tickets on Mumbai Rajdhani from New Delhi to Mumbai Central",
        now_override=ref_now,
    )
    assert t1.awaiting_slot == "travel_date"

    t2 = dialogue_manager.process_turn(sid, "This Saturday", now_override=ref_now)
    assert t2.awaiting_slot == "travel_class"

    t3 = dialogue_manager.process_turn(
        sid, "3A for Aarav Sharma 32 and Meera Sharma 29", now_override=ref_now
    )
    assert t3.pending_confirmation == "book_ticket"
    assert "confirm your railway ticket booking" in t3.reply

    t4 = dialogue_manager.process_turn(sid, "Yes, confirm", now_override=ref_now)
    assert "Booking Confirmed!" in t4.reply
    assert "RLY750117" in t4.reply
    assert "66 seats remaining" in t4.reply


def test_uc03_user_correction_and_revalidation_before_commit(
    dialogue_manager: DialogueManager, ref_now: datetime
) -> None:
    sid = "uc03"
    t1 = dialogue_manager.process_turn(
        sid,
        "Book 2 Chair Car tickets on Vande Bharat from KSR Bengaluru to Chennai Central this Thursday",
        now_override=ref_now,
    )
    assert t1.pending_confirmation == "book_ticket"
    assert "2026-12-10" in t1.reply

    t2 = dialogue_manager.process_turn(
        sid,
        "Actually make it Friday instead and switch to Executive Class for 3 passengers",
        now_override=ref_now,
    )
    assert t2.pending_confirmation == "book_ticket"
    assert "2026-12-11" in t2.reply
    assert "EC (Executive Chair Car)" in t2.reply

    t3 = dialogue_manager.process_turn(sid, "Yes, please confirm", now_override=ref_now)
    assert "Booking Confirmed!" in t3.reply
    assert "11 seats remaining" in t3.reply


def test_uc04_cancellation_with_applicable_slab_charges(
    dialogue_manager: DialogueManager, ref_now: datetime
) -> None:
    sid = "uc04"
    t1 = dialogue_manager.process_turn(
        sid, "Cancel my ticket with PNR RLY204819", now_override=ref_now
    )
    assert t1.pending_confirmation == "cancel_ticket"
    assert "25% slab" in t1.reply
    assert "Rule-C2" in t1.reply

    t2 = dialogue_manager.process_turn(sid, "Yes, confirm", now_override=ref_now)
    assert "Ticket Cancelled Successfully!" in t2.reply
    assert "CAN-" in t2.reply
    assert "2 seat(s) restored" in t2.reply


def test_uc05_multi_detail_fare_comparison_and_context_followup(
    dialogue_manager: DialogueManager, ref_now: datetime
) -> None:
    sid = "uc05"
    t1 = dialogue_manager.process_turn(
        sid,
        "Compare 2A and 3A fares for 2 adults and 1 senior citizen from Howrah to New Delhi on Sunday",
        now_override=ref_now,
    )
    assert "12301" in t1.reply
    assert "12273" in t1.reply
    assert "40% senior citizen base-fare concession" in t1.reply

    t2 = dialogue_manager.process_turn(
        sid,
        "What if we take Sleeper on the evening Duronto instead?",
        now_override=ref_now,
    )
    assert "12273" in t2.reply
    assert "Sleeper Class" in t2.reply
    assert "GST 0% Rs.0" in t2.reply


def test_uc06_negative_out_of_scope_nonexistent_pnr_and_service_fault(
    dialogue_manager: DialogueManager, ref_now: datetime
) -> None:
    sid = "uc06"
    r_oos = dialogue_manager.process_turn(
        sid, "Also book an Uber cab and hotel near Mumbai Central", now_override=ref_now
    )
    assert r_oos.intent == "out_of_scope"
    assert "cannot process flights, hotels, cab bookings" in r_oos.reply

    r_bad_pnr = dialogue_manager.process_turn(
        sid, "Cancel ticket PNR RLY999999", now_override=ref_now
    )
    assert "PNR Not Found" in r_bad_pnr.reply

    r_fault = dialogue_manager.process_turn(
        sid,
        "Check status of PNR RLY102938 [simulate_service_error]",
        now_override=ref_now,
    )
    assert "Service Unavailable" in r_fault.reply
    assert "no booking or cancellation was committed" in r_fault.reply
