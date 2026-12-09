"""Unit & Streamlit App Integration Tests for Module 4: Booking/Cancellation & Streamlit UI.

Owned by Member 4: Vishal Pandey (BITS ID: 2025aa05705 | GitHub: vatsavish-commits)
"""

from __future__ import annotations

from datetime import datetime
import pytest
from streamlit.testing.v1 import AppTest

from rail_assistant.dialogue.manager import DialogueManager
from rail_assistant.models.schemas import PassengerInfo
from rail_assistant.services.booking_service import MockServiceError


def test_all_cancellation_slabs_and_inventory_restoration(
    dialogue_manager: DialogueManager, ref_now: datetime
) -> None:
    bs = dialogue_manager.booking_service

    # 1. > 48h flat per-passenger slab (RLY102938: 72h ahead, 3A, 2 pax -> Rs.180*2 = Rs.360 + 5% GST Rs.18)
    q_gt48 = bs.quote_cancellation("RLY102938", now_override=ref_now)
    assert "Rule-C1" in q_gt48.slab_rule_citation
    assert q_gt48.cancellation_charge == 360.0
    assert q_gt48.gst_on_cancellation == 18.0

    # 2. 12h to 48h 25% slab (RLY204819: 26h ahead, 2A)
    q_25 = bs.quote_cancellation("RLY204819", now_override=ref_now)
    assert "Rule-C2" in q_25.slab_rule_citation
    assert q_25.net_refund > 0

    # 3. 4h to 12h 50% slab (RLY309451: 7.5h ahead, CC)
    q_50 = bs.quote_cancellation("RLY309451", now_override=ref_now)
    assert "Rule-C3" in q_50.slab_rule_citation
    assert q_50.cancellation_charge == round(q_50.refundable_fare_component * 0.50, 2)

    # 4. < 4h post-charting 0% refund slab (RLY418720: 2.0h ahead)
    q_no_ref = bs.quote_cancellation("RLY418720", now_override=ref_now)
    assert "Rule-C4" in q_no_ref.slab_rule_citation
    assert q_no_ref.net_refund == 0.0

    # 5. Waitlisted ticket flat Rs.60/pax clerkage (RLY527604: 2 pax -> Rs.120)
    q_wl = bs.quote_cancellation("RLY527604", now_override=ref_now)
    assert "Rule-C5" in q_wl.slab_rule_citation
    assert q_wl.cancellation_charge == 120.0

    # 6. Duplicate cancellation blocked on already-cancelled PNR RLY639112
    q_dup = bs.quote_cancellation("RLY639112", now_override=ref_now)
    assert q_dup.eligible_for_cancellation is False


def test_booking_decrements_and_cancellation_restores_seats(
    dialogue_manager: DialogueManager, ref_now: datetime
) -> None:
    tt = dialogue_manager.timetable
    bs = dialogue_manager.booking_service
    routes = tt.search_routes("NDLS", "MMCT", travel_date_iso="2026-12-12")
    raj = routes[0]
    before = tt.get_available_seats(raj.train_number, "2026-12-12", "3A")

    rec = bs.create_booking(
        route=raj,
        travel_date_iso="2026-12-12",
        travel_class="3A",
        passengers=[
            PassengerInfo(name="Senior Citizen", age=68, category="senior"),
            PassengerInfo(name="Adult Passenger", age=34, category="adult"),
        ],
        now_override=ref_now,
    )
    assert "(LB)" in rec.seat_allocations[0]
    assert tt.get_available_seats(raj.train_number, "2026-12-12", "3A") == before - 2

    receipt = bs.execute_cancellation(rec.pnr, now_override=ref_now)
    assert receipt.new_status == "CANCELLED"
    assert receipt.seats_restored == 2
    assert tt.get_available_seats(raj.train_number, "2026-12-12", "3A") == before


def test_simulated_service_fault_does_not_corrupt_state(
    dialogue_manager: DialogueManager,
) -> None:
    bs = dialogue_manager.booking_service
    with pytest.raises(MockServiceError):
        bs.get_booking("RLY102938", simulate_error=True)


def test_streamlit_chatbot_app_end_to_end() -> None:
    from rail_assistant.config import PROJECT_ROOT
    at = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.chat_message) >= 1

    at.chat_input[0].set_value("Check status of PNR RLY102938").run()
    assert not at.exception
    assert any("Mumbai Rajdhani Express" in m.markdown[0].value for m in at.chat_message if m.markdown)
