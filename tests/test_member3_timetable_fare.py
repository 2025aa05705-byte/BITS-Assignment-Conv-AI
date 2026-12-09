"""Unit & Component Tests for Module 3: Timetable Retrieval & Fare Engine.

Owned by Member 3: Sagar Konde (BITS ID: 2025aa05923 | GitHub: coderwings)
"""

from __future__ import annotations

from rail_assistant.services.fare_engine import FareEngine
from rail_assistant.services.timetable_service import TimetableService


def test_multi_stop_intermediate_segment_distance_and_duration() -> None:
    tt = TimetableService()
    # KOTA -> MMCT is an intermediate-to-terminus segment on 12952 Mumbai Rajdhani
    routes = tt.search_routes("KOTA", "MMCT", travel_date_iso="2026-12-12")
    raj = next(r for r in routes if r.train_number == "12952")
    assert raj.distance_km == 1386 - 465  # 921 km
    assert raj.departure_time == "21:40"
    assert raj.arrival_time == "08:35"
    assert raj.duration_minutes == 655  # 10h 55m across overnight day boundary


def test_running_day_filtering_and_alternate_date_suggestion() -> None:
    tt = TimetableService()
    # 12302 Howrah Rajdhani runs Mon/Tue/Wed/Thu/Sat/Sun (does NOT run Friday 2026-12-11)
    fri_routes = tt.search_routes(
        "NDLS", "HWH", travel_date_iso="2026-12-11", train_number="12302"
    )
    assert fri_routes == []

    alts = tt.suggest_alternate_dates(
        "NDLS", "HWH", requested_date_iso="2026-12-11", train_number="12302"
    )
    assert len(alts) >= 1
    assert alts[0] == ("2026-12-12", "Sat")


def test_fare_engine_ac_gst_concessions_and_sleeper_zero_gst() -> None:
    fe = FareEngine()

    # AC 2A with 2 adults + 1 senior citizen (40% base-fare concession + 5% AC GST)
    ac_fare = fe.calculate_fare(
        train_number="12301",
        train_name="New Delhi Howrah Rajdhani",
        train_type="Rajdhani",
        distance_km=1451,
        travel_class="2A",
        adults=2,
        seniors=1,
        quota="GN",
    )
    assert ac_fare.total_passengers == 3
    assert ac_fare.concession_discount_total > 0
    assert ac_fare.gst_rate_percent == 5.0
    assert ac_fare.gst_amount > 0
    assert ac_fare.convenience_fee == 35.40

    # Non-AC Sleeper has 0% GST and Rs.17.70 convenience fee
    sl_fare = fe.calculate_fare(
        train_number="12273",
        train_name="Howrah New Delhi Duronto Express",
        train_type="Duronto",
        distance_km=1451,
        travel_class="SL",
        adults=2,
        seniors=1,
        quota="GN",
    )
    assert sl_fare.gst_rate_percent == 0.0
    assert sl_fare.gst_amount == 0.0
    assert sl_fare.convenience_fee == 17.70
    assert sl_fare.total_payable < ac_fare.total_payable
