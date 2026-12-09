"""Transactional Mock Railway Booking & Slab-Based Cancellation Service.

Module Owner: Vishal Pandey (BITS ID: 2025aa05705 | GitHub: vatsavish-commits)
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from rail_assistant.config import DATA_DIR, IST, get_now_ist
from rail_assistant.models.schemas import (
    BookingRecord,
    CancellationQuote,
    CancellationReceipt,
    PassengerInfo,
    RouteOption,
    TravelClassCode,
)
from rail_assistant.services.fare_engine import FareEngine
from rail_assistant.services.timetable_service import TimetableService

COACH_PREFIX = {
    "1A": "H1",
    "2A": "A1",
    "3A": "B2",
    "SL": "S4",
    "CC": "C3",
    "EC": "E1",
}

BERTH_CYCLE_SLEEPER = ["LB", "MB", "UB", "LB", "MB", "UB", "SL", "SU"]
BERTH_CYCLE_CHAIR = ["WS", "MS", "AS", "WS", "AS"]


class MockServiceError(RuntimeError):
    """Raised when a simulated backend reservation database outage occurs."""


class BookingService:
    """Manages synthetic PNR reservations, live inventory updates, and slab cancellations."""

    def __init__(
        self,
        timetable_service: TimetableService,
        fare_engine: FareEngine,
        seed_path: Path | None = None,
        fare_rules_path: Path | None = None,
    ) -> None:
        self.timetable = timetable_service
        self.fare_engine = fare_engine
        self.seed_path = seed_path or (DATA_DIR / "bookings_seed.json")
        self.fare_rules_path = fare_rules_path or (DATA_DIR / "fare_rules.json")
        self.fare_rules = json.loads(self.fare_rules_path.read_text(encoding="utf-8"))
        self.bookings: dict[str, BookingRecord] = {}
        self._pnr_counter = 750100
        self._cancel_counter = 910200
        self.fault_injection_enabled = False
        self.reset()

    def reset(self, now_override: datetime | None = None) -> None:
        """Reset bookings and seat inventory to clean synthetic seed state."""
        self.bookings.clear()
        self.timetable.reset_inventory()
        self._pnr_counter = 750100
        self._cancel_counter = 910200
        self.fault_injection_enabled = False
        now = get_now_ist(now_override)
        raw_seeds = json.loads(self.seed_path.read_text(encoding="utf-8"))

        for item in raw_seeds:
            rel_hours = float(item.get("relative_departure_hours", 48.0))
            sched_dt = (now + timedelta(hours=rel_hours)).replace(second=0, microsecond=0)
            dep_hhmm = sched_dt.strftime("%H:%M")
            passengers = [PassengerInfo(**p) for p in item["passengers"]]
            adults = sum(1 for p in passengers if p.category == "adult")
            seniors = sum(1 for p in passengers if p.category == "senior")
            children = sum(1 for p in passengers if p.category == "child")
            fare = self.fare_engine.calculate_fare(
                train_number=item["train_number"],
                train_name=item["train_name"],
                train_type=item["train_type"],
                distance_km=int(item["distance_km"]),
                travel_class=item["travel_class"],
                adults=adults,
                seniors=seniors,
                children=children,
                quota=item.get("quota", "GN"),
            )
            rec = BookingRecord(
                pnr=item["pnr"].upper(),
                status=item["status"],
                train_number=item["train_number"],
                train_name=item["train_name"],
                train_type=item["train_type"],
                origin_code=item["origin_code"],
                origin_name=item["origin_name"],
                destination_code=item["destination_code"],
                destination_name=item["destination_name"],
                travel_date_iso=sched_dt.date().isoformat(),
                departure_time=dep_hhmm,
                arrival_time=item["arrival_time"],
                scheduled_departure_iso=sched_dt.isoformat(),
                distance_km=int(item["distance_km"]),
                travel_class=item["travel_class"],
                quota=item.get("quota", "GN"),
                passengers=passengers,
                seat_allocations=list(item["seat_allocations"]),
                fare=fare,
                booked_at_iso=(now - timedelta(days=2)).isoformat(),
                cancelled_at_iso=(now - timedelta(hours=5)).isoformat()
                if item["status"] == "CANCELLED"
                else None,
                cancellation_id=item.get("cancellation_id"),
            )
            self.bookings[rec.pnr] = rec

    def _check_fault(self, simulate_error: bool = False) -> None:
        if simulate_error or self.fault_injection_enabled:
            raise MockServiceError(
                "CRIS/PRS Mock Reservation Backend temporarily unavailable (ERR_PRS_TIMEOUT_503). No changes were committed."
            )

    def get_booking(self, pnr: str, simulate_error: bool = False) -> BookingRecord | None:
        self._check_fault(simulate_error)
        return self.bookings.get(pnr.strip().upper())

    def list_bookings(self) -> list[BookingRecord]:
        return list(self.bookings.values())

    def create_booking(
        self,
        route: RouteOption,
        travel_date_iso: str,
        travel_class: TravelClassCode,
        passengers: list[PassengerInfo],
        quota: Literal["GN", "TQ"] = "GN",
        now_override: datetime | None = None,
        simulate_error: bool = False,
    ) -> BookingRecord:
        """Execute transactional mock ticket booking and decrement seat inventory."""
        self._check_fault(simulate_error)
        now = get_now_ist(now_override)
        pax_count = len(passengers)
        if pax_count < 1 or pax_count > 6:
            raise ValueError("A single PNR booking must have between 1 and 6 passengers.")

        available = self.timetable.get_available_seats(
            route.train_number, travel_date_iso, travel_class
        )
        if available < pax_count:
            raise ValueError(
                f"Insufficient seats in {travel_class} on {route.train_number}: requested {pax_count}, available {available}."
            )

        adults = sum(1 for p in passengers if p.category == "adult")
        seniors = sum(1 for p in passengers if p.category == "senior")
        children = sum(1 for p in passengers if p.category == "child")
        fare = self.fare_engine.calculate_fare(
            train_number=route.train_number,
            train_name=route.train_name,
            train_type=route.train_type,
            distance_km=route.distance_km,
            travel_class=travel_class,
            adults=adults,
            seniors=seniors,
            children=children,
            quota=quota,
        )

        # Allocate coach & berths (prioritizing Lower Berth for senior citizens)
        coach = COACH_PREFIX[travel_class]
        start_seat = max(1, available - pax_count + 1)
        cycle = (
            BERTH_CYCLE_CHAIR
            if travel_class in {"CC", "EC"}
            else BERTH_CYCLE_SLEEPER
        )
        allocations: list[str] = []
        for idx, pax in enumerate(passengers):
            seat_no = start_seat + idx
            if pax.category == "senior" and travel_class not in {"CC", "EC"}:
                berth_type = "LB"
            else:
                berth_type = cycle[(seat_no - 1) % len(cycle)]
            allocations.append(f"{coach}-{seat_no:02d} ({berth_type})")

        # Decrement live seat inventory
        self.timetable.adjust_inventory(
            route.train_number, travel_date_iso, travel_class, -pax_count
        )

        self._pnr_counter += 17
        pnr = f"RLY{self._pnr_counter}"
        dep_h, dep_m = map(int, route.departure_time.split(":"))
        sched_dt = datetime.fromisoformat(travel_date_iso).replace(
            hour=dep_h, minute=dep_m, second=0, tzinfo=IST
        )

        record = BookingRecord(
            pnr=pnr,
            status="CONFIRMED",
            train_number=route.train_number,
            train_name=route.train_name,
            train_type=route.train_type,
            origin_code=route.origin_code,
            origin_name=route.origin_name,
            destination_code=route.destination_code,
            destination_name=route.destination_name,
            travel_date_iso=travel_date_iso,
            departure_time=route.departure_time,
            arrival_time=route.arrival_time,
            scheduled_departure_iso=sched_dt.isoformat(),
            distance_km=route.distance_km,
            travel_class=travel_class,
            quota=fare.quota,
            passengers=passengers,
            seat_allocations=allocations,
            fare=fare,
            booked_at_iso=now.isoformat(),
        )
        self.bookings[pnr] = record
        return record

    def quote_cancellation(
        self,
        pnr: str,
        now_override: datetime | None = None,
        simulate_error: bool = False,
    ) -> CancellationQuote:
        """Compute applicable cancellation slab deduction and net refund without mutating state."""
        self._check_fault(simulate_error)
        rec = self.bookings.get(pnr.strip().upper())
        if rec is None:
            raise KeyError(f"No booking record found for PNR '{pnr.strip().upper()}'.")

        now = get_now_ist(now_override)
        sched_dt = datetime.fromisoformat(rec.scheduled_departure_iso)
        hours_left = round((sched_dt - now).total_seconds() / 3600.0, 2)
        pax_count = len(rec.passengers)

        total_paid = rec.fare.total_payable
        conv_fee = rec.fare.convenience_fee
        refundable_pool = round(max(0.0, total_paid - conv_fee), 2)

        if rec.status == "CANCELLED":
            return CancellationQuote(
                pnr=rec.pnr,
                booking_status=rec.status,
                train_number=rec.train_number,
                train_name=rec.train_name,
                origin_code=rec.origin_code,
                destination_code=rec.destination_code,
                travel_date_iso=rec.travel_date_iso,
                scheduled_departure_iso=rec.scheduled_departure_iso,
                travel_class=rec.travel_class,
                passengers_count=pax_count,
                hours_before_departure=hours_left,
                applicable_slab="Already Cancelled",
                slab_rule_citation="Duplicate Cancellation Guard",
                ticket_amount_paid=total_paid,
                refundable_fare_component=0.0,
                non_refundable_convenience_fee=conv_fee,
                cancellation_charge=0.0,
                gst_on_cancellation=0.0,
                total_deduction=total_paid,
                net_refund=0.0,
                eligible_for_cancellation=False,
                ineligible_reason=f"PNR {rec.pnr} was already cancelled earlier (Cancellation ID: {rec.cancellation_id or 'N/A'}).",
            )

        cls_cfg = self.fare_rules["classes"][rec.travel_class]
        is_ac = bool(cls_cfg["is_ac"])
        flat_min = float(cls_cfg["flat_cancel_fee_gt_48h"]) * pax_count
        gst_rate = float(self.fare_rules["taxes_and_fees"]["ac_gst_rate"]) if is_ac else 0.0

        # Waitlisted ticket rule [Rule-C5]
        if rec.status == "WAITLISTED":
            if hours_left >= 0.5:
                cancel_charge = round(60.0 * pax_count, 2)
                gst_cancel = 0.0
                net_refund = round(max(0.0, refundable_pool - cancel_charge), 2)
                total_deduction = round(total_paid - net_refund, 2)
                return CancellationQuote(
                    pnr=rec.pnr,
                    booking_status=rec.status,
                    train_number=rec.train_number,
                    train_name=rec.train_name,
                    origin_code=rec.origin_code,
                    destination_code=rec.destination_code,
                    travel_date_iso=rec.travel_date_iso,
                    scheduled_departure_iso=rec.scheduled_departure_iso,
                    travel_class=rec.travel_class,
                    passengers_count=pax_count,
                    hours_before_departure=hours_left,
                    applicable_slab="Waitlisted Ticket (>= 30 mins before departure)",
                    slab_rule_citation="Rule-C5 & Rule-C6 (Rs.60/passenger clerkage + non-refundable convenience fee)",
                    ticket_amount_paid=total_paid,
                    refundable_fare_component=refundable_pool,
                    non_refundable_convenience_fee=conv_fee,
                    cancellation_charge=cancel_charge,
                    gst_on_cancellation=gst_cancel,
                    total_deduction=total_deduction,
                    net_refund=net_refund,
                )
            else:
                return CancellationQuote(
                    pnr=rec.pnr,
                    booking_status=rec.status,
                    train_number=rec.train_number,
                    train_name=rec.train_name,
                    origin_code=rec.origin_code,
                    destination_code=rec.destination_code,
                    travel_date_iso=rec.travel_date_iso,
                    scheduled_departure_iso=rec.scheduled_departure_iso,
                    travel_class=rec.travel_class,
                    passengers_count=pax_count,
                    hours_before_departure=hours_left,
                    applicable_slab="Waitlisted (< 30 mins before departure)",
                    slab_rule_citation="Rule-C5 Expiry",
                    ticket_amount_paid=total_paid,
                    refundable_fare_component=refundable_pool,
                    non_refundable_convenience_fee=conv_fee,
                    cancellation_charge=refundable_pool,
                    gst_on_cancellation=0.0,
                    total_deduction=total_paid,
                    net_refund=0.0,
                )

        # Confirmed ticket time slabs [Rule-C1 .. Rule-C4]
        if hours_left > 48.0:
            slab_label = "Confirmed (> 48 hours before departure)"
            citation = f"Rule-C1 & Rule-C6 (Flat Rs.{cls_cfg['flat_cancel_fee_gt_48h']:.0f}/pax for {rec.travel_class})"
            cancel_charge = min(refundable_pool, flat_min)
            gst_cancel = float(math.ceil(cancel_charge * gst_rate)) if is_ac else 0.0
        elif hours_left >= 12.0:
            slab_label = "Confirmed (12 to 48 hours before departure — 25% slab)"
            citation = "Rule-C2 & Rule-C6 (25% of refundable fare, subject to minimum flat class fee)"
            cancel_charge = min(refundable_pool, round(max(flat_min, refundable_pool * 0.25), 2))
            gst_cancel = float(math.ceil(cancel_charge * gst_rate)) if is_ac else 0.0
        elif hours_left >= 4.0:
            slab_label = "Confirmed (4 to 12 hours before departure — 50% slab)"
            citation = "Rule-C3 & Rule-C6 (50% of refundable fare, subject to minimum flat class fee)"
            cancel_charge = min(refundable_pool, round(max(flat_min, refundable_pool * 0.50), 2))
            gst_cancel = float(math.ceil(cancel_charge * gst_rate)) if is_ac else 0.0
        else:
            slab_label = "Confirmed (< 4 hours before departure — Post-Charting)"
            citation = "Rule-C4 & Rule-C6 (100% forfeiture within 4 hours of scheduled departure)"
            cancel_charge = refundable_pool
            gst_cancel = 0.0

        net_refund = round(max(0.0, refundable_pool - cancel_charge - gst_cancel), 2)
        total_deduction = round(total_paid - net_refund, 2)

        return CancellationQuote(
            pnr=rec.pnr,
            booking_status=rec.status,
            train_number=rec.train_number,
            train_name=rec.train_name,
            origin_code=rec.origin_code,
            destination_code=rec.destination_code,
            travel_date_iso=rec.travel_date_iso,
            scheduled_departure_iso=rec.scheduled_departure_iso,
            travel_class=rec.travel_class,
            passengers_count=pax_count,
            hours_before_departure=hours_left,
            applicable_slab=slab_label,
            slab_rule_citation=citation,
            ticket_amount_paid=total_paid,
            refundable_fare_component=refundable_pool,
            non_refundable_convenience_fee=conv_fee,
            cancellation_charge=cancel_charge,
            gst_on_cancellation=gst_cancel,
            total_deduction=total_deduction,
            net_refund=net_refund,
        )

    def execute_cancellation(
        self,
        pnr: str,
        now_override: datetime | None = None,
        simulate_error: bool = False,
    ) -> CancellationReceipt:
        """Commit ticket cancellation after explicit user confirmation and restore inventory."""
        quote = self.quote_cancellation(
            pnr, now_override=now_override, simulate_error=simulate_error
        )
        if not quote.eligible_for_cancellation:
            raise ValueError(quote.ineligible_reason or "Ticket is not eligible for cancellation.")

        rec = self.bookings[quote.pnr]
        prev_status = rec.status
        now = get_now_ist(now_override)
        self._cancel_counter += 13
        cancel_id = f"CAN-{self._cancel_counter}"

        seats_restored = len(rec.passengers) if prev_status == "CONFIRMED" else 0
        if seats_restored > 0:
            self.timetable.adjust_inventory(
                rec.train_number, rec.travel_date_iso, rec.travel_class, seats_restored
            )

        rec.status = "CANCELLED"
        rec.cancelled_at_iso = now.isoformat()
        rec.cancellation_id = cancel_id
        rec.refund_amount = quote.net_refund

        return CancellationReceipt(
            cancellation_id=cancel_id,
            pnr=rec.pnr,
            previous_status=prev_status,
            cancelled_at_iso=rec.cancelled_at_iso,
            seats_restored=seats_restored,
            quote=quote,
        )
