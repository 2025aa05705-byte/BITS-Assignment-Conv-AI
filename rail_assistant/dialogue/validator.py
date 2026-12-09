"""Domain Rule & Constraint Validator for Railway Dialogue Slots.

Module Owner: Sourav Agarwal (BITS ID: 2025aa05978 | GitHub: hapsourav)
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

from rail_assistant.config import get_now_ist
from rail_assistant.models.schemas import RouteOption, TravelClassCode


class SlotValidator:
    """Validates extracted and state-held slot values against Indian Railways business rules."""

    MAX_PAX_PER_PNR = 6
    ADVANCE_RESERVATION_DAYS = 120

    @staticmethod
    def validate_endpoints(
        origin_code: str | None, destination_code: str | None
    ) -> str | None:
        if origin_code and destination_code and origin_code.upper() == destination_code.upper():
            return (
                f"Origin and destination cannot be the same station (`{origin_code.upper()}`). "
                "Please specify a different arrival or departure station."
            )
        return None

    @classmethod
    def validate_travel_date(
        cls, travel_date_iso: str | None, now_override: datetime | None = None
    ) -> str | None:
        if not travel_date_iso:
            return None
        today = get_now_ist(now_override).date()
        parsed = date.fromisoformat(travel_date_iso)
        if parsed < today:
            return (
                f"Travel date **{travel_date_iso}** is in the past (current date is **{today.isoformat()}**). "
                "Please choose today or a future travel date."
            )
        max_date = today + timedelta(days=cls.ADVANCE_RESERVATION_DAYS)
        if parsed > max_date:
            return (
                f"Travel date **{travel_date_iso}** exceeds the {cls.ADVANCE_RESERVATION_DAYS}-day Advance Reservation Period "
                f"(latest bookable date is **{max_date.isoformat()}**). Please pick an earlier date."
            )
        return None

    @classmethod
    def validate_passenger_count(cls, total_passengers: int) -> str | None:
        if total_passengers < 1:
            return "At least **1 passenger** is required for a ticket inquiry or booking."
        if total_passengers > cls.MAX_PAX_PER_PNR:
            return (
                f"A maximum of **{cls.MAX_PAX_PER_PNR} passengers** can be booked on a single PNR "
                f"(you requested **{total_passengers}**). Please reduce the passenger count to 1–6."
            )
        return None

    @staticmethod
    def validate_class_on_route(
        route: RouteOption,
        selected_class: TravelClassCode,
        alternative_routes: list[RouteOption] | None = None,
    ) -> str | None:
        if selected_class in route.available_classes:
            return None
        offered = ", ".join(f"`{c}`" for c in route.available_classes)
        alt_msg = ""
        if alternative_routes:
            supporting = [
                f"`{r.train_number}` {r.train_name} (Dep `{r.departure_time}`)"
                for r in alternative_routes
                if selected_class in r.available_classes
            ]
            if supporting:
                alt_msg = f" Alternatively, `{selected_class}` is available on: {', '.join(supporting)}."
        return (
            f"Train **`{route.train_number}` ({route.train_name})** does not offer class **`{selected_class}`**. "
            f"Classes offered on this train are: {offered}.{alt_msg} Please select an available class or train."
        )

    @staticmethod
    def validate_seat_availability(
        route: RouteOption,
        selected_class: TravelClassCode,
        passengers_needed: int,
        all_routes_on_date: list[RouteOption] | None = None,
    ) -> str | None:
        avail = route.seat_availability.get(selected_class, 0)
        if avail >= passengers_needed:
            return None

        other_classes = [
            f"`{c}` ({route.seat_availability.get(c, 0)} seats)"
            for c in route.available_classes
            if route.seat_availability.get(c, 0) >= passengers_needed
        ]
        other_trains = []
        if all_routes_on_date:
            other_trains = [
                f"`{r.train_number}` {r.train_name} (`{selected_class}`: {r.seat_availability.get(selected_class, 0)} seats)"
                for r in all_routes_on_date
                if r.train_number != route.train_number
                and r.seat_availability.get(selected_class, 0) >= passengers_needed
            ]

        hints: list[str] = []
        if other_classes:
            hints.append(f"other classes on `{route.train_number}`: {', '.join(other_classes)}")
        if other_trains:
            hints.append(f"alternate trains with `{selected_class}` seats: {', '.join(other_trains)}")
        suggestion_text = (
            f" Available alternatives — {'; '.join(hints)}."
            if hints
            else " Please try another date or fewer passengers."
        )
        return (
            f"Insufficient seats in **`{selected_class}`** on **`{route.train_number}` ({route.train_name})**: "
            f"you requested **{passengers_needed}** seat(s), but only **{avail}** seat(s) remain.{suggestion_text}"
        )
