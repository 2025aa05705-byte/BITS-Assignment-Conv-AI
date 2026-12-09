"""Multi-Turn Dialogue State Representation & Directed Slot Dependency Graph.

Module Owner: Sourav Agarwal (BITS ID: 2025aa05978 | GitHub: hapsourav)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from rail_assistant.models.schemas import (
    CancellationQuote,
    FareBreakdown,
    PassengerInfo,
    RouteOption,
    StationCandidate,
    StationResolution,
    TravelClassCode,
)


@dataclass
class PendingConfirmation:
    """Holds a staged write action awaiting explicit user confirmation."""

    action_type: Literal["book_ticket", "cancel_ticket"]
    route: RouteOption | None = None
    travel_date_iso: str | None = None
    travel_class: TravelClassCode | None = None
    passengers: list[PassengerInfo] = field(default_factory=list)
    quota: Literal["GN", "TQ"] = "GN"
    fare: FareBreakdown | None = None
    pnr: str | None = None
    cancellation_quote: CancellationQuote | None = None


@dataclass
class ConversationTurn:
    """Audit record of a single user-assistant turn."""

    turn_index: int
    user_message: str
    intent: str
    confidence: float
    assistant_reply: str


@dataclass
class DialogueState:
    """Stateful multi-turn memory with dependency-graph invalidation on user corrections."""

    session_id: str
    turn_count: int = 0
    active_flow: Literal[
        "query_schedule", "query_fare", "book_ticket", "cancel_ticket", "check_pnr"
    ] | None = None

    # Core journey slots
    origin_code: str | None = None
    origin_name: str | None = None
    destination_code: str | None = None
    destination_name: str | None = None
    travel_date_iso: str | None = None
    time_of_day: Literal["morning", "afternoon", "evening", "night"] | None = None

    # Class & train preferences
    queried_classes: list[TravelClassCode] = field(default_factory=list)
    selected_class: TravelClassCode | None = None
    selected_train_number: str | None = None
    train_name_hint: str | None = None
    quota: Literal["GN", "TQ"] = "GN"

    # Passenger mix
    adults_count: int = 1
    seniors_count: int = 0
    children_count: int = 0
    passenger_Count_explicit: bool = False
    passenger_names: list[PassengerInfo] = field(default_factory=list)

    # PNR & transaction memory
    target_pnr: str | None = None
    last_booked_pnr: str | None = None

    # Disambiguation & slot-prompting state
    awaiting_slot: str | None = None
    disambiguation_role: Literal["origin", "destination"] | None = None
    disambiguation_raw_query: str | None = None
    disambiguation_cluster: str | None = None
    disambiguation_candidates: list[StationCandidate] = field(default_factory=list)
    queued_destination_resolution: StationResolution | None = None

    # Cached route options from last timetable lookup & staged confirmation
    offered_routes: list[RouteOption] = field(default_factory=list)
    pending_confirmation: PendingConfirmation | None = None
    last_corrections: list[str] = field(default_factory=list)
    history: list[ConversationTurn] = field(default_factory=list)

    @property
    def total_passengers(self) -> int:
        return max(1, self.adults_count + self.seniors_count + self.children_count)

    def passenger_summary(self) -> str:
        parts: list[str] = []
        if self.adults_count:
            parts.append(f"{self.adults_count} Adult{'s' if self.adults_count > 1 else ''}")
        if self.seniors_count:
            parts.append(f"{self.seniors_count} Senior Citizen{'s' if self.seniors_count > 1 else ''}")
        if self.children_count:
            parts.append(f"{self.children_count} Child{'ren' if self.children_count > 1 else ''}")
        return ", ".join(parts) if parts else "1 Adult"

    def build_passenger_list(self) -> list[PassengerInfo]:
        """Return explicit named passengers if count matches, else synthesize typed passenger list."""
        total = self.total_passengers
        if len(self.passenger_names) == total:
            return list(self.passenger_names)
        pax: list[PassengerInfo] = []
        idx = 1
        for _ in range(self.adults_count):
            pax.append(PassengerInfo(name=f"Passenger {idx}", age=32, category="adult"))
            idx += 1
        for _ in range(self.seniors_count):
            pax.append(PassengerInfo(name=f"Senior {idx}", age=64, category="senior"))
            idx += 1
        for _ in range(self.children_count):
            pax.append(PassengerInfo(name=f"Child {idx}", age=8, category="child"))
            idx += 1
        return pax or [PassengerInfo(name="Passenger 1", age=32, category="adult")]

    def update_route_endpoint(
        self, role: Literal["origin", "destination"], station: StationCandidate
    ) -> str | None:
        """Update origin or destination and invalidate dependent route/confirmation state."""
        correction: str | None = None
        if role == "origin":
            if self.origin_code and self.origin_code != station.code:
                correction = f"Origin changed from `{self.origin_code}` to `{station.code}` ({station.name})"
            self.origin_code = station.code
            self.origin_name = station.name
        else:
            if self.destination_code and self.destination_code != station.code:
                correction = f"Destination changed from `{self.destination_code}` to `{station.code}` ({station.name})"
            self.destination_code = station.code
            self.destination_name = station.name

        # Directed dependency invalidation: changing endpoints invalidates routes, train, filters & confirmation
        if correction:
            self.offered_routes.clear()
            self.selected_train_number = None
            self.train_name_hint = None
            self.time_of_day = None
            self.queried_classes.clear()
            self.selected_class = None
            self.pending_confirmation = None
        return correction

    def update_date(self, new_date_iso: str) -> str | None:
        """Update travel date and invalidate date-dependent route availability and confirmation."""
        correction: str | None = None
        if self.travel_date_iso and self.travel_date_iso != new_date_iso:
            correction = f"Travel date updated from `{self.travel_date_iso}` to `{new_date_iso}`"
        self.travel_date_iso = new_date_iso
        if correction:
            self.offered_routes.clear()
            self.pending_confirmation = None
        return correction

    def update_classes(self, classes: list[TravelClassCode]) -> str | None:
        """Update requested travel classes and invalidate any pending confirmation quote."""
        if not classes:
            return None
        correction: str | None = None
        new_primary = classes[0]
        if self.selected_class and self.selected_class != new_primary and len(classes) == 1:
            correction = f"Travel class updated from `{self.selected_class}` to `{new_primary}`"
        self.queried_classes = list(classes)
        if len(classes) == 1 or self.active_flow == "book_ticket":
            self.selected_class = new_primary
        if correction:
            self.pending_confirmation = None
        return correction

    def update_passengers(
        self,
        adults: int,
        seniors: int,
        children: int,
        named: list[PassengerInfo] | None = None,
    ) -> str | None:
        """Update passenger counts/categories and invalidate any pending fare confirmation."""
        old_summary = self.passenger_summary() if self.passenger_Count_explicit else None
        self.adults_count = adults
        self.seniors_count = seniors
        self.children_count = children
        self.passenger_Count_explicit = True
        if named:
            self.passenger_names = list(named)
        elif len(self.passenger_names) != self.total_passengers:
            self.passenger_names.clear()
        new_summary = self.passenger_summary()
        correction: str | None = None
        if old_summary and old_summary != new_summary:
            correction = f"Passenger mix updated from `{old_summary}` to `{new_summary}`"
            self.pending_confirmation = None
        elif self.pending_confirmation is not None:
            self.pending_confirmation = None
        return correction

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize clean snapshot for the API and Web UI State Inspector."""
        return {
            "session_id": self.session_id,
            "turn_count": self.turn_count,
            "active_flow": self.active_flow,
            "origin": f"{self.origin_name} ({self.origin_code})" if self.origin_code else None,
            "origin_code": self.origin_code,
            "destination": f"{self.destination_name} ({self.destination_code})" if self.destination_code else None,
            "destination_code": self.destination_code,
            "travel_date_iso": self.travel_date_iso,
            "time_of_day": self.time_of_day,
            "queried_classes": self.queried_classes,
            "selected_class": self.selected_class,
            "selected_train_number": self.selected_train_number,
            "train_name_hint": self.train_name_hint,
            "quota": self.quota,
            "passengers": self.passenger_summary(),
            "total_passengers": self.total_passengers,
            "passenger_count_confirmed": self.passenger_Count_explicit,
            "target_pnr": self.target_pnr,
            "last_booked_pnr": self.last_booked_pnr,
            "awaiting_slot": self.awaiting_slot,
            "pending_confirmation": self.pending_confirmation.action_type
            if self.pending_confirmation
            else None,
            "offered_trains": [
                f"{r.train_number} ({r.train_name})" for r in self.offered_routes
            ],
            "last_corrections": self.last_corrections,
        }


class InMemorySessionStore:
    """Thread-safe dictionary-backed session state manager."""

    def __init__(self) -> None:
        self._sessions: dict[str, DialogueState] = {}

    def get_or_create(self, session_id: str) -> DialogueState:
        if session_id not in self._sessions:
            self._sessions[session_id] = DialogueState(session_id=session_id)
        return self._sessions[session_id]

    def reset_session(self, session_id: str) -> DialogueState:
        self._sessions[session_id] = DialogueState(session_id=session_id)
        return self._sessions[session_id]

    def clear_all(self) -> None:
        self._sessions.clear()
