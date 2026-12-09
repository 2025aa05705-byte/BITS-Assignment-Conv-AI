"""Pydantic v2 domain models connecting all four member modules."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


IntentLabel = Literal[
    "query_schedule",
    "query_fare",
    "book_ticket",
    "cancel_ticket",
    "check_pnr",
    "modify_slot",
    "confirm_action",
    "deny_action",
    "greeting_help",
    "out_of_scope",
]

TravelClassCode = Literal["1A", "2A", "3A", "SL", "CC", "EC"]


class IntentPrediction(BaseModel):
    """Output of Member 1's TF-IDF + LogisticRegression IntentClassifier."""

    intent: IntentLabel
    confidence: float = Field(..., ge=0.0, le=1.0)
    top_candidates: list[tuple[str, float]] = Field(default_factory=list)
    rule_override: str | None = None


class StationCandidate(BaseModel):
    """A concrete railway station option returned during disambiguation."""

    code: str
    name: str
    city_cluster: str
    state: str
    match_score: float = 100.0
    major_lines: str = ""


class StationResolution(BaseModel):
    """Result of resolving a raw station mention (exact, cluster-ambiguous, fuzzy, or unknown)."""

    raw_query: str
    status: Literal["resolved", "ambiguous", "unknown"]
    station: StationCandidate | None = None
    candidates: list[StationCandidate] = Field(default_factory=list)
    cluster_name: str | None = None
    resolution_method: str = "exact"


class PassengerInfo(BaseModel):
    """Single passenger entry for fare concessions and berth allocation."""

    name: str = "Passenger"
    age: int = Field(default=30, ge=1, le=120)
    category: Literal["adult", "senior", "child"] = "adult"
    berth_preference: str | None = None


class ExtractedEntities(BaseModel):
    """Structured slots extracted from a single user utterance by Member 1's NLU."""

    origin_raw: str | None = None
    destination_raw: str | None = None
    origin_resolution: StationResolution | None = None
    destination_resolution: StationResolution | None = None
    travel_date_iso: str | None = None
    travel_date_raw: str | None = None
    date_error: str | None = None
    travel_classes: list[TravelClassCode] = Field(default_factory=list)
    passengers_count: int | None = None
    adults_count: int | None = None
    seniors_count: int | None = None
    children_count: int | None = None
    passenger_names: list[PassengerInfo] = Field(default_factory=list)
    train_number: str | None = None
    train_name_hint: str | None = None
    time_of_day: Literal["morning", "afternoon", "evening", "night"] | None = None
    pnr: str | None = None
    quota: Literal["GN", "TQ"] = "GN"
    option_index: int | None = None
    simulate_service_error: bool = False


class TrainStop(BaseModel):
    """Single station halt along a train's scheduled route."""

    station_code: str
    station_name: str
    arrival: str | None = None
    departure: str | None = None
    day_offset: int = 0
    distance_km: int = 0
    platform: str = "1"


class RouteOption(BaseModel):
    """A valid origin->destination train journey computed by Member 3's TimetableService."""

    train_number: str
    train_name: str
    train_type: str
    origin_code: str
    origin_name: str
    destination_code: str
    destination_name: str
    departure_time: str
    arrival_time: str
    departure_day_offset: int
    arrival_day_offset: int
    duration_minutes: int
    duration_display: str
    distance_km: int
    running_days: list[str]
    runs_on_requested_date: bool = True
    available_classes: list[TravelClassCode]
    seat_availability: dict[str, int] = Field(default_factory=dict)
    intermediate_stops: list[str] = Field(default_factory=list)


class FareBreakdown(BaseModel):
    """Itemized fare calculation returned by Member 3's FareEngine."""

    train_number: str
    train_name: str
    train_type: str
    travel_class: TravelClassCode
    class_full_name: str
    distance_km: int
    quota: Literal["GN", "TQ"] = "GN"
    adults_count: int = 1
    seniors_count: int = 0
    children_count: int = 0
    total_passengers: int = 1
    base_fare_per_adult: float
    reservation_charge_per_pax: float
    superfast_charge_per_pax: float
    tatkal_charge_per_pax: float = 0.0
    concession_discount_total: float = 0.0
    subtotal_before_gst: float
    gst_rate_percent: float
    gst_amount: float
    convenience_fee: float
    total_payable: float
    per_passenger_average: float
    notes: list[str] = Field(default_factory=list)


class BookingRecord(BaseModel):
    """Confirmed or waitlisted synthetic PNR ticket record managed by Member 4's BookingService."""

    pnr: str
    status: Literal["CONFIRMED", "WAITLISTED", "CANCELLED"] = "CONFIRMED"
    train_number: str
    train_name: str
    train_type: str
    origin_code: str
    origin_name: str
    destination_code: str
    destination_name: str
    travel_date_iso: str
    departure_time: str
    arrival_time: str
    scheduled_departure_iso: str
    distance_km: int
    travel_class: TravelClassCode
    quota: Literal["GN", "TQ"] = "GN"
    passengers: list[PassengerInfo]
    seat_allocations: list[str]
    fare: FareBreakdown
    booked_at_iso: str
    cancelled_at_iso: str | None = None
    cancellation_id: str | None = None
    refund_amount: float | None = None


class CancellationQuote(BaseModel):
    """Pre-cancellation charge and net refund quote computed from Indian Railways-style slabs."""

    pnr: str
    booking_status: str
    train_number: str
    train_name: str
    origin_code: str
    destination_code: str
    travel_date_iso: str
    scheduled_departure_iso: str
    travel_class: TravelClassCode
    passengers_count: int
    hours_before_departure: float
    applicable_slab: str
    slab_rule_citation: str
    ticket_amount_paid: float
    refundable_fare_component: float
    non_refundable_convenience_fee: float
    cancellation_charge: float
    gst_on_cancellation: float
    total_deduction: float
    net_refund: float
    eligible_for_cancellation: bool = True
    ineligible_reason: str | None = None


class CancellationReceipt(BaseModel):
    """Finalized cancellation outcome after explicit user confirmation."""

    cancellation_id: str
    pnr: str
    previous_status: str
    new_status: Literal["CANCELLED"] = "CANCELLED"
    cancelled_at_iso: str
    seats_restored: int
    quote: CancellationQuote


class ChatRequest(BaseModel):
    """REST API request payload for a single conversational turn."""

    session_id: str = Field(default="default-session", min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=1000)


class ChatResponse(BaseModel):
    """REST API response payload containing assistant reply, dialogue state, and tool trace."""

    session_id: str
    turn_index: int
    reply: str
    intent: str
    intent_confidence: float
    active_flow: str | None
    awaiting_slot: str | None
    pending_confirmation: str | None
    dialogue_state: dict[str, Any]
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
