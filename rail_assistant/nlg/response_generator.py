"""Simple Grounded Response Generator for Railway Ticket Assistant.

Module Owner: Vishal Pandey (BITS ID: 2025aa05705 | GitHub: vatsavish-commits)
Formats responses directly from verified timetable, fare, and booking records.
"""

from __future__ import annotations

from rail_assistant.models.schemas import (
    BookingRecord,
    CancellationQuote,
    CancellationReceipt,
    FareBreakdown,
    RouteOption,
    StationCandidate,
)


class ResponseGenerator:
    """Formats clear, readable text responses from mock service outputs."""

    def format_greeting(self) -> str:
        return (
            "Hello! Welcome to the Railway Ticket Assistant (Group 175).\n\n"
            "You can ask me to:\n"
            "- Check train schedules and timings between stations\n"
            "- Resolve city names with multiple stations (Delhi, Mumbai, Bengaluru, Kolkata, Hyderabad, Chennai)\n"
            "- Calculate and compare ticket fares across classes (1A, 2A, 3A, CC, EC, SL)\n"
            "- Simulate ticket booking with seat allocation\n"
            "- Check PNR status or simulate ticket cancellation with applicable charges"
        )

    def format_out_of_scope(self) -> str:
        return (
            "I can only assist with railway timetable queries, fare calculations, "
            "station disambiguation, ticket booking, and PNR cancellation. "
            "I cannot process flights, hotels, cab bookings, or other non-railway requests."
        )

    def format_station_disambiguation(
        self,
        role_label: str,
        raw_query: str,
        cluster_name: str,
        candidates: list[StationCandidate],
    ) -> str:
        lines = [
            f"'{raw_query}' matches multiple stations in {cluster_name}.",
            f"Please choose your {role_label} station (reply with number, code, or station name):",
        ]
        for idx, cand in enumerate(candidates, start=1):
            lines.append(f"{idx}. {cand.name} ({cand.code}) - {cand.major_lines}")
        return "\n".join(lines)

    def format_schedule_and_fares(
        self,
        routes: list[RouteOption],
        travel_date_iso: str | None,
        fare_map: dict[str, list[FareBreakdown]] | None = None,
        pax_summary: str = "1 Adult",
    ) -> str:
        orig = f"{routes[0].origin_name} ({routes[0].origin_code})"
        dest = f"{routes[0].destination_name} ({routes[0].destination_code})"
        date_str = f" on {travel_date_iso}" if travel_date_iso else ""
        lines = [
            f"Found {len(routes)} train(s) from {orig} to {dest}{date_str} ({pax_summary}):"
        ]
        for idx, r in enumerate(routes, start=1):
            avail_text = ", ".join(
                f"{cls}: {r.seat_availability.get(cls, 0)} seats"
                for cls in r.available_classes
            )
            days_str = "Daily" if len(r.running_days) == 7 else "/".join(r.running_days)
            lines.append(
                f"\n{idx}. {r.train_number} - {r.train_name} ({r.train_type})\n"
                f"   - Timings: Dep {r.departure_time} -> Arr {r.arrival_time} "
                f"({r.duration_display}, {r.distance_km} km, Runs: {days_str})\n"
                f"   - Seats Available: {avail_text}"
            )
            if r.intermediate_stops:
                lines.append(f"   - Stops: {' -> '.join(r.intermediate_stops)}")
            if fare_map and r.train_number in fare_map:
                for fb in fare_map[r.train_number]:
                    lines.append(
                        f"   - Fare ({fb.travel_class} - {fb.class_full_name}): "
                        f"Rs.{fb.total_payable:,.2f} total "
                        f"(Base Rs.{fb.base_fare_per_adult:,.0f}/adult"
                        f"{f', Concession -Rs.{fb.concession_discount_total:,.0f}' if fb.concession_discount_total else ''}"
                        f", Res+SF Rs.{fb.reservation_charge_per_pax + fb.superfast_charge_per_pax:,.0f}/pax"
                        f", GST {fb.gst_rate_percent:.0f}% Rs.{fb.gst_amount:,.0f}"
                        f", Conv. Fee Rs.{fb.convenience_fee:,.2f})"
                    )
                    for note in fb.notes:
                        lines.append(f"     Note: {note}")

        lines.append(
            "\nYou can ask to compare other classes, change the date/passengers, or say 'Book option 1'."
        )
        return "\n".join(lines)

    def format_booking_confirmation_prompt(
        self,
        route: RouteOption,
        travel_date_iso: str,
        fare: FareBreakdown,
        passengers_desc: str,
        available_seats: int,
        correction_banner: str | None = None,
    ) -> str:
        lines: list[str] = []
        if correction_banner:
            lines.append(f"Updated State Applied: {correction_banner}\n")
        lines.extend(
            [
                "Please review and confirm your railway ticket booking:",
                f"- Train: {route.train_number} - {route.train_name} ({route.train_type})",
                f"- Route: {route.origin_name} ({route.origin_code}) -> {route.destination_name} ({route.destination_code}) ({route.distance_km} km)",
                f"- Date & Time: {travel_date_iso} | Dep {route.departure_time} -> Arr {route.arrival_time} ({route.duration_display})",
                f"- Class: {fare.travel_class} ({fare.class_full_name}) | Quota: {fare.quota} | Available: {available_seats} seats",
                f"- Passengers ({fare.total_passengers}): {passengers_desc}",
                f"- Fare Breakdown: Base Rs.{fare.base_fare_per_adult:,.2f} x {fare.total_passengers}"
                + (
                    f" (Concession -Rs.{fare.concession_discount_total:,.2f})"
                    if fare.concession_discount_total
                    else ""
                )
                + f", Charges Rs.{(fare.reservation_charge_per_pax + fare.superfast_charge_per_pax) * fare.total_passengers:,.2f}"
                + f", GST ({fare.gst_rate_percent:.0f}%) Rs.{fare.gst_amount:,.2f}, Convenience Fee Rs.{fare.convenience_fee:,.2f}",
                f"- Total Payable: Rs.{fare.total_payable:,.2f}",
                "\nReply 'Yes, confirm' to book, 'No' to cancel, or state any change (for example, 'make it Friday instead').",
            ]
        )
        return "\n".join(lines)

    def format_booking_receipt(
        self, record: BookingRecord, remaining_seats: int
    ) -> str:
        pax_rows = ", ".join(
            f"{p.name} ({p.age}y, {p.category}) [{seat}]"
            for p, seat in zip(record.passengers, record.seat_allocations)
        )
        return (
            f"Booking Confirmed!\n"
            f"- PNR: {record.pnr} | Status: {record.status}\n"
            f"- Train: {record.train_number} - {record.train_name}\n"
            f"- Route: {record.origin_name} ({record.origin_code}) -> {record.destination_name} ({record.destination_code})\n"
            f"- Date & Time: {record.travel_date_iso} | Dep {record.departure_time} -> Arr {record.arrival_time}\n"
            f"- Class: {record.travel_class} ({record.fare.class_full_name})\n"
            f"- Passengers & Seats: {pax_rows}\n"
            f"- Total Paid: Rs.{record.fare.total_payable:,.2f}\n"
            f"- Remaining Seats in {record.travel_class}: {remaining_seats} seats remaining"
        )

    def format_pnr_status(self, rec: BookingRecord) -> str:
        pax_rows = ", ".join(
            f"{p.name} ({p.age}y) [{seat}]"
            for p, seat in zip(rec.passengers, rec.seat_allocations)
        )
        extra = ""
        if rec.status == "CANCELLED":
            extra = (
                f"\n- Cancellation ID: {rec.cancellation_id} | "
                f"Refund Amount: Rs.{(rec.refund_amount or 0.0):,.2f}"
            )
        return (
            f"PNR Status Details - {rec.pnr}\n"
            f"- Status: {rec.status}\n"
            f"- Train: {rec.train_number} - {rec.train_name}\n"
            f"- Route: {rec.origin_name} ({rec.origin_code}) -> {rec.destination_name} ({rec.destination_code})\n"
            f"- Date & Departure: {rec.travel_date_iso} at {rec.departure_time}\n"
            f"- Class & Passengers ({len(rec.passengers)}): {rec.travel_class} | {pax_rows}\n"
            f"- Amount Paid: Rs.{rec.fare.total_payable:,.2f}"
            f"{extra}"
        )

    def format_cancellation_confirmation_prompt(self, quote: CancellationQuote) -> str:
        return (
            f"Cancellation Quote for PNR {quote.pnr}\n"
            f"- Train: {quote.train_number} {quote.train_name} ({quote.origin_code} -> {quote.destination_code})\n"
            f"- Departure: {quote.travel_date_iso} ({quote.hours_before_departure:.1f} hours remaining)\n"
            f"- Status & Class: {quote.booking_status} | Class {quote.travel_class} | {quote.passengers_count} passenger(s)\n"
            f"- Applicable Rule: {quote.applicable_slab} ({quote.slab_rule_citation})\n"
            f"- Amount Paid: Rs.{quote.ticket_amount_paid:,.2f}\n"
            f"- Non-Refundable Convenience Fee: Rs.{quote.non_refundable_convenience_fee:,.2f}\n"
            f"- Cancellation Fee: Rs.{quote.cancellation_charge:,.2f} + GST Rs.{quote.gst_on_cancellation:,.2f}\n"
            f"- Total Deduction: Rs.{quote.total_deduction:,.2f}\n"
            f"- Net Refund Amount: Rs.{quote.net_refund:,.2f}\n\n"
            f"Reply 'Yes, confirm' to cancel PNR {quote.pnr}, or 'No' to keep your ticket."
        )

    def format_cancellation_receipt(self, receipt: CancellationReceipt) -> str:
        q = receipt.quote
        return (
            f"Ticket Cancelled Successfully!\n"
            f"- Cancellation ID: {receipt.cancellation_id}\n"
            f"- PNR: {receipt.pnr} ({receipt.previous_status} -> {receipt.new_status})\n"
            f"- Applied Slab: {q.applicable_slab} ({q.slab_rule_citation})\n"
            f"- Total Deducted: Rs.{q.total_deduction:,.2f}\n"
            f"- Net Refund Initiated: Rs.{q.net_refund:,.2f}\n"
            f"- Inventory Update: {receipt.seats_restored} seat(s) restored to {q.travel_class}"
        )
