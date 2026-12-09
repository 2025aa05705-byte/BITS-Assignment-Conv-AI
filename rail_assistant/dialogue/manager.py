"""Multi-Turn Dialogue Manager & Tool Orchestration Pipeline.

Module Owner: Sourav Agarwal (BITS ID: 2025aa05978 | GitHub: hapsourav)
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from rail_assistant.dialogue.state import (
    ConversationTurn,
    DialogueState,
    InMemorySessionStore,
    PendingConfirmation,
)
from rail_assistant.dialogue.validator import SlotValidator
from rail_assistant.models.schemas import (
    ChatResponse,
    ExtractedEntities,
    FareBreakdown,
    RouteOption,
    StationResolution,
)
from rail_assistant.nlg.response_generator import ResponseGenerator
from rail_assistant.nlu.entity_extractor import EntityExtractor
from rail_assistant.nlu.intent_classifier import IntentClassifier
from rail_assistant.nlu.station_resolver import StationResolver
from rail_assistant.services.booking_service import BookingService, MockServiceError
from rail_assistant.services.fare_engine import FareEngine
from rail_assistant.services.timetable_service import TimetableService


class DialogueManager:
    """Coordinates NLU, multi-turn state tracking, validation, mock railway services, and NLG."""

    def __init__(
        self,
        session_store: InMemorySessionStore | None = None,
        station_resolver: StationResolver | None = None,
        intent_classifier: IntentClassifier | None = None,
        entity_extractor: EntityExtractor | None = None,
        timetable_service: TimetableService | None = None,
        fare_engine: FareEngine | None = None,
        booking_service: BookingService | None = None,
        response_generator: ResponseGenerator | None = None,
    ) -> None:
        self.sessions = session_store or InMemorySessionStore()
        self.station_resolver = station_resolver or StationResolver()
        self.intent_classifier = intent_classifier or IntentClassifier()
        self.entity_extractor = entity_extractor or EntityExtractor(self.station_resolver)
        self.timetable = timetable_service or TimetableService()
        self.fare_engine = fare_engine or FareEngine()
        self.booking_service = booking_service or BookingService(
            self.timetable, self.fare_engine
        )
        self.nlg = response_generator or ResponseGenerator()
        self.validator = SlotValidator()

    def process_turn(
        self,
        session_id: str,
        user_message: str,
        now_override: datetime | None = None,
    ) -> ChatResponse:
        """Process one conversational turn end-to-end and return structured response + state."""
        state = self.sessions.get_or_create(session_id)
        state.turn_count += 1
        state.last_corrections.clear()
        tool_calls: list[dict[str, Any]] = []

        pred = self.intent_classifier.predict(
            user_message,
            has_pending_confirmation=state.pending_confirmation is not None,
            has_active_flow=state.active_flow is not None,
        )
        entities = self.entity_extractor.extract(user_message, now_override=now_override)
        tool_calls.append(
            {
                "tool": "nlu_pipeline",
                "intent": pred.intent,
                "confidence": pred.confidence,
                "rule_override": pred.rule_override,
            }
        )

        try:
            reply, suggestions = self._dispatch(
                state=state,
                user_message=user_message,
                intent=pred.intent,
                entities=entities,
                tool_calls=tool_calls,
                now_override=now_override,
            )
        except MockServiceError as exc:
            reply = (
                f"**Service Unavailable:** {exc}\n\n"
                "Your conversation context has been preserved safely and **no booking or cancellation was committed**. "
                "Please retry your request in a moment."
            )
            suggestions = ["Retry last request", "Check PNR status", "Show train schedules"]

        state.history.append(
            ConversationTurn(
                turn_index=state.turn_count,
                user_message=user_message,
                intent=pred.intent,
                confidence=pred.confidence,
                assistant_reply=reply,
            )
        )
        return ChatResponse(
            session_id=session_id,
            turn_index=state.turn_count,
            reply=reply,
            intent=pred.intent,
            intent_confidence=pred.confidence,
            active_flow=state.active_flow,
            awaiting_slot=state.awaiting_slot,
            pending_confirmation=state.pending_confirmation.action_type
            if state.pending_confirmation
            else None,
            dialogue_state=state.to_public_dict(),
            tool_calls=tool_calls,
            suggestions=suggestions,
        )

    def _dispatch(
        self,
        state: DialogueState,
        user_message: str,
        intent: str,
        entities: ExtractedEntities,
        tool_calls: list[dict[str, Any]],
        now_override: datetime | None,
    ) -> tuple[str, list[str]]:
        # 0. Out-of-scope guard (unless user is directly answering a station/slot prompt with a valid station/number)
        if intent == "out_of_scope" and not self._looks_like_slot_answer(state, user_message, entities):
            return self.nlg.format_out_of_scope(), [
                "Trains from Delhi to Mumbai this Saturday",
                "Compare 2A and 3A fares from Howrah to New Delhi on Sunday",
                "Cancel PNR RLY204819",
            ]

        if intent == "greeting_help" and state.awaiting_slot is None and state.pending_confirmation is None:
            return self.nlg.format_greeting(), [
                "What trains run from Delhi to Mumbai this Saturday?",
                "Book 2 tickets on Mumbai Rajdhani from NDLS to MMCT",
                "Check status of PNR RLY102938",
                "Cancel my ticket with PNR RLY204819",
            ]

        # 1. Handle active station disambiguation reply FIRST before general intent switching
        if state.awaiting_slot in {"origin_disambiguation", "destination_disambiguation"}:
            # Allow user to abort or jump to an explicit PNR task if they clearly changed goal
            if intent in {"cancel_ticket", "check_pnr"} and entities.pnr:
                self._clear_disambiguation(state)
            else:
                resolved_turn = self._handle_disambiguation_reply(
                    state, user_message, entities, tool_calls
                )
                if resolved_turn is not None:
                    return resolved_turn
                # Station disambiguation succeeded! Continue into active flow execution below.

        # 2. Handle explicit confirmation / denial when a staged write action is pending
        if state.pending_confirmation is not None:
            if intent == "confirm_action" and not self._has_slot_modifications(entities):
                return self._commit_pending_action(
                    state, entities, tool_calls, now_override
                )
            if intent == "deny_action" and not self._has_slot_modifications(entities):
                aborted_type = state.pending_confirmation.action_type
                state.pending_confirmation = None
                state.awaiting_slot = None
                if aborted_type == "cancel_ticket":
                    return (
                        f"Understood — cancellation aborted. Your ticket **`{state.target_pnr}`** remains active and unchanged.",
                        ["Check status of PNR " + (state.target_pnr or "RLY204819"), "Search train schedules"],
                    )
                return (
                    "Understood — I have discarded the pending booking confirmation and **no seats were reserved**. "
                    "You can modify any travel details (date, class, train, passengers) or start a new inquiry.",
                    ["Change travel date to Friday", "Switch class to 2A", "Start a new search"],
                )

        # 3. Update active flow based on detected intent
        if intent in {"cancel_ticket", "check_pnr"}:
            state.active_flow = intent  # type: ignore[assignment]
            state.pending_confirmation = None
            self._clear_disambiguation(state)
        elif intent == "book_ticket":
            state.active_flow = "book_ticket"
        elif intent == "query_fare":
            if state.active_flow != "book_ticket" or entities.origin_resolution or len(entities.travel_classes) > 1:
                state.active_flow = "query_fare"
        elif intent == "query_schedule":
            if state.active_flow != "book_ticket" or entities.origin_resolution:
                state.active_flow = "query_schedule"
        elif state.active_flow is None:
            # Infer default flow from extracted entities
            if entities.pnr:
                state.active_flow = "check_pnr"
            elif entities.travel_classes:
                state.active_flow = "query_fare"
            else:
                state.active_flow = "query_schedule"

        # 4. Handle PNR flows (Check Status / Cancel Ticket)
        if state.active_flow in {"check_pnr", "cancel_ticket"}:
            return self._handle_pnr_flows(
                state, user_message, entities, tool_calls, now_override
            )

        # 5. Merge newly extracted journey entities into DialogueState (recording corrections!)
        date_err = self._merge_journey_entities(
            state, user_message, entities, tool_calls, now_override
        )
        if date_err:
            state.awaiting_slot = "travel_date"
            return date_err, ["Tomorrow", "This Saturday", "Next Monday"]

        # 6. Check if either endpoint requires metropolitan station disambiguation
        if state.awaiting_slot in {"origin_disambiguation", "destination_disambiguation"}:
            return self._prompt_current_disambiguation(state)

        # 7. Validate distinct origin & destination
        ep_err = self.validator.validate_endpoints(state.origin_code, state.destination_code)
        if ep_err:
            state.destination_code = None
            state.destination_name = None
            state.awaiting_slot = "destination"
            return ep_err, ["Mumbai Central (MMCT)", "Howrah Junction (HWH)", "MGR Chennai Central (MAS)"]

        # 8. Handle single-train timetable lookup without origin/destination (e.g., 'Stops and timings of 12954')
        if (
            state.active_flow == "query_schedule"
            and not state.origin_code
            and not state.destination_code
            and (state.selected_train_number or state.train_name_hint)
        ):
            train_info = self.timetable.get_train_details(
                state.selected_train_number, state.train_name_hint
            )
            if train_info:
                stops = self.timetable.get_train_stops(train_info["train_number"])
                tool_calls.append(
                    {"tool": "timetable_service.get_train_stops", "train_number": train_info["train_number"]}
                )
                stop_lines = "\n".join(
                    f"  - **{s.station_name} (`{s.station_code}`)**: Arr `{s.arrival or 'Origin'}` | "
                    f"Dep `{s.departure or 'Terminus'}` (Day +{s.day_offset}, {s.distance_km} km, Pf {s.platform})"
                    for s in stops
                )
                days = "Daily" if len(train_info["running_days"]) == 7 else "/".join(train_info["running_days"])
                return (
                    f"### Train Route & Schedule — `{train_info['train_number']}` {train_info['train_name']} (*{train_info['train_type']}*)\n"
                    f"- **Running Days:** {days} | **Classes:** {', '.join(f'`{c}`' for c in train_info['classes'])}\n"
                    f"- **Scheduled Stops:**\n{stop_lines}",
                    [f"Fare on {train_info['train_number']} in 3A", f"Book {train_info['train_number']}"],
                )

        # 9. Prompt for missing origin or destination
        if not state.origin_code:
            state.awaiting_slot = "origin"
            return (
                "Which **departure (origin) station** are you travelling from? (e.g., *New Delhi `NDLS`*, *KSR Bengaluru `SBC`*, *Howrah `HWH`*, or *CSMT*)",
                ["New Delhi (NDLS)", "KSR Bengaluru (SBC)", "Howrah (HWH)"],
            )
        if not state.destination_code:
            state.awaiting_slot = "destination"
            return (
                f"Travelling from **{state.origin_name} (`{state.origin_code}`)** — which **arrival (destination) station** would you like to go to?",
                ["Mumbai Central (MMCT)", "MGR Chennai Central (MAS)", "Pune Junction (PUNE)"],
            )

        # 10. Execute Schedule / Fare / Booking workflow
        if state.active_flow == "book_ticket":
            return self._execute_booking_flow(state, entities, tool_calls, now_override)
        return self._execute_inquiry_flow(state, entities, tool_calls)

    def _looks_like_slot_answer(
        self, state: DialogueState, user_message: str, entities: ExtractedEntities
    ) -> bool:
        if state.awaiting_slot is None:
            return False
        if entities.option_index is not None or entities.travel_date_iso or entities.travel_classes or entities.pnr or entities.passengers_count:
            return True
        res = self.station_resolver.resolve(user_message)
        return res.status != "unknown"

    @staticmethod
    def _has_slot_modifications(entities: ExtractedEntities) -> bool:
        return any(
            [
                entities.origin_resolution is not None,
                entities.destination_resolution is not None,
                entities.travel_date_iso is not None,
                bool(entities.travel_classes),
                entities.passengers_count is not None,
                entities.train_number is not None,
                entities.train_name_hint is not None,
                entities.quota == "TQ",
            ]
        )

    @staticmethod
    def _clear_disambiguation(state: DialogueState) -> None:
        if state.awaiting_slot in {"origin_disambiguation", "destination_disambiguation"}:
            state.awaiting_slot = None
        state.disambiguation_role = None
        state.disambiguation_raw_query = None
        state.disambiguation_cluster = None
        state.disambiguation_candidates.clear()
        state.queued_destination_resolution = None

    def _stage_disambiguation(
        self,
        state: DialogueState,
        role: Literal["origin", "destination"],
        res: StationResolution,
    ) -> None:
        state.awaiting_slot = f"{role}_disambiguation"
        state.disambiguation_role = role
        state.disambiguation_raw_query = res.raw_query
        state.disambiguation_cluster = res.cluster_name or res.raw_query
        state.disambiguation_candidates = list(res.candidates)

    def _prompt_current_disambiguation(
        self, state: DialogueState
    ) -> tuple[str, list[str]]:
        role_label = "departure (origin)" if state.disambiguation_role == "origin" else "arrival (destination)"
        prompt = self.nlg.format_station_disambiguation(
            role_label=role_label,
            raw_query=state.disambiguation_raw_query or "",
            cluster_name=state.disambiguation_cluster or "",
            candidates=state.disambiguation_candidates,
        )
        chips = [f"{c.name} ({c.code})" for c in state.disambiguation_candidates[:4]]
        return prompt, chips

    def _handle_disambiguation_reply(
        self,
        state: DialogueState,
        user_message: str,
        entities: ExtractedEntities,
        tool_calls: list[dict[str, Any]],
    ) -> tuple[str, list[str]] | None:
        """Resolve user answer to a pending station disambiguation prompt. Returns None once all endpoints are resolved."""
        # Case A: User provided both stations explicitly in reply ('NDLS to MMCT')
        if (
            entities.origin_resolution
            and entities.origin_resolution.status == "resolved"
            and entities.origin_resolution.station
            and entities.destination_resolution
            and entities.destination_resolution.status == "resolved"
            and entities.destination_resolution.station
        ):
            state.update_route_endpoint("origin", entities.origin_resolution.station)
            state.update_route_endpoint("destination", entities.destination_resolution.station)
            self._clear_disambiguation(state)
            return None

        chosen = self.station_resolver.resolve_from_candidates(
            user_message, state.disambiguation_candidates
        )
        tool_calls.append(
            {
                "tool": "station_resolver.resolve_from_candidates",
                "role": state.disambiguation_role,
                "user_reply": user_message,
                "resolved_code": chosen.code if chosen else None,
            }
        )
        if chosen is None:
            retry_msg, chips = self._prompt_current_disambiguation(state)
            return (
                f"I couldn't match **'{user_message.strip()}'** to one of the listed terminals.\n\n{retry_msg}",
                chips,
            )

        role = state.disambiguation_role or "origin"
        corr = state.update_route_endpoint(role, chosen)
        if corr:
            state.last_corrections.append(corr)

        # Check if destination was also queued for disambiguation (e.g., 'Delhi to Mumbai')
        if role == "origin" and state.queued_destination_resolution is not None:
            q_dest = state.queued_destination_resolution
            state.queued_destination_resolution = None
            if q_dest.status == "ambiguous":
                self._stage_disambiguation(state, "destination", q_dest)
                msg, chips = self._prompt_current_disambiguation(state)
                return (
                    f"Selected **{chosen.name} (`{chosen.code}`)** as departure station.\n\n{msg}",
                    chips,
                )
            if q_dest.status == "resolved" and q_dest.station:
                state.update_route_endpoint("destination", q_dest.station)

        self._clear_disambiguation(state)
        return None

    def _merge_journey_entities(
        self,
        state: DialogueState,
        user_message: str,
        entities: ExtractedEntities,
        tool_calls: list[dict[str, Any]],
        now_override: datetime | None,
    ) -> str | None:
        """Merge extracted entities into DialogueState and return any date validation error."""
        # Handle single-station reply when system specifically asked for missing origin or destination
        if (
            state.awaiting_slot in {"origin", "destination"}
            and entities.origin_resolution is None
            and entities.destination_resolution is None
        ):
            single_res = self.station_resolver.resolve(user_message)
            tool_calls.append(
                {
                    "tool": "station_resolver.resolve",
                    "slot": state.awaiting_slot,
                    "query": user_message,
                    "status": single_res.status,
                }
            )
            if single_res.status == "resolved" and single_res.station:
                role: Literal["origin", "destination"] = state.awaiting_slot  # type: ignore[assignment]
                corr = state.update_route_endpoint(role, single_res.station)
                if corr:
                    state.last_corrections.append(corr)
                state.awaiting_slot = None
            elif single_res.status == "ambiguous":
                role = state.awaiting_slot  # type: ignore[assignment]
                self._stage_disambiguation(state, role, single_res)

        # Handle extracted origin & destination
        orig_res = entities.origin_resolution
        dest_res = entities.destination_resolution

        if orig_res is not None:
            tool_calls.append(
                {
                    "tool": "station_resolver.resolve",
                    "role": "origin",
                    "query": orig_res.raw_query,
                    "status": orig_res.status,
                }
            )
            if orig_res.status == "resolved" and orig_res.station:
                corr = state.update_route_endpoint("origin", orig_res.station)
                if corr:
                    state.last_corrections.append(corr)
            elif orig_res.status == "ambiguous":
                self._stage_disambiguation(state, "origin", orig_res)
                if dest_res is not None:
                    state.queued_destination_resolution = dest_res
                dest_res = None  # Defer destination until origin is disambiguated

        if dest_res is not None:
            tool_calls.append(
                {
                    "tool": "station_resolver.resolve",
                    "role": "destination",
                    "query": dest_res.raw_query,
                    "status": dest_res.status,
                }
            )
            if dest_res.status == "resolved" and dest_res.station:
                corr = state.update_route_endpoint("destination", dest_res.station)
                if corr:
                    state.last_corrections.append(corr)
            elif dest_res.status == "ambiguous":
                self._stage_disambiguation(state, "destination", dest_res)

        # Date validation & update
        if entities.date_error:
            return f"**Invalid Travel Date:** {entities.date_error} Please enter today or a valid upcoming date."
        if entities.travel_date_iso:
            d_err = self.validator.validate_travel_date(
                entities.travel_date_iso, now_override=now_override
            )
            if d_err:
                return f"**Invalid Travel Date:** {d_err}"
            corr = state.update_date(entities.travel_date_iso)
            if corr:
                state.last_corrections.append(corr)
            if state.awaiting_slot == "travel_date":
                state.awaiting_slot = None

        # Time of day
        if entities.time_of_day:
            if state.time_of_day and state.time_of_day != entities.time_of_day:
                state.last_corrections.append(
                    f"Time preference updated from `{state.time_of_day}` to `{entities.time_of_day}`"
                )
            state.time_of_day = entities.time_of_day

        # Quota
        if entities.quota == "TQ" and state.quota != "TQ":
            state.quota = "TQ"
            state.pending_confirmation = None
        elif "general quota" in user_message.lower() and state.quota != "GN":
            state.quota = "GN"
            state.pending_confirmation = None

        # Travel classes
        if entities.travel_classes:
            corr = state.update_classes(entities.travel_classes)
            if corr:
                state.last_corrections.append(corr)
            if state.awaiting_slot == "travel_class":
                state.awaiting_slot = None

        # Passengers
        if entities.passengers_count is not None:
            p_err = self.validator.validate_passenger_count(entities.passengers_count)
            if p_err:
                return f"**Invalid Passenger Count:** {p_err}"
            corr = state.update_passengers(
                adults=entities.adults_count or 0,
                seniors=entities.seniors_count or 0,
                children=entities.children_count or 0,
                named=entities.passenger_names or None,
            )
            if corr:
                state.last_corrections.append(corr)
            if state.awaiting_slot == "passengers":
                state.awaiting_slot = None
        elif entities.passenger_names:
            # Named passengers given without explicit count phrase
            adults = sum(1 for p in entities.passenger_names if p.category == "adult")
            seniors = sum(1 for p in entities.passenger_names if p.category == "senior")
            children = sum(1 for p in entities.passenger_names if p.category == "child")
            corr = state.update_passengers(
                adults=adults,
                seniors=seniors,
                children=children,
                named=entities.passenger_names,
            )
            if corr:
                state.last_corrections.append(corr)
            if state.awaiting_slot == "passengers":
                state.awaiting_slot = None

        # Train selection by option index, explicit train number, or train name hint
        if entities.train_number:
            if state.selected_train_number and state.selected_train_number != entities.train_number:
                state.last_corrections.append(
                    f"Selected train updated from `{state.selected_train_number}` to `{entities.train_number}`"
                )
                state.pending_confirmation = None
            state.selected_train_number = entities.train_number
            state.train_name_hint = None
            if state.awaiting_slot == "train_selection":
                state.awaiting_slot = None
        elif entities.train_name_hint:
            if state.train_name_hint != entities.train_name_hint:
                state.train_name_hint = entities.train_name_hint
                state.selected_train_number = None
                state.pending_confirmation = None
            if state.awaiting_slot == "train_selection":
                state.awaiting_slot = None
        elif entities.option_index is not None and state.offered_routes:
            idx = entities.option_index - 1
            if 0 <= idx < len(state.offered_routes):
                picked = state.offered_routes[idx]
                state.selected_train_number = picked.train_number
                state.train_name_hint = None
                state.pending_confirmation = None
                if state.awaiting_slot == "train_selection":
                    state.awaiting_slot = None

        return None

    def _execute_inquiry_flow(
        self,
        state: DialogueState,
        entities: ExtractedEntities,
        tool_calls: list[dict[str, Any]],
    ) -> tuple[str, list[str]]:
        """Execute schedule and/or itemized fare inquiry using TimetableService & FareEngine."""
        assert state.origin_code and state.destination_code
        routes = self.timetable.search_routes(
            origin_code=state.origin_code,
            destination_code=state.destination_code,
            travel_date_iso=state.travel_date_iso,
            time_of_day=state.time_of_day,
            train_number=state.selected_train_number,
            train_name_hint=state.train_name_hint,
        )
        tool_calls.append(
            {
                "tool": "timetable_service.search_routes",
                "origin": state.origin_code,
                "destination": state.destination_code,
                "travel_date": state.travel_date_iso,
                "time_of_day": state.time_of_day,
                "train_filter": state.selected_train_number or state.train_name_hint,
                "matches": len(routes),
            }
        )

        # Relax time_of_day or train_name_hint if too restrictive, explaining clearly
        if not routes and (state.time_of_day or state.train_name_hint or state.selected_train_number):
            all_day_routes = self.timetable.search_routes(
                origin_code=state.origin_code,
                destination_code=state.destination_code,
                travel_date_iso=state.travel_date_iso,
            )
            if all_day_routes:
                state.offered_routes = all_day_routes
                filter_desc = state.selected_train_number or state.train_name_hint or state.time_of_day
                fare_map = self._build_fare_map(state, all_day_routes, tool_calls)
                listing = self.nlg.format_schedule_and_fares(
                    routes=all_day_routes,
                    travel_date_iso=state.travel_date_iso,
                    fare_map=fare_map,
                    pax_summary=state.passenger_summary(),
                )
                return (
                    f"No train matching **`{filter_desc}`** operates between `{state.origin_code}` and `{state.destination_code}`"
                    + (f" on **{state.travel_date_iso}**" if state.travel_date_iso else "")
                    + f". Here are the available trains on that route:\n\n{listing}",
                    ["Book option 1", "Compare 2A and 3A fares"],
                )

        if not routes:
            return self._format_no_route_message(state, tool_calls)

        state.offered_routes = routes
        state.awaiting_slot = None

        # Check if user asked for a specific class that none of the matched trains offer
        if len(state.queried_classes) == 1:
            req_cls = state.queried_classes[0]
            if all(req_cls not in r.available_classes for r in routes):
                all_corridor = self.timetable.search_routes(
                    origin_code=state.origin_code,
                    destination_code=state.destination_code,
                    travel_date_iso=state.travel_date_iso,
                )
                err_msg = self.validator.validate_class_on_route(
                    routes[0], req_cls, alternative_routes=all_corridor
                )
                if err_msg:
                    return err_msg, [
                        f"Compare {', '.join(routes[0].available_classes)} fares",
                        "Show all trains on this route",
                    ]

        need_fares = (
            state.active_flow == "query_fare"
            or bool(state.queried_classes)
        )
        fare_map = self._build_fare_map(state, routes, tool_calls) if need_fares else None

        reply = self.nlg.format_schedule_and_fares(
            routes=routes,
            travel_date_iso=state.travel_date_iso,
            fare_map=fare_map,
            pax_summary=state.passenger_summary(),
        )
        if state.last_corrections:
            banner = "; ".join(state.last_corrections)
            reply = f"**Updated Context Applied:** {banner}\n\n{reply}"

        chips = [
            f"Book option 1 in {routes[0].available_classes[-1]}",
            f"Compare {' and '.join(routes[0].available_classes[:2])} fares",
            "Change travel date to Sunday",
        ]
        return reply, chips

    def _build_fare_map(
        self,
        state: DialogueState,
        routes: list[RouteOption],
        tool_calls: list[dict[str, Any]],
    ) -> dict[str, list[FareBreakdown]]:
        fare_map: dict[str, list[FareBreakdown]] = {}
        for r in routes:
            target_cls = (
                [c for c in state.queried_classes if c in r.available_classes]
                if state.queried_classes
                else list(r.available_classes[:3])
            )
            if not target_cls:
                target_cls = list(r.available_classes[:2])
            fare_map[r.train_number] = self.fare_engine.compare_classes(
                route=r,
                classes=target_cls,
                adults=state.adults_count,
                seniors=state.seniors_count,
                children=state.children_count,
                quota=state.quota,
            )
        tool_calls.append(
            {
                "tool": "fare_engine.compare_classes",
                "trains_quoted": list(fare_map.keys()),
                "classes": state.queried_classes or "auto",
                "passengers": state.passenger_summary(),
            }
        )
        return fare_map

    def _execute_booking_flow(
        self,
        state: DialogueState,
        entities: ExtractedEntities,
        tool_calls: list[dict[str, Any]],
        now_override: datetime | None,
    ) -> tuple[str, list[str]]:
        """Guide user through slot filling, validation, and pre-booking confirmation."""
        assert state.origin_code and state.destination_code

        # 1. Travel date is mandatory before checking weekday availability & seat inventory
        if not state.travel_date_iso:
            state.awaiting_slot = "travel_date"
            return (
                f"What **date of travel** would you like to book from **{state.origin_name} (`{state.origin_code}`)** "
                f"to **{state.destination_name} (`{state.destination_code}`)**? (e.g., *tomorrow*, *this Saturday*, or *2026-12-15*)",
                ["Tomorrow", "This Friday", "This Saturday"],
            )

        # 2. Search routes operating on the requested date
        all_date_routes = self.timetable.search_routes(
            origin_code=state.origin_code,
            destination_code=state.destination_code,
            travel_date_iso=state.travel_date_iso,
        )
        filtered_routes = self.timetable.search_routes(
            origin_code=state.origin_code,
            destination_code=state.destination_code,
            travel_date_iso=state.travel_date_iso,
            time_of_day=state.time_of_day,
            train_number=state.selected_train_number,
            train_name_hint=state.train_name_hint,
        )
        tool_calls.append(
            {
                "tool": "timetable_service.search_routes",
                "origin": state.origin_code,
                "destination": state.destination_code,
                "travel_date": state.travel_date_iso,
                "selected_train": state.selected_train_number or state.train_name_hint,
                "matches": len(filtered_routes),
            }
        )

        if not filtered_routes:
            if all_date_routes and (state.selected_train_number or state.train_name_hint):
                bad_train = state.selected_train_number or state.train_name_hint
                alts = self.timetable.suggest_alternate_dates(
                    origin_code=state.origin_code,
                    destination_code=state.destination_code,
                    requested_date_iso=state.travel_date_iso,
                    train_number=state.selected_train_number,
                    train_name_hint=state.train_name_hint,
                )
                state.offered_routes = all_date_routes
                state.selected_train_number = None
                state.train_name_hint = None
                state.awaiting_slot = "train_selection"
                alt_dates_str = (
                    f" (`{bad_train}` next operates on: "
                    + ", ".join(f"**{d}** ({wd})" for d, wd in alts)
                    + ")"
                    if alts
                    else ""
                )
                listing = self.nlg.format_schedule_and_fares(
                    routes=all_date_routes,
                    travel_date_iso=state.travel_date_iso,
                    pax_summary=state.passenger_summary(),
                )
                return (
                    f"Train **`{bad_train}`** does not operate on **{state.travel_date_iso}**{alt_dates_str}.\n\n"
                    f"You can either change your date or choose one of the trains running on **{state.travel_date_iso}**:\n\n{listing}",
                    ["Book option 1"] + ([f"Change date to {alts[0][0]}"] if alts else []),
                )
            return self._format_no_route_message(state, tool_calls)

        state.offered_routes = filtered_routes

        # 3. Disambiguate train choice if multiple trains match and user hasn't picked one
        if len(filtered_routes) > 1 and not state.selected_train_number:
            state.awaiting_slot = "train_selection"
            fare_map = self._build_fare_map(state, filtered_routes, tool_calls) if state.selected_class else None
            listing = self.nlg.format_schedule_and_fares(
                routes=filtered_routes,
                travel_date_iso=state.travel_date_iso,
                fare_map=fare_map,
                pax_summary=state.passenger_summary(),
            )
            return (
                f"Multiple trains are available on **{state.travel_date_iso}**. Please **select a train** (e.g., *'Option 1'* or train number):\n\n{listing}",
                [f"Option {i+1} ({r.train_number})" for i, r in enumerate(filtered_routes[:3])],
            )

        chosen_route = filtered_routes[0]
        state.selected_train_number = chosen_route.train_number

        # 4. Ask for travel class if missing
        if not state.selected_class:
            state.awaiting_slot = "travel_class"
            class_fares = self.fare_engine.compare_classes(
                route=chosen_route,
                adults=state.adults_count,
                seniors=state.seniors_count,
                children=state.children_count,
                quota=state.quota,
            )
            opts = " | ".join(
                f"**`{fb.travel_class}`** ({fb.class_full_name}: Rs.{fb.total_payable:,.0f}, "
                f"{chosen_route.seat_availability.get(fb.travel_class, 0)} seats)"
                for fb in class_fares
            )
            return (
                f"Which **travel class** would you like on **`{chosen_route.train_number}` {chosen_route.train_name}** "
                f"({state.travel_date_iso})?\n\nAvailable classes for {state.passenger_summary()}: {opts}",
                [cls for cls in chosen_route.available_classes],
            )

        # 5. Validate selected class is offered on chosen train
        cls_err = self.validator.validate_class_on_route(
            chosen_route, state.selected_class, alternative_routes=all_date_routes
        )
        if cls_err:
            state.selected_class = None
            state.awaiting_slot = "travel_class"
            return cls_err, list(chosen_route.available_classes)

        # 6. Ask passenger count if never explicitly stated by user
        if not state.passenger_Count_explicit:
            state.awaiting_slot = "passengers"
            return (
                f"How many **passengers** are travelling in **`{state.selected_class}`** on **`{chosen_route.train_number}` {chosen_route.train_name}**? "
                "(e.g., *'2 adults'*, *'2 adults and 1 senior citizen'*, up to 6 passengers per PNR)",
                ["1 adult", "2 adults", "2 adults and 1 senior citizen"],
            )

        # 7. Validate live seat inventory against requested passenger count
        seat_err = self.validator.validate_seat_availability(
            route=chosen_route,
            selected_class=state.selected_class,
            passengers_needed=state.total_passengers,
            all_routes_on_date=all_date_routes,
        )
        if seat_err:
            state.pending_confirmation = None
            state.awaiting_slot = "travel_class"
            return seat_err, [
                c
                for c in chosen_route.available_classes
                if chosen_route.seat_availability.get(c, 0) >= state.total_passengers
            ] or ["Show alternate trains"]

        # 8. Compute exact itemized fare & stage pre-booking confirmation
        fare = self.fare_engine.calculate_fare(
            train_number=chosen_route.train_number,
            train_name=chosen_route.train_name,
            train_type=chosen_route.train_type,
            distance_km=chosen_route.distance_km,
            travel_class=state.selected_class,
            adults=state.adults_count,
            seniors=state.seniors_count,
            children=state.children_count,
            quota=state.quota,
        )
        tool_calls.append(
            {
                "tool": "fare_engine.calculate_fare",
                "train_number": chosen_route.train_number,
                "travel_class": state.selected_class,
                "passengers": state.total_passengers,
                "total_payable": fare.total_payable,
            }
        )

        pax_list = state.build_passenger_list()
        state.pending_confirmation = PendingConfirmation(
            action_type="book_ticket",
            route=chosen_route,
            travel_date_iso=state.travel_date_iso,
            travel_class=state.selected_class,
            passengers=pax_list,
            quota=fare.quota,
            fare=fare,
        )
        state.awaiting_slot = "confirmation"

        pax_desc = ", ".join(f"{p.name} ({p.age}y, {p.category})" for p in pax_list)
        correction_banner = "; ".join(state.last_corrections) if state.last_corrections else None
        prompt = self.nlg.format_booking_confirmation_prompt(
            route=chosen_route,
            travel_date_iso=state.travel_date_iso,
            fare=fare,
            passengers_desc=pax_desc,
            available_seats=chosen_route.seat_availability.get(state.selected_class, 0),
            correction_banner=correction_banner,
        )
        return prompt, ["Yes, confirm", "Actually make it Friday instead", "No, abort"]

    def _handle_pnr_flows(
        self,
        state: DialogueState,
        user_message: str,
        entities: ExtractedEntities,
        tool_calls: list[dict[str, Any]],
        now_override: datetime | None,
    ) -> tuple[str, list[str]]:
        """Handle PNR status lookup and slab-based ticket cancellation quotes."""
        if entities.pnr:
            state.target_pnr = entities.pnr
        elif (
            not state.target_pnr
            and state.last_booked_pnr
            and ("just booked" in user_message.lower() or "my ticket" in user_message.lower())
        ):
            state.target_pnr = state.last_booked_pnr

        if not state.target_pnr:
            state.awaiting_slot = "pnr"
            action_word = "cancel" if state.active_flow == "cancel_ticket" else "check"
            return (
                f"Please provide your **PNR number** to {action_word} (for example: `RLY102938`, `RLY204819`, `RLY309451`, `RLY418720`, or `RLY527604`).",
                ["RLY204819", "RLY102938", "RLY527604"],
            )

        state.awaiting_slot = None
        pnr = state.target_pnr

        if state.active_flow == "check_pnr":
            rec = self.booking_service.get_booking(
                pnr, simulate_error=entities.simulate_service_error
            )
            tool_calls.append(
                {
                    "tool": "booking_service.get_booking",
                    "pnr": pnr,
                    "found": rec is not None,
                }
            )
            if rec is None:
                state.target_pnr = None
                return (
                    f"**PNR Not Found:** No synthetic reservation exists for **`{pnr}`**.\n\n"
                    "Please verify the 9-character PNR code (sample seeded PNRs include `RLY102938`, `RLY204819`, `RLY309451`, `RLY418720`, `RLY527604`).",
                    ["Check PNR RLY102938", "Check PNR RLY204819"],
                )
            chips = (
                [f"Cancel PNR {rec.pnr}", "Search train schedules"]
                if rec.status != "CANCELLED"
                else ["Search train schedules", "Check PNR RLY102938"]
            )
            return self.nlg.format_pnr_status(rec), chips

        # Cancel ticket flow -> compute slab quote & stage confirmation
        try:
            quote = self.booking_service.quote_cancellation(
                pnr,
                now_override=now_override,
                simulate_error=entities.simulate_service_error,
            )
        except KeyError:
            tool_calls.append(
                {"tool": "booking_service.quote_cancellation", "pnr": pnr, "error": "not_found"}
            )
            state.target_pnr = None
            return (
                f"**PNR Not Found:** Cannot cancel **`{pnr}`** because no matching booking record exists. "
                "Please double-check the PNR number.",
                ["Cancel PNR RLY204819", "Cancel PNR RLY102938"],
            )

        tool_calls.append(
            {
                "tool": "booking_service.quote_cancellation",
                "pnr": pnr,
                "eligible": quote.eligible_for_cancellation,
                "slab": quote.applicable_slab,
                "net_refund": quote.net_refund,
            }
        )

        if not quote.eligible_for_cancellation:
            return (
                f"**Cancellation Not Permitted:** {quote.ineligible_reason}",
                ["Check PNR RLY102938", "Search train schedules"],
            )

        state.pending_confirmation = PendingConfirmation(
            action_type="cancel_ticket",
            pnr=pnr,
            cancellation_quote=quote,
        )
        state.awaiting_slot = "confirmation"
        return (
            self.nlg.format_cancellation_confirmation_prompt(quote),
            ["Yes, confirm", "No, keep my ticket active"],
        )

    def _commit_pending_action(
        self,
        state: DialogueState,
        entities: ExtractedEntities,
        tool_calls: list[dict[str, Any]],
        now_override: datetime | None,
    ) -> tuple[str, list[str]]:
        """Execute confirmed booking or confirmed cancellation against BookingService."""
        pending = state.pending_confirmation
        assert pending is not None

        if pending.action_type == "book_ticket":
            assert pending.route and pending.travel_date_iso and pending.travel_class
            record = self.booking_service.create_booking(
                route=pending.route,
                travel_date_iso=pending.travel_date_iso,
                travel_class=pending.travel_class,
                passengers=pending.passengers,
                quota=pending.quota,
                now_override=now_override,
                simulate_error=entities.simulate_service_error,
            )
            remaining = self.timetable.get_available_seats(
                record.train_number, record.travel_date_iso, record.travel_class
            )
            tool_calls.append(
                {
                    "tool": "booking_service.create_booking",
                    "pnr": record.pnr,
                    "train_number": record.train_number,
                    "travel_class": record.travel_class,
                    "total_paid": record.fare.total_payable,
                    "remaining_seats": remaining,
                }
            )
            state.last_booked_pnr = record.pnr
            state.target_pnr = record.pnr
            state.pending_confirmation = None
            state.awaiting_slot = None
            state.active_flow = None
            return (
                self.nlg.format_booking_receipt(record, remaining),
                [
                    f"Check status of PNR {record.pnr}",
                    f"Cancel PNR {record.pnr}",
                    "Search another route",
                ],
            )

        # Commit cancellation
        assert pending.pnr
        receipt = self.booking_service.execute_cancellation(
            pending.pnr,
            now_override=now_override,
            simulate_error=entities.simulate_service_error,
        )
        tool_calls.append(
            {
                "tool": "booking_service.execute_cancellation",
                "pnr": receipt.pnr,
                "cancellation_id": receipt.cancellation_id,
                "net_refund": receipt.quote.net_refund,
                "seats_restored": receipt.seats_restored,
            }
        )
        state.pending_confirmation = None
        state.awaiting_slot = None
        state.active_flow = None
        return (
            self.nlg.format_cancellation_receipt(receipt),
            [
                f"Check status of PNR {receipt.pnr}",
                "Search train schedules",
            ],
        )

    def _format_no_route_message(
        self, state: DialogueState, tool_calls: list[dict[str, Any]]
    ) -> tuple[str, list[str]]:
        assert state.origin_code and state.destination_code
        if state.travel_date_iso:
            alts = self.timetable.suggest_alternate_dates(
                origin_code=state.origin_code,
                destination_code=state.destination_code,
                requested_date_iso=state.travel_date_iso,
            )
            tool_calls.append(
                {
                    "tool": "timetable_service.suggest_alternate_dates",
                    "requested_date": state.travel_date_iso,
                    "suggestions": alts,
                }
            )
            if alts:
                alt_str = ", ".join(f"**{d}** ({wd})" for d, wd in alts)
                return (
                    f"No direct trains operate from **{state.origin_name} (`{state.origin_code}`)** to "
                    f"**{state.destination_name} (`{state.destination_code}`)** on **{state.travel_date_iso}**.\n\n"
                    f"However, direct service is available on upcoming dates: {alt_str}. Would you like to switch to one of those dates?",
                    [f"Change date to {d}" for d, _ in alts],
                )

        return (
            f"No direct train service was found in the sample timetable between **{state.origin_name} (`{state.origin_code}`)** "
            f"and **{state.destination_name} (`{state.destination_code}`)**.\n\n"
            "Try major connected corridors such as `NDLS ↔ MMCT`, `NZM ↔ MMCT`, `NDLS ↔ CSMT`, `NDLS ↔ HWH`, "
            "`SBC ↔ MAS`, `CSMT ↔ PUNE`, `NDLS ↔ JP`, `SC ↔ NZM`, `MMCT ↔ ADI`, or `ANVT ↔ PNBE`.",
            [
                "Trains from New Delhi to Mumbai Central",
                "Trains from KSR Bengaluru to Chennai Central",
                "Trains from Howrah to New Delhi",
            ],
        )
