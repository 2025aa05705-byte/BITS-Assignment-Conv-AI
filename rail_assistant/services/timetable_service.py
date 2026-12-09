"""Multi-Stop Railway Timetable Retrieval & Segment Schedule Search Service.

Module Owner: Sagar Konde (BITS ID: 2025aa05923 | GitHub: coderwings)
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from rail_assistant.config import DATA_DIR
from rail_assistant.models.schemas import RouteOption, TrainStop

WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


class TimetableService:
    """Searches multi-stop synthetic timetables, computes segment durations, and tracks inventory."""

    def __init__(
        self,
        timetable_path: Path | None = None,
        stations_path: Path | None = None,
    ) -> None:
        self.timetable_path = timetable_path or (DATA_DIR / "timetable.json")
        self.stations_path = stations_path or (DATA_DIR / "stations.json")
        raw_tt = json.loads(self.timetable_path.read_text(encoding="utf-8"))
        raw_st = json.loads(self.stations_path.read_text(encoding="utf-8"))

        self.station_names: dict[str, str] = {
            s["code"].upper(): s["name"] for s in raw_st["stations"]
        }
        self.trains: list[dict[str, Any]] = raw_tt["trains"]
        self.trains_by_number: dict[str, dict[str, Any]] = {
            t["train_number"]: t for t in self.trains
        }
        # Dynamic per-(train_number, date_iso, class_code) seat deltas applied by BookingService
        self._inventory_deltas: dict[tuple[str, str, str], int] = {}

    @staticmethod
    def _hhmm_to_minutes(hhmm: str) -> int:
        hh, mm = hhmm.split(":")
        return int(hh) * 60 + int(mm)

    @staticmethod
    def _matches_time_of_day(hhmm: str, bucket: str | None) -> bool:
        if not bucket:
            return True
        mins = TimetableService._hhmm_to_minutes(hhmm)
        if bucket == "morning":
            return 300 <= mins < 720
        if bucket == "afternoon":
            return 720 <= mins < 1020
        if bucket == "evening":
            return 1020 <= mins < 1260
        if bucket == "night":
            return mins >= 1260 or mins < 300
        return True

    def get_available_seats(
        self, train_number: str, travel_date_iso: str | None, travel_class: str
    ) -> int:
        train = self.trains_by_number.get(train_number)
        if not train:
            return 0
        base = int(train["base_inventory"].get(travel_class, 0))
        date_key = travel_date_iso or "DEFAULT"
        delta = self._inventory_deltas.get((train_number, date_key, travel_class), 0)
        return max(0, base + delta)

    def adjust_inventory(
        self, train_number: str, travel_date_iso: str, travel_class: str, delta: int
    ) -> int:
        """Adjust live seat inventory (negative for booking, positive for cancellation)."""
        key = (train_number, travel_date_iso, travel_class)
        self._inventory_deltas[key] = self._inventory_deltas.get(key, 0) + delta
        return self.get_available_seats(train_number, travel_date_iso, travel_class)

    def reset_inventory(self) -> None:
        self._inventory_deltas.clear()

    def get_train_details(
        self, train_number: str | None = None, name_hint: str | None = None
    ) -> dict[str, Any] | None:
        if train_number and train_number in self.trains_by_number:
            return self.trains_by_number[train_number]
        if name_hint:
            low = name_hint.lower().strip()
            for train in self.trains:
                if low in train["train_name"].lower():
                    return train
        return None

    def get_train_stops(self, train_number: str) -> list[TrainStop]:
        train = self.trains_by_number.get(train_number)
        if not train:
            return []
        return [
            TrainStop(
                station_code=s["station_code"],
                station_name=self.station_names.get(
                    s["station_code"], s["station_code"]
                ),
                arrival=s.get("arrival"),
                departure=s.get("departure"),
                day_offset=int(s.get("day_offset", 0)),
                distance_km=int(s.get("distance_km", 0)),
                platform=str(s.get("platform", "1")),
            )
            for s in train["stops"]
        ]

    def search_routes(
        self,
        origin_code: str,
        destination_code: str,
        travel_date_iso: str | None = None,
        time_of_day: str | None = None,
        train_number: str | None = None,
        train_name_hint: str | None = None,
        include_non_running: bool = False,
    ) -> list[RouteOption]:
        """Search valid train route segments where origin precedes destination."""
        orig = origin_code.upper()
        dest = destination_code.upper()
        if orig == dest:
            return []

        boarding_date: date | None = (
            date.fromisoformat(travel_date_iso) if travel_date_iso else None
        )
        results: list[RouteOption] = []

        for train in self.trains:
            if train_number and train["train_number"] != train_number:
                continue
            if train_name_hint and train_name_hint.lower() not in train["train_name"].lower():
                continue

            stops = train["stops"]
            orig_idx = next(
                (i for i, s in enumerate(stops) if s["station_code"] == orig), None
            )
            dest_idx = next(
                (i for i, s in enumerate(stops) if s["station_code"] == dest), None
            )
            if orig_idx is None or dest_idx is None or orig_idx >= dest_idx:
                continue

            orig_stop = stops[orig_idx]
            dest_stop = stops[dest_idx]
            dep_time = orig_stop.get("departure")
            arr_time = dest_stop.get("arrival")
            if not dep_time or not arr_time:
                continue

            if not self._matches_time_of_day(dep_time, time_of_day):
                continue

            # Account for intermediate boarding day_offset when checking train's origin running day
            dep_day_offset = int(orig_stop.get("day_offset", 0))
            arr_day_offset = int(dest_stop.get("day_offset", 0))
            runs_on_date = True
            if boarding_date is not None:
                origin_departure_date = boarding_date - timedelta(days=dep_day_offset)
                wd_name = WEEKDAY_NAMES[origin_departure_date.weekday()]
                runs_on_date = wd_name in train["running_days"]
                if not runs_on_date and not include_non_running:
                    continue

            duration_mins = (
                (arr_day_offset - dep_day_offset) * 1440
                + self._hhmm_to_minutes(arr_time)
                - self._hhmm_to_minutes(dep_time)
            )
            hours, mins = divmod(duration_mins, 60)
            distance_km = int(dest_stop["distance_km"]) - int(orig_stop["distance_km"])

            seat_avail = {
                cls: self.get_available_seats(
                    train["train_number"], travel_date_iso, cls
                )
                for cls in train["classes"]
            }
            inter_stops = [
                f"{self.station_names.get(s['station_code'], s['station_code'])} ({s['station_code']})"
                for s in stops[orig_idx + 1 : dest_idx]
            ]

            results.append(
                RouteOption(
                    train_number=train["train_number"],
                    train_name=train["train_name"],
                    train_type=train["train_type"],
                    origin_code=orig,
                    origin_name=self.station_names.get(orig, orig),
                    destination_code=dest,
                    destination_name=self.station_names.get(dest, dest),
                    departure_time=dep_time,
                    arrival_time=arr_time,
                    departure_day_offset=dep_day_offset,
                    arrival_day_offset=arr_day_offset,
                    duration_minutes=duration_mins,
                    duration_display=f"{hours}h {mins:02d}m",
                    distance_km=distance_km,
                    running_days=list(train["running_days"]),
                    runs_on_requested_date=runs_on_date,
                    available_classes=list(train["classes"]),
                    seat_availability=seat_avail,
                    intermediate_stops=inter_stops,
                )
            )

        results.sort(key=lambda r: self._hhmm_to_minutes(r.departure_time))
        return results

    def suggest_alternate_dates(
        self,
        origin_code: str,
        destination_code: str,
        requested_date_iso: str,
        train_number: str | None = None,
        train_name_hint: str | None = None,
        horizon_days: int = 6,
    ) -> list[tuple[str, str]]:
        """Find upcoming dates within horizon_days when matching trains actually operate."""
        req = date.fromisoformat(requested_date_iso)
        suggestions: list[tuple[str, str]] = []
        for offset in range(1, horizon_days + 1):
            cand_date = req + timedelta(days=offset)
            cand_iso = cand_date.isoformat()
            matches = self.search_routes(
                origin_code=origin_code,
                destination_code=destination_code,
                travel_date_iso=cand_iso,
                train_number=train_number,
                train_name_hint=train_name_hint,
                include_non_running=False,
            )
            if matches:
                wd = WEEKDAY_NAMES[cand_date.weekday()]
                suggestions.append((cand_iso, wd))
                if len(suggestions) >= 3:
                    break
        return suggestions
