"""Multi-Slot Entity Extractor for Railway Schedule, Fare, Booking, and Cancellation Utterances.

Module Owner: Preeti Pal (BITS ID: 2025aa05988 | GitHub: preetisha5)
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path

from rail_assistant.config import DATA_DIR, get_now_ist
from rail_assistant.models.schemas import (
    ExtractedEntities,
    PassengerInfo,
    TravelClassCode,
)
from rail_assistant.nlu.station_resolver import StationResolver

WEEKDAYS = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "tues": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}

MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

CLASS_PATTERNS: list[tuple[TravelClassCode, re.Pattern[str]]] = [
    ("1A", re.compile(r"\b(1a|1st\s*ac|first\s*ac|ac\s*first(\s*class)?)\b", re.IGNORECASE)),
    ("2A", re.compile(r"\b(2a|2nd\s*ac|second\s*ac|ac\s*2[\s-]*tier)\b", re.IGNORECASE)),
    ("3A", re.compile(r"\b(3a|3rd\s*ac|third\s*ac|ac\s*3[\s-]*tier)\b", re.IGNORECASE)),
    ("EC", re.compile(r"\b(ec|executive\s*chair(\s*car)?|executive\s*class)\b", re.IGNORECASE)),
    ("CC", re.compile(r"\b(cc|(?:ac\s*)?chair\s*car)\b", re.IGNORECASE)),
    ("SL", re.compile(r"\b(sl|sleeper(\s*class)?)\b", re.IGNORECASE)),
]

TRAIN_NAME_HINTS = [
    "mumbai rajdhani",
    "new delhi rajdhani",
    "august kranti",
    "howrah rajdhani",
    "new delhi howrah rajdhani",
    "punjab mail",
    "duronto",
    "vande bharat",
    "shatabdi",
    "ajmer shatabdi",
    "lalbagh",
    "deccan queen",
    "sampoorna kranti",
    "rajdhani",
]

TRAILING_NOISE = re.compile(
    r"\b(on|this|next|tomorrow|today|yesterday|for|in|by|at|with|morning|afternoon|"
    r"evening|night|overnight|1a|2a|3a|sl|cc|ec|sleeper|chair\s*car|executive.*|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"mon|tue|wed|thu|fri|sat|sun|\d+\s*(?:adults?|passengers?|tickets?|seats?|seniors?|children|child).*)\b.*$",
    re.IGNORECASE,
)


class EntityExtractor:
    """Extracts multiple domain entities and slots from free-form railway queries."""

    def __init__(self, station_resolver: StationResolver | None = None) -> None:
        self.station_resolver = station_resolver or StationResolver()
        timetable = json.loads((DATA_DIR / "timetable.json").read_text(encoding="utf-8"))
        self.known_train_numbers = {t["train_number"] for t in timetable["trains"]}

    def extract(
        self,
        utterance: str,
        now_override: datetime | None = None,
    ) -> ExtractedEntities:
        """Extract all recognizable railway entities from a single user message."""
        now = get_now_ist(now_override)
        today = now.date()
        entities = ExtractedEntities()
        text = utterance.strip()
        lower = text.lower()

        if "[simulate_service_error]" in lower or "simulate service error" in lower:
            entities.simulate_service_error = True

        # 1. PNR extraction
        m_pnr = re.search(r"\b(RLY\d{6,7})\b", text, re.IGNORECASE)
        if m_pnr:
            entities.pnr = m_pnr.group(1).upper()
        else:
            m_generic_pnr = re.search(r"\bPNR[-:\s]+([A-Z0-9]{6,10})\b", text, re.IGNORECASE)
            if m_generic_pnr:
                entities.pnr = m_generic_pnr.group(1).upper()

        # 2. Quota extraction
        if re.search(r"\btatkal\b|\btq\b", lower):
            entities.quota = "TQ"

        # 3. Travel classes (preserves order of mention; excludes 'instead of X' negated class)
        negated_text = re.sub(r"\binstead\s+of\s+(1a|2a|3a|sl|cc|ec|sleeper|chair\s*car|executive\s*class)\b", " ", lower)
        found_classes: list[TravelClassCode] = []
        for code, pattern in CLASS_PATTERNS:
            if pattern.search(negated_text):
                if not (code == "CC" and "EC" in found_classes and not re.search(r"\b(cc|chair\s*car\s+and|and\s+chair\s*car)\b", negated_text)):
                    found_classes.append(code)
        entities.travel_classes = found_classes

        # 4. Train number & train name hint
        for m_num in re.finditer(r"\b(\d{5})\b", text):
            cand_num = m_num.group(1)
            if cand_num in self.known_train_numbers:
                entities.train_number = cand_num
                break

        for hint in TRAIN_NAME_HINTS:
            if hint in lower:
                entities.train_name_hint = hint
                break

        # 5. Time of day
        if re.search(r"\bmorning\b", lower):
            entities.time_of_day = "morning"
        elif re.search(r"\bafternoon\b", lower):
            entities.time_of_day = "afternoon"
        elif re.search(r"\bevening\b", lower):
            entities.time_of_day = "evening"
        elif re.search(r"\b(night|overnight)\b", lower):
            entities.time_of_day = "night"

        # 6. Option index (e.g., 'option 2', 'book option 1', '#2')
        m_opt = re.search(r"\b(?:option|#)\s*(\d+)\b", lower)
        if m_opt:
            entities.option_index = int(m_opt.group(1))
        elif re.match(r"^\s*([1-6])\s*$", text):
            entities.option_index = int(text.strip())

        # 7. Passenger counts & categories
        self._extract_passengers(text, entities)

        # 8. Date extraction & past-date validation
        self._extract_date(text, today, entities)

        # 9. Origin and Destination station extraction
        self._extract_stations(text, entities)

        return entities

    def _extract_passengers(self, text: str, entities: ExtractedEntities) -> None:
        lower = text.lower()
        adults = 0
        seniors = 0
        children = 0

        m_adults = re.search(r"\b(\d+)\s*adults?\b", lower)
        if m_adults:
            adults = int(m_adults.group(1))

        m_seniors = re.search(r"\b(\d+)\s*senior(?:\s*citizens?)?\b", lower)
        if m_seniors:
            seniors = int(m_seniors.group(1))

        m_children = re.search(r"\b(\d+)\s*(?:children|child|kids?)\b", lower)
        if m_children:
            children = int(m_children.group(1))

        if adults or seniors or children:
            entities.adults_count = adults
            entities.seniors_count = seniors
            entities.children_count = children
            entities.passengers_count = adults + seniors + children
        else:
            m_pax = re.search(
                r"\b(\d+)\s*(?:(?:1a|2a|3a|sl|cc|ec|1st\s*ac|2nd\s*ac|3rd\s*ac|ac|"
                r"chair\s*car|executive(?:\s*chair\s*car|\s*class)?|sleeper(?:\s*class)?|"
                r"tatkal|confirmed|train|rail|railway)\s+)*"
                r"(?:passengers?|tickets?|seats?|travellers?|travelers?|people|persons?|berths?)\b",
                lower,
            )
            if m_pax:
                cnt = int(m_pax.group(1))
                entities.passengers_count = cnt
                entities.adults_count = cnt

        # Extract named passengers like 'for Aarav Sharma 32 and Meera Sharma 29' or 'Aarav Sharma (32)'
        non_person_words = {
            "book", "reserve", "buy", "issue", "cancel", "option", "train", "class",
            "coach", "seat", "seats", "ticket", "tickets", "platform", "from", "for",
            "check", "compare", "show", "find", "list", "get", "make", "switch",
            "change", "update", "proceed", "create", "start", "quote", "price",
        }
        named: list[PassengerInfo] = []
        for m_person in re.finditer(
            r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s*(?:\((\d{1,3})\)|age\s*(\d{1,3})|(\d{2}))\b",
            text,
        ):
            pname = m_person.group(1).strip()
            first_tok = pname.split()[0].lower()
            if first_tok in MONTHS or first_tok in WEEKDAYS or first_tok in non_person_words:
                continue
            age_str = m_person.group(2) or m_person.group(3) or m_person.group(4)
            age = int(age_str)
            if 1 <= age <= 120:
                cat = "senior" if age >= 60 else ("child" if age < 12 else "adult")
                named.append(PassengerInfo(name=pname, age=age, category=cat))  # type: ignore[arg-type]
        if named:
            entities.passenger_names = named

    def _extract_date(
        self, text: str, today: date, entities: ExtractedEntities
    ) -> None:
        # Remove 'instead of <day>' so corrections pick the new target day
        cleaned = re.sub(
            r"\binstead\s+of\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|today|tomorrow)\b",
            " ",
            text,
            flags=re.IGNORECASE,
        )
        lower = cleaned.lower()

        if re.search(r"\byesterday\b", lower):
            yest = today - timedelta(days=1)
            entities.travel_date_iso = yest.isoformat()
            entities.travel_date_raw = "yesterday"
            entities.date_error = "Travel date cannot be in the past."
            return

        if re.search(r"\bday\s+after\s+tomorrow\b", lower):
            dt = today + timedelta(days=2)
            entities.travel_date_iso = dt.isoformat()
            entities.travel_date_raw = "day after tomorrow"
            return

        if re.search(r"\btomorrow\b", lower):
            dt = today + timedelta(days=1)
            entities.travel_date_iso = dt.isoformat()
            entities.travel_date_raw = "tomorrow"
            return

        if re.search(r"\btoday\b", lower):
            entities.travel_date_iso = today.isoformat()
            entities.travel_date_raw = "today"
            return

        # Explicit ISO date YYYY-MM-DD
        m_iso = re.search(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", cleaned)
        if m_iso:
            try:
                parsed = date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
                entities.travel_date_iso = parsed.isoformat()
                entities.travel_date_raw = m_iso.group(0)
                if parsed < today:
                    entities.date_error = f"Date {parsed.isoformat()} is in the past (today is {today.isoformat()})."
                return
            except ValueError:
                entities.date_error = f"Invalid calendar date '{m_iso.group(0)}'."
                return

        # Explicit DD/MM/YYYY or DD-MM-YYYY
        m_dmy = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b", cleaned)
        if m_dmy:
            try:
                parsed = date(int(m_dmy.group(3)), int(m_dmy.group(2)), int(m_dmy.group(1)))
                entities.travel_date_iso = parsed.isoformat()
                entities.travel_date_raw = m_dmy.group(0)
                if parsed < today:
                    entities.date_error = f"Date {parsed.isoformat()} is in the past (today is {today.isoformat()})."
                return
            except ValueError:
                entities.date_error = f"Invalid calendar date '{m_dmy.group(0)}'."
                return

        # '15 Dec' or 'Dec 15' or '15 December 2026'
        m_dm = re.search(
            r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
            r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:\s+(20\d{2}))?\b",
            lower,
        )
        if m_dm:
            day_num = int(m_dm.group(1))
            month_num = MONTHS[m_dm.group(2)]
            year_num = int(m_dm.group(3)) if m_dm.group(3) else today.year
            try:
                parsed = date(year_num, month_num, day_num)
                entities.travel_date_iso = parsed.isoformat()
                entities.travel_date_raw = m_dm.group(0)
                if parsed < today:
                    entities.date_error = f"Date {parsed.isoformat()} is in the past (today is {today.isoformat()})."
                return
            except ValueError:
                entities.date_error = f"Invalid calendar date '{m_dm.group(0)}'."
                return

        # Weekday names ('this Friday', 'next Monday', 'on Saturday', 'make it Friday')
        m_wd = re.search(
            r"\b(next\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)\b",
            lower,
        )
        if m_wd:
            is_next = bool(m_wd.group(1))
            target_wd = WEEKDAYS[m_wd.group(2)]
            days_ahead = (target_wd - today.weekday()) % 7
            if days_ahead == 0 and is_next:
                days_ahead = 7
            parsed = today + timedelta(days=days_ahead)
            entities.travel_date_iso = parsed.isoformat()
            entities.travel_date_raw = m_wd.group(0).strip()

    def _clean_station_span(self, span: str) -> str:
        s = TRAILING_NOISE.sub("", span).strip(" ,.?!;:-")
        s = re.sub(r"^(?:station|city)\s+", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+instead.*$", "", s, flags=re.IGNORECASE)
        return s.strip()

    def _extract_stations(self, text: str, entities: ExtractedEntities) -> None:
        # Targeted modification cues first ('change destination to CSMT', 'origin to Hazrat Nizamuddin')
        m_dest_mod = re.search(
            r"\b(?:change\s+)?destination(?:\s+station)?\s+(?:to|as)\s+([A-Za-z][A-Za-z\s]{1,40})",
            text,
            re.IGNORECASE,
        )
        m_orig_mod = re.search(
            r"\b(?:change\s+)?(?:origin|departure|source|starting)(?:\s+station)?\s+(?:to|as)\s+([A-Za-z][A-Za-z\s]{1,40})",
            text,
            re.IGNORECASE,
        )
        if m_dest_mod or m_orig_mod:
            if m_orig_mod:
                orig = self._clean_station_span(m_orig_mod.group(1))
                res = self.station_resolver.resolve(orig)
                if res.status != "unknown":
                    entities.origin_raw = orig
                    entities.origin_resolution = res
            if m_dest_mod:
                dest = self._clean_station_span(m_dest_mod.group(1))
                res = self.station_resolver.resolve(dest)
                if res.status != "unknown":
                    entities.destination_raw = dest
                    entities.destination_resolution = res
            if entities.origin_resolution or entities.destination_resolution:
                return

        # 'Use Mumbai Central as destination'
        m_use_as = re.search(
            r"\b(?:use|pick|select)\s+([A-Za-z][A-Za-z\s]{1,35}?)\s+as\s+(origin|destination)\b",
            text,
            re.IGNORECASE,
        )
        if m_use_as:
            st_span = self._clean_station_span(m_use_as.group(1))
            role = m_use_as.group(2).lower()
            res = self.station_resolver.resolve(st_span)
            if res.status != "unknown":
                if role == "origin":
                    entities.origin_raw = st_span
                    entities.origin_resolution = res
                else:
                    entities.destination_raw = st_span
                    entities.destination_resolution = res
                return

        # Pattern A: 'from <ORIGIN> to <DEST>' or 'leaving <ORIGIN> for <DEST>'
        m_from_to = re.search(
            r"\b(?:from|leaving)\s*([A-Za-z][A-Za-z\s().-]{1,42}?)\s+(?:to|for|towards)\s+([A-Za-z][A-Za-z\s().-]{1,42})",
            text,
            re.IGNORECASE,
        )
        if m_from_to:
            orig = self._clean_station_span(m_from_to.group(1))
            dest = self._clean_station_span(m_from_to.group(2))
            entities.origin_raw = orig
            entities.destination_raw = dest
            entities.origin_resolution = self.station_resolver.resolve(orig)
            entities.destination_resolution = self.station_resolver.resolve(dest)
            return

        # Pattern B: 'between <ORIGIN> and <DEST>'
        m_between = re.search(
            r"\bbetween\s+([A-Za-z][A-Za-z\s().-]{1,42}?)\s+and\s+([A-Za-z][A-Za-z\s().-]{1,42})",
            text,
            re.IGNORECASE,
        )
        if m_between:
            orig = self._clean_station_span(m_between.group(1))
            dest = self._clean_station_span(m_between.group(2))
            entities.origin_raw = orig
            entities.destination_raw = dest
            entities.origin_resolution = self.station_resolver.resolve(orig)
            entities.destination_resolution = self.station_resolver.resolve(dest)
            return

        # Pattern C: 'to <DEST> from <ORIGIN>'
        m_to_from = re.search(
            r"\bto\s+([A-Za-z][A-Za-z\s().-]{1,35}?)\s+from\s+([A-Za-z][A-Za-z\s().-]{1,35})",
            text,
            re.IGNORECASE,
        )
        if m_to_from:
            dest = self._clean_station_span(m_to_from.group(1))
            orig = self._clean_station_span(m_to_from.group(2))
            entities.origin_raw = orig
            entities.destination_raw = dest
            entities.origin_resolution = self.station_resolver.resolve(orig)
            entities.destination_resolution = self.station_resolver.resolve(dest)
            return

        # Pattern D: Bare '<ORIGIN> to <DEST>' (e.g., 'NDLS to MMCT tomorrow')
        m_bare = re.search(
            r"\b([A-Za-z]{2,20}(?:\s+[A-Za-z]{2,20})?)\s+to\s+([A-Za-z]{2,20}(?:\s+[A-Za-z]{2,20}){0,2})",
            text,
            re.IGNORECASE,
        )
        if m_bare:
            skip_left = {"want", "need", "like", "going", "travel", "switch", "change", "proceed", "how", "much"}
            left_words = [w for w in m_bare.group(1).split() if w.lower() not in {"trains", "train", "tickets", "ticket", "fare", "schedule"}]
            left_cand = " ".join(left_words[-2:]) if left_words else ""
            right_cand = self._clean_station_span(m_bare.group(2))
            if left_cand and left_cand.split()[0].lower() not in skip_left:
                res_o = self.station_resolver.resolve(left_cand)
                res_d = self.station_resolver.resolve(right_cand)
                if res_o.status != "unknown" and res_d.status != "unknown":
                    entities.origin_raw = left_cand
                    entities.destination_raw = right_cand
                    entities.origin_resolution = res_o
                    entities.destination_resolution = res_d
                    return
