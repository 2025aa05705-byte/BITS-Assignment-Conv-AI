"""Two-Tier Station Resolver & Metropolitan Cluster Disambiguation Engine.

Module Owner: Preeti Pal (BITS ID: 2025aa05988 | GitHub: preetisha5)

Resolves exact station codes, official/historical terminal aliases, and typos via
RapidFuzz similarity while explicitly detecting multi-terminal metropolitan
ambiguity (e.g., 'Delhi' -> NDLS/NZM/DLI/ANVT; 'Mumbai' -> MMCT/CSMT/LTT/BDTS;
'Bengaluru' -> SBC/YPR/SMVB) without prematurely guessing a single terminal.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from rapidfuzz import fuzz, process

from rail_assistant.config import DATA_DIR, get_config
from rail_assistant.models.schemas import StationCandidate, StationResolution

STOPWORDS_STRIP = re.compile(
    r"\b(railway\s+station|station|junction|jn\.?|terminal|terminus)\b",
    re.IGNORECASE,
)


class StationResolver:
    """Resolves user station strings into unambiguous terminals or cluster candidate lists."""

    def __init__(
        self,
        stations_path: Path | None = None,
        fuzzy_threshold: int | None = None,
    ) -> None:
        cfg = get_config()
        self.stations_path = stations_path or (DATA_DIR / "stations.json")
        self.fuzzy_threshold = (
            fuzzy_threshold
            if fuzzy_threshold is not None
            else cfg.fuzzy_match_threshold
        )
        raw = json.loads(self.stations_path.read_text(encoding="utf-8"))
        self.clusters: dict[str, dict] = raw["clusters"]
        self.stations_by_code: dict[str, StationCandidate] = {}
        self.alias_to_code: dict[str, str] = {}
        self.cluster_trigger_to_key: dict[str, str] = {}

        for st in raw["stations"]:
            code = st["code"].upper()
            cand = StationCandidate(
                code=code,
                name=st["name"],
                city_cluster=st["city_cluster"],
                state=st["state"],
                major_lines=st.get("major_lines", ""),
            )
            self.stations_by_code[code] = cand
            self.alias_to_code[code.lower()] = code
            self.alias_to_code[self._norm(st["name"])] = code
            for alias in st.get("aliases", []):
                self.alias_to_code[self._norm(alias)] = code

        for cluster_key, cinfo in self.clusters.items():
            for trig in cinfo["ambiguous_triggers"]:
                self.cluster_trigger_to_key[self._norm(trig)] = cluster_key

    @staticmethod
    def _norm(text: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
        return re.sub(r"\s+", " ", cleaned).strip()

    def get_station(self, code: str) -> StationCandidate | None:
        return self.stations_by_code.get(code.upper())

    def resolve(self, query: str) -> StationResolution:
        """Resolve a station string into resolved, ambiguous, or unknown."""
        raw_q = query.strip()
        norm_q = self._norm(raw_q)
        if not norm_q:
            return StationResolution(
                raw_query=raw_q, status="unknown", resolution_method="empty"
            )

        # Tier 1: Exact station code match (e.g., 'NDLS', 'MMCT', 'SBC')
        if norm_q.upper() in self.stations_by_code:
            st = self.stations_by_code[norm_q.upper()]
            return StationResolution(
                raw_query=raw_q,
                status="resolved",
                station=st,
                candidates=[st],
                resolution_method="exact_code",
            )

        # Tier 2: Exact metropolitan cluster trigger BEFORE fuzzy terminal matching
        # Example: 'Delhi', 'Mumbai', 'Bombay', 'Bangalore', 'Kolkata', 'Chennai', 'Hyderabad'
        stripped_generic = self._norm(STOPWORDS_STRIP.sub(" ", norm_q))
        for candidate_norm in (norm_q, stripped_generic):
            if candidate_norm in self.cluster_trigger_to_key and candidate_norm not in self.alias_to_code:
                ckey = self.cluster_trigger_to_key[candidate_norm]
                return self._build_cluster_ambiguity(raw_q, ckey, "exact_cluster_trigger")

        # Tier 3: Exact specific terminal alias (e.g., 'New Delhi', 'Mumbai Central', 'Chennai Egmore')
        for candidate_norm in (norm_q, stripped_generic):
            if candidate_norm in self.alias_to_code:
                code = self.alias_to_code[candidate_norm]
                st = self.stations_by_code[code]
                return StationResolution(
                    raw_query=raw_q,
                    status="resolved",
                    station=st,
                    candidates=[st],
                    resolution_method="exact_alias",
                )

        # Tier 4: Fuzzy cluster trigger check for misspelled city names (e.g., 'Banglore', 'Mumbay', 'Calcuta')
        if len(norm_q) >= 4:
            best_cluster = process.extractOne(
                norm_q,
                list(self.cluster_trigger_to_key.keys()),
                scorer=fuzz.WRatio,
            )
            best_alias = process.extractOne(
                norm_q,
                list(self.alias_to_code.keys()),
                scorer=fuzz.WRatio,
            )
            cluster_score = best_cluster[1] if best_cluster else 0.0
            alias_score = best_alias[1] if best_alias else 0.0

            # If a misspelled city name matches an ambiguous cluster better than or equal to a specific terminal alias
            if best_cluster and cluster_score >= max(82.0, alias_score - 2.0):
                # Ensure user didn't include a terminal qualifier like 'central' or 'new' or 'egmore'
                ckey = self.cluster_trigger_to_key[best_cluster[0]]
                qualifiers = {"new", "old", "central", "egmore", "nizamuddin", "anand", "bandra", "lokmanya", "yesvantpur", "smvt", "howrah", "sealdah", "secunderabad", "kacheguda", "deccan"}
                if not (set(norm_q.split()) & qualifiers):
                    return self._build_cluster_ambiguity(raw_q, ckey, "fuzzy_cluster_trigger")

            if best_alias and alias_score >= self.fuzzy_threshold:
                code = self.alias_to_code[best_alias[0]]
                base_st = self.stations_by_code[code]
                matched = base_st.model_copy(update={"match_score": round(float(alias_score), 1)})
                return StationResolution(
                    raw_query=raw_q,
                    status="resolved",
                    station=matched,
                    candidates=[matched],
                    resolution_method="fuzzy_alias",
                )

        return StationResolution(
            raw_query=raw_q,
            status="unknown",
            resolution_method="no_match",
        )

    def resolve_from_candidates(
        self, user_reply: str, candidates: list[StationCandidate]
    ) -> StationCandidate | None:
        """Resolve a follow-up user selection ('1', 'NDLS', 'Mumbai Central') against active candidates."""
        cleaned = user_reply.strip()
        if not cleaned or not candidates:
            return None

        # Numeric index selection ('1', 'option 2', '#3')
        m_idx = re.search(r"^(?:option\s*|#\s*)?(\d+)\b", cleaned, re.IGNORECASE)
        if m_idx:
            idx = int(m_idx.group(1)) - 1
            if 0 <= idx < len(candidates):
                return candidates[idx]

        norm_reply = self._norm(cleaned)
        # Direct code match in reply
        for cand in candidates:
            if re.search(rf"\b{re.escape(cand.code)}\b", cleaned, re.IGNORECASE):
                return cand

        # Direct resolution if it maps to one of the candidates
        res = self.resolve(cleaned)
        if res.status == "resolved" and res.station:
            for cand in candidates:
                if cand.code == res.station.code:
                    return cand

        # Partial token / fuzzy match restricted to the candidate pool
        cand_map = {self._norm(f"{c.name} {c.code}"): c for c in candidates}
        best = process.extractOne(norm_reply, list(cand_map.keys()), scorer=fuzz.partial_ratio)
        if best and best[1] >= 72:
            return cand_map[best[0]]
        return None

    def _build_cluster_ambiguity(
        self, raw_q: str, cluster_key: str, method: str
    ) -> StationResolution:
        cinfo = self.clusters[cluster_key]
        cands = [
            self.stations_by_code[code]
            for code in cinfo["stations"]
            if code in self.stations_by_code
        ]
        return StationResolution(
            raw_query=raw_q,
            status="ambiguous",
            station=None,
            candidates=cands,
            cluster_name=cinfo["display_name"],
            resolution_method=method,
        )
