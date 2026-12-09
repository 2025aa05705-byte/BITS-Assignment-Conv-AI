"""Unit & Component Tests for Module 1: NLU & Ambiguous Station Disambiguation.

Owned by Member 1: Preeti Pal (BITS ID: 2025aa05988 | GitHub: preetisha5)
"""

from __future__ import annotations

from datetime import datetime

from rail_assistant.nlu.entity_extractor import EntityExtractor
from rail_assistant.nlu.intent_classifier import IntentClassifier
from rail_assistant.nlu.station_resolver import StationResolver


def test_intent_classifier_cross_validation_f1() -> None:
    clf = IntentClassifier()
    metrics = clf.evaluate_cross_validation(n_splits=5)
    assert metrics["num_intents"] == 10
    assert metrics["macro_f1"] >= 0.84
    assert metrics["accuracy"] >= 0.85


def test_intent_classification_core_and_oos() -> None:
    clf = IntentClassifier()
    assert clf.predict("What trains run from Delhi to Mumbai this Saturday?").intent == "query_schedule"
    assert clf.predict("Compare 2A and 3A fares from Howrah to New Delhi").intent == "query_fare"
    assert clf.predict("Book 2 tickets on Mumbai Rajdhani tomorrow").intent == "book_ticket"
    assert clf.predict("Cancel my ticket with PNR RLY204819").intent == "cancel_ticket"
    assert clf.predict("Check status of PNR RLY102938").intent == "check_pnr"
    assert clf.predict("Yes, confirm", has_pending_confirmation=True).intent == "confirm_action"
    assert clf.predict("No, abort", has_pending_confirmation=True).intent == "deny_action"
    assert clf.predict("Also book an Uber cab and hotel near Mumbai Central").intent == "out_of_scope"


def test_station_resolver_metropolitan_ambiguity_vs_specific_terminal() -> None:
    resolver = StationResolver()

    # Ambiguous city names must NOT prematurely pick a single terminal
    delhi = resolver.resolve("Delhi")
    assert delhi.status == "ambiguous"
    assert {c.code for c in delhi.candidates} == {"NDLS", "NZM", "DLI", "ANVT"}

    mumbai = resolver.resolve("Bombay")
    assert mumbai.status == "ambiguous"
    assert {c.code for c in mumbai.candidates} == {"MMCT", "CSMT", "LTT", "BDTS"}

    # Misspelled city cluster trigger still triggers disambiguation
    blr_typo = resolver.resolve("Banglore")
    assert blr_typo.status == "ambiguous"
    assert {c.code for c in blr_typo.candidates} == {"SBC", "YPR", "SMVB"}

    # Specific terminal names and codes resolve unambiguously
    ndls = resolver.resolve("New Delhi")
    assert ndls.status == "resolved" and ndls.station and ndls.station.code == "NDLS"

    mmct = resolver.resolve("Mumbai Central")
    assert mmct.status == "resolved" and mmct.station and mmct.station.code == "MMCT"

    nzm_typo = resolver.resolve("Nizamudin")
    assert nzm_typo.status == "resolved" and nzm_typo.station and nzm_typo.station.code == "NZM"


def test_station_candidate_selection_by_index_code_and_name() -> None:
    resolver = StationResolver()
    delhi = resolver.resolve("Delhi")
    assert delhi.status == "ambiguous"

    by_idx = resolver.resolve_from_candidates("2", delhi.candidates)
    assert by_idx is not None and by_idx.code == "NZM"

    by_code = resolver.resolve_from_candidates("NDLS please", delhi.candidates)
    assert by_code is not None and by_code.code == "NDLS"

    by_name = resolver.resolve_from_candidates("Anand Vihar", delhi.candidates)
    assert by_name is not None and by_name.code == "ANVT"


def test_multi_detail_entity_extraction(ref_now: datetime) -> None:
    extractor = EntityExtractor()
    ent = extractor.extract(
        "Compare 2A and 3A fares for 2 adults and 1 senior citizen from Howrah to New Delhi on Sunday",
        now_override=ref_now,
    )
    assert ent.origin_resolution and ent.origin_resolution.station and ent.origin_resolution.station.code == "HWH"
    assert ent.destination_resolution and ent.destination_resolution.station and ent.destination_resolution.station.code == "NDLS"
    assert ent.travel_date_iso == "2026-12-13"  # Sunday after Thu 2026-12-10
    assert ent.travel_classes == ["2A", "3A"]
    assert ent.adults_count == 2
    assert ent.seniors_count == 1
    assert ent.passengers_count == 3
