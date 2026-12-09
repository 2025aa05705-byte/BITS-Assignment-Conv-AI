"""Hybrid TF-IDF (Word + Char N-gram) + Logistic Regression Intent Classifier.

Module Owner: Preeti Pal (BITS ID: 2025aa05988 | GitHub: preetisha5)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

from rail_assistant.config import DATA_DIR, get_config
from rail_assistant.models.schemas import IntentPrediction

OUT_OF_SCOPE_PATTERNS = re.compile(
    r"\b(flight|airline|indigo|air\s*india|hotel|resort|room\s+near|uber|ola|cab|taxi|"
    r"weather|rain|forecast|pizza|burger|restaurant|table\s+for|stock\s+price|nifty|"
    r"upi|bank\s+account|loan\s+emi|credit\s+card|visa\s+to|schengen|car\s+rental|"
    r"diagnose|fever|headache|blood\s+sugar|hba1c|active\s+directory| joke|"
    r"cricket|world\s+cup|binary\s+search|write\s+a\s+python)\b",
    re.IGNORECASE,
)

CONFIRM_EXACT = re.compile(
    r"^\s*(yes|yep|yeah|sure|ok|okay|confirm|confirmed|proceed|approve|"
    r"yes\s*,?\s*(please\s*)?(confirm|proceed|book\s+it|cancel\s+it|go\s+ahead)|"
    r"looks\s+good\s*,?\s*confirm|go\s+ahead(\s+and\s+confirm)?)\s*[.!]*\s*$",
    re.IGNORECASE,
)

DENY_EXACT = re.compile(
    r"^\s*(no|nope|nah|abort(\s+transaction)?|decline|stop.*don't\s+cancel|never\s+mind.*|"
    r"do\s+not\s+(confirm|proceed|book|cancel)|don't\s+(confirm|proceed|book|cancel|do\s+it).*|"
    r"no\s*,?\s*(wait.*|abort|don't.*|stop|keep\s+my\s+ticket.*|thanks.*)|"
    r"nope\s*,?\s*cancel\s+this\s+request|hold\s+off)\s*[.!]*\s*$",
    re.IGNORECASE,
)

PNR_REGEX = re.compile(r"\b(RLY\d{6,7}|PNR[-:\s]*[A-Z0-9]{6,10})\b", re.IGNORECASE)

MODIFY_CUES = re.compile(
    r"\b(actually|instead|change\s+(the\s+)?(date|class|destination|origin|train|passengers?|quota)|"
    r"switch\s+(to|train|class)|make\s+(it|that)|update\s+(the\s+)?(date|class|passenger|booking)|"
    r"what\s+if\s+we\s+take|correction\s*:)\b",
    re.IGNORECASE,
)


class IntentClassifier:
    """Reproducible hybrid ML + lexical-guardrail intent classifier."""

    def __init__(
        self,
        training_data_path: Path | None = None,
        confidence_threshold: float | None = None,
    ) -> None:
        cfg = get_config()
        self.training_data_path = training_data_path or (
            DATA_DIR / "intent_training_data.json"
        )
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else cfg.intent_confidence_threshold
        )
        self.texts: list[str] = []
        self.labels: list[str] = []
        self.pipeline: Pipeline = self._build_pipeline()
        self._load_and_train()

    @staticmethod
    def _build_pipeline() -> Pipeline:
        """Combine word n-grams (semantic intent) and char_wb n-grams (typo resilience)."""
        features = FeatureUnion(
            [
                (
                    "word_tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        lowercase=True,
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
                (
                    "char_tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        lowercase=True,
                        sublinear_tf=True,
                        min_df=2,
                    ),
                ),
            ],
            transformer_weights={"word_tfidf": 1.6, "char_tfidf": 0.65},
        )
        clf = LogisticRegression(
            C=6.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
        return Pipeline([("features", features), ("clf", clf)])

    def _load_and_train(self) -> None:
        raw = json.loads(self.training_data_path.read_text(encoding="utf-8"))
        self.texts = [item["text"] for item in raw]
        self.labels = [item["intent"] for item in raw]
        self.pipeline.fit(self.texts, self.labels)

    def _predict_with_fitted_pipeline(
        self,
        pipe: Pipeline,
        utterance: str,
        has_pending_confirmation: bool = False,
        has_active_flow: bool = False,
    ) -> IntentPrediction:
        cleaned = utterance.strip()
        if not cleaned or not re.search(r"[A-Za-z0-9]", cleaned):
            return IntentPrediction(
                intent="out_of_scope",
                confidence=0.0,
                top_candidates=[("out_of_scope", 1.0)],
                rule_override="empty_or_non_alphanumeric",
            )

        probs = pipe.predict_proba([cleaned])[0]
        classes = list(pipe.classes_)
        ranked_idx = np.argsort(probs)[::-1]
        top_candidates = [
            (str(classes[idx]), round(float(probs[idx]), 4)) for idx in ranked_idx[:3]
        ]
        best_intent = str(classes[ranked_idx[0]])
        best_conf = round(float(probs[ranked_idx[0]]), 4)

        if CONFIRM_EXACT.match(cleaned):
            return IntentPrediction(
                intent="confirm_action",
                confidence=max(best_conf, 0.96),
                top_candidates=top_candidates,
                rule_override="lexical_confirm",
            )

        if DENY_EXACT.match(cleaned):
            return IntentPrediction(
                intent="deny_action",
                confidence=max(best_conf, 0.96),
                top_candidates=top_candidates,
                rule_override="lexical_deny",
            )

        if OUT_OF_SCOPE_PATTERNS.search(cleaned):
            return IntentPrediction(
                intent="out_of_scope",
                confidence=max(best_conf, 0.92),
                top_candidates=top_candidates,
                rule_override="out_of_scope_domain_guard",
            )

        lower = cleaned.lower()
        if re.search(r"\bcancel(lation)?\b", lower) and not has_pending_confirmation:
            if not re.search(r"\b(rule|rules|policy|policies|slab)\b", lower) or PNR_REGEX.search(cleaned):
                return IntentPrediction(
                    intent="cancel_ticket",
                    confidence=max(best_conf, 0.88),
                    top_candidates=top_candidates,
                    rule_override="cancel_keyword_guard",
                )

        if PNR_REGEX.search(cleaned) and not re.search(r"\bcancel\b", lower):
            if re.search(r"\b(status|check|lookup|details|show|track|verify|pull|retrieve|inquiry)\b", lower) or len(cleaned.split()) <= 3:
                return IntentPrediction(
                    intent="check_pnr",
                    confidence=max(best_conf, 0.88),
                    top_candidates=top_candidates,
                    rule_override="pnr_lookup_guard",
                )

        if (has_active_flow or MODIFY_CUES.search(cleaned)) and MODIFY_CUES.search(cleaned) and not re.search(r"\bbook\b.*\bnew\b", lower):
            if best_intent == "modify_slot" or has_active_flow or re.search(r"\b(actually|instead|switch\s+to|change\s+(the\s+)?(date|class|destination|origin|train|passenger)|correction)\b", lower):
                return IntentPrediction(
                    intent="modify_slot",
                    confidence=max(best_conf, 0.85),
                    top_candidates=top_candidates,
                    rule_override="contextual_slot_modification",
                )

        if re.search(r"\b(fare|fares|price|cost|charges|rate|how\s+much|compare\s+.*fare)\b", lower) and best_intent in {"query_schedule", "query_fare", "book_ticket"}:
            if not re.search(r"\b(book|reserve|purchase|buy)\b", lower):
                return IntentPrediction(
                    intent="query_fare",
                    confidence=max(best_conf, 0.82),
                    top_candidates=top_candidates,
                    rule_override="fare_keyword_boost",
                )

        if re.search(r"\b(book|reserve|purchase|buy\s+train\s+tickets?|issue\s+ticket|make\s+a\s+reservation|create\s+a\s+booking)\b", lower) and not MODIFY_CUES.search(cleaned):
            return IntentPrediction(
                intent="book_ticket",
                confidence=max(best_conf, 0.84),
                top_candidates=top_candidates,
                rule_override="booking_verb_boost",
            )

        if best_conf < self.confidence_threshold and not has_active_flow:
            return IntentPrediction(
                intent="out_of_scope",
                confidence=best_conf,
                top_candidates=top_candidates,
                rule_override="low_confidence_threshold",
            )

        return IntentPrediction(
            intent=best_intent,  # type: ignore[arg-type]
            confidence=best_conf,
            top_candidates=top_candidates,
        )

    def predict(
        self,
        utterance: str,
        has_pending_confirmation: bool = False,
        has_active_flow: bool = False,
    ) -> IntentPrediction:
        """Classify user utterance into one of the 10 supported intents."""
        return self._predict_with_fitted_pipeline(
            self.pipeline,
            utterance,
            has_pending_confirmation=has_pending_confirmation,
            has_active_flow=has_active_flow,
        )

    def evaluate_cross_validation(self, n_splits: int = 5) -> dict[str, Any]:
        """Run strict out-of-fold Stratified K-Fold CV (both pure ML and Hybrid pipeline)."""
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        pure_ml_preds = cross_val_predict(
            self._build_pipeline(), self.texts, self.labels, cv=skf
        )
        pure_ml_macro_f1 = float(f1_score(self.labels, pure_ml_preds, average="macro"))

        hybrid_preds: list[str] = [""] * len(self.texts)
        arr_texts = np.array(self.texts)
        arr_labels = np.array(self.labels)
        for train_idx, val_idx in skf.split(arr_texts, arr_labels):
            fold_pipe = self._build_pipeline()
            fold_pipe.fit(arr_texts[train_idx].tolist(), arr_labels[train_idx].tolist())
            for i in val_idx:
                hybrid_preds[int(i)] = self._predict_with_fitted_pipeline(
                    fold_pipe, self.texts[int(i)]
                ).intent

        macro_f1 = float(f1_score(self.labels, hybrid_preds, average="macro"))
        weighted_f1 = float(f1_score(self.labels, hybrid_preds, average="weighted"))
        accuracy = float(np.mean(arr_labels == np.array(hybrid_preds)))
        report = classification_report(self.labels, hybrid_preds, output_dict=True)
        return {
            "num_samples": len(self.texts),
            "num_intents": len(set(self.labels)),
            "cv_folds": n_splits,
            "pure_ml_macro_f1": round(pure_ml_macro_f1, 4),
            "accuracy": round(accuracy, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "per_intent": report,
        }
