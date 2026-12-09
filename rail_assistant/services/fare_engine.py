"""Itemized Railway Fare Calculation & Multi-Class Comparison Engine.

Module Owner: Sagar Konde (BITS ID: 2025aa05923 | GitHub: coderwings)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

from rail_assistant.config import DATA_DIR
from rail_assistant.models.schemas import (
    FareBreakdown,
    RouteOption,
    TravelClassCode,
)


class FareEngine:
    """Computes deterministic, rule-grounded railway fares with surcharges, concessions, and GST."""

    def __init__(self, fare_rules_path: Path | None = None) -> None:
        self.fare_rules_path = fare_rules_path or (DATA_DIR / "fare_rules.json")
        self.rules = json.loads(self.fare_rules_path.read_text(encoding="utf-8"))

    def calculate_fare(
        self,
        train_number: str,
        train_name: str,
        train_type: str,
        distance_km: int,
        travel_class: TravelClassCode,
        adults: int = 1,
        seniors: int = 0,
        children: int = 0,
        quota: Literal["GN", "TQ"] = "GN",
    ) -> FareBreakdown:
        """Compute itemized fare breakdown for a given journey and passenger mix."""
        if travel_class not in self.rules["classes"]:
            raise ValueError(f"Unsupported travel class: {travel_class}")

        total_pax = adults + seniors + children
        if total_pax <= 0:
            raise ValueError("Total passenger count must be at least 1.")

        cls_cfg = self.rules["classes"][travel_class]
        type_mult = float(self.rules["train_type_multipliers"].get(train_type, 1.0))
        chargeable_km = max(int(distance_km), int(cls_cfg["min_distance_km"]))

        base_adult = float(round(chargeable_km * float(cls_cfg["rate_per_km"]) * type_mult))
        res_charge = float(cls_cfg["reservation_charge"])
        sf_charge = 0.0 if train_type == "Express" else float(cls_cfg["superfast_charge"])

        notes: list[str] = []
        actual_quota: Literal["GN", "TQ"] = quota
        tatkal_per_pax = 0.0
        if quota == "TQ":
            if not cls_cfg.get("tatkal_allowed", False):
                notes.append(
                    f"Tatkal quota is not permitted in {travel_class} ({cls_cfg['full_name']}); quoted under General (GN) quota."
                )
                actual_quota = "GN"
            else:
                raw_tq = base_adult * float(cls_cfg["tatkal_percent"])
                tatkal_per_pax = float(
                    round(
                        min(
                            float(cls_cfg["tatkal_max"]),
                            max(float(cls_cfg["tatkal_min"]), raw_tq),
                        )
                    )
                )
                notes.append(
                    f"Includes Tatkal surcharge of Rs.{tatkal_per_pax:.0f}/passenger."
                )

        # Concessions apply on base fare under General quota (no concession in Tatkal)
        senior_disc_rate = 0.0 if actual_quota == "TQ" else float(self.rules["concessions"]["senior"])
        child_disc_rate = 0.0 if actual_quota == "TQ" else float(self.rules["concessions"]["child"])

        senior_disc = round(seniors * base_adult * senior_disc_rate, 2)
        child_disc = round(children * base_adult * child_disc_rate, 2)
        concession_total = round(senior_disc + child_disc, 2)

        if seniors > 0 and senior_disc > 0:
            notes.append(
                f"Applied 40% senior citizen base-fare concession (-Rs.{senior_disc:.2f} for {seniors} senior(s))."
            )
        if children > 0 and child_disc > 0:
            notes.append(
                f"Applied 50% child base-fare concession (-Rs.{child_disc:.2f} for {children} child(ren))."
            )

        gross_base = total_pax * base_adult
        net_base = gross_base - concession_total
        fixed_charges = total_pax * (res_charge + sf_charge + tatkal_per_pax)
        subtotal = round(net_base + fixed_charges, 2)

        taxes_cfg = self.rules["taxes_and_fees"]
        is_ac = bool(cls_cfg["is_ac"])
        gst_rate = float(taxes_cfg["ac_gst_rate"] if is_ac else taxes_cfg["non_ac_gst_rate"])
        gst_amount = float(math.ceil(subtotal * gst_rate)) if is_ac else 0.0
        conv_fee = float(
            taxes_cfg["ac_convenience_fee"] if is_ac else taxes_cfg["non_ac_convenience_fee"]
        )

        total_payable = round(subtotal + gst_amount + conv_fee, 2)
        per_pax_avg = round(total_payable / total_pax, 2)

        return FareBreakdown(
            train_number=train_number,
            train_name=train_name,
            train_type=train_type,
            travel_class=travel_class,
            class_full_name=cls_cfg["full_name"],
            distance_km=distance_km,
            quota=actual_quota,
            adults_count=adults,
            seniors_count=seniors,
            children_count=children,
            total_passengers=total_pax,
            base_fare_per_adult=base_adult,
            reservation_charge_per_pax=res_charge,
            superfast_charge_per_pax=sf_charge,
            tatkal_charge_per_pax=tatkal_per_pax,
            concession_discount_total=concession_total,
            subtotal_before_gst=subtotal,
            gst_rate_percent=round(gst_rate * 100, 1),
            gst_amount=gst_amount,
            convenience_fee=conv_fee,
            total_payable=total_payable,
            per_passenger_average=per_pax_avg,
            notes=notes,
        )

    def compare_classes(
        self,
        route: RouteOption,
        classes: list[TravelClassCode] | None = None,
        adults: int = 1,
        seniors: int = 0,
        children: int = 0,
        quota: Literal["GN", "TQ"] = "GN",
    ) -> list[FareBreakdown]:
        """Compute side-by-side fare breakdowns across requested or available classes on a train."""
        target_classes = (
            [c for c in classes if c in route.available_classes]
            if classes
            else list(route.available_classes)
        )
        return [
            self.calculate_fare(
                train_number=route.train_number,
                train_name=route.train_name,
                train_type=route.train_type,
                distance_km=route.distance_km,
                travel_class=cls,
                adults=adults,
                seniors=seniors,
                children=children,
                quota=quota,
            )
            for cls in target_classes
        ]
