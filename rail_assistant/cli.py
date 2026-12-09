"""Interactive Terminal CLI for RailSahayak (Group 175 Railway Ticket Assistant).

Module Owner: Vishal Pandey (BITS ID: 2025aa05705 | GitHub: vatsavish-commits)
Usage:
    python -m rail_assistant.cli
    python -m rail_assistant.cli --session demo1
"""

from __future__ import annotations

import argparse
import json
import sys

from rail_assistant.dialogue.manager import DialogueManager


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RailSahayak — Group 175 Conversational Railway Ticket Assistant CLI"
    )
    parser.add_argument(
        "--session",
        default="cli-session",
        help="Conversation session identifier (default: cli-session)",
    )
    args = parser.parse_args()

    dm = DialogueManager()
    session_id = args.session

    print("=" * 76)
    print("  RailSahayak — Indian Railways Ticket Assistant (BITS Group 175 | Phase I)")
    print("  Commands: /state (inspect DST) | /pnrs (list mock PNRs) | /reset | /quit")
    print("=" * 76)
    welcome = dm.process_turn(session_id, "Hello")
    print(f"\nAssistant:\n{welcome.reply}\n")

    while True:
        try:
            user_in = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting RailSahayak CLI. Goodbye!")
            return 0

        if not user_in:
            continue
        if user_in.lower() in {"/quit", "/exit", "exit", "quit"}:
            print("Goodbye!")
            return 0
        if user_in.lower() == "/reset":
            dm.sessions.reset_session(session_id)
            dm.booking_service.reset()
            print("[Session and mock booking inventory reset to initial seed state.]\n")
            continue
        if user_in.lower() == "/state":
            st = dm.sessions.get_or_create(session_id).to_public_dict()
            print(json.dumps(st, indent=2))
            print()
            continue
        if user_in.lower() == "/pnrs":
            for b in dm.booking_service.list_bookings():
                print(
                    f"  {b.pnr} | {b.status:<10} | {b.train_number} {b.train_name:<32} | "
                    f"{b.origin_code}->{b.destination_code} | {b.travel_date_iso} {b.departure_time} | "
                    f"{b.travel_class} | Rs.{b.fare.total_payable:,.2f}"
                )
            print()
            continue

        resp = dm.process_turn(session_id, user_in)
        print(
            f"\n[Intent: {resp.intent} ({resp.intent_confidence:.2f}) | "
            f"Flow: {resp.active_flow or 'idle'} | Awaiting: {resp.awaiting_slot or 'none'}]"
        )
        print(f"Assistant:\n{resp.reply}\n")


if __name__ == "__main__":
    sys.exit(main())
