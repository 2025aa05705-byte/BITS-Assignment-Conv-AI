"""Simple Streamlit Chatbot for Railway Ticket Assistant (BITS Group 175).

Module Owner: Vishal Pandey (BITS ID: 2025aa05705 | GitHub: vatsavish-commits)
Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from rail_assistant.dialogue.manager import DialogueManager

SESSION_ID = "streamlit-session"

SAMPLE_PROMPTS = [
    ("Ambiguous Stations", "What trains run from Delhi to Mumbai this Saturday and how much is 3A?"),
    ("Book Ticket", "Book 2 tickets on Mumbai Rajdhani from New Delhi to Mumbai Central"),
    ("Change Date/Class", "Book 2 Chair Car tickets on Vande Bharat from KSR Bengaluru to Chennai Central this Thursday"),
    ("Cancel PNR", "Cancel my ticket with PNR RLY204819"),
    ("Compare Fares", "Compare 2A and 3A fares for 2 adults and 1 senior citizen from Howrah to New Delhi on Sunday"),
    ("Out of Scope", "Book a hotel room and Uber cab near Mumbai Central"),
]


def init_session() -> None:
    """Initialize DialogueManager and chat history in Streamlit session state."""
    if "dm" not in st.session_state:
        st.session_state.dm = DialogueManager()
    if "messages" not in st.session_state:
        welcome = st.session_state.dm.process_turn(SESSION_ID, "Hello")
        st.session_state.messages = [
            {"role": "assistant", "content": welcome.reply}
        ]
        st.session_state.last_response = welcome


def handle_user_input(user_text: str) -> None:
    """Send one user message through DialogueManager and append turn to chat history."""
    cleaned = user_text.strip()
    if not cleaned:
        return
    st.session_state.messages.append({"role": "user", "content": cleaned})
    resp = st.session_state.dm.process_turn(SESSION_ID, cleaned)
    st.session_state.messages.append({"role": "assistant", "content": resp.reply})
    st.session_state.last_response = resp


def reset_chat() -> None:
    """Reset dialogue state and mock booking inventory back to initial seed state."""
    dm: DialogueManager = st.session_state.dm
    dm.sessions.reset_session(SESSION_ID)
    dm.booking_service.reset()
    welcome = dm.process_turn(SESSION_ID, "Hello")
    st.session_state.messages = [{"role": "assistant", "content": welcome.reply}]
    st.session_state.last_response = welcome


def main() -> None:
    st.set_page_config(
        page_title="Railway Ticket Assistant - Group 175",
        layout="wide",
    )
    init_session()
    dm: DialogueManager = st.session_state.dm

    # Sidebar: Controls, Sample Prompts, Dialogue State, and Mock PNR List
    with st.sidebar:
        st.header("Group 175 - Controls")
        if st.button("Reset Conversation", use_container_width=True):
            reset_chat()
            st.rerun()

        st.subheader("Quick Sample Prompts")
        for label, sample_text in SAMPLE_PROMPTS:
            if st.button(label, key=f"sample_{label}", use_container_width=True):
                handle_user_input(sample_text)
                st.rerun()

        st.subheader("Current Dialogue State")
        state_dict = dm.sessions.get_or_create(SESSION_ID).to_public_dict()
        st.write(
            {
                "Intent": getattr(st.session_state.get("last_response"), "intent", "-"),
                "Active Flow": state_dict.get("active_flow") or "idle",
                "Origin": state_dict.get("origin") or "-",
                "Destination": state_dict.get("destination") or "-",
                "Date": state_dict.get("travel_date_iso") or "-",
                "Class": state_dict.get("selected_class")
                or ", ".join(state_dict.get("queried_classes") or [])
                or "-",
                "Passengers": state_dict.get("passengers") or "1 Adult",
                "Awaiting": state_dict.get("awaiting_slot") or "-",
                "Pending Confirm": state_dict.get("pending_confirmation") or "-",
                "PNR": state_dict.get("target_pnr") or state_dict.get("last_booked_pnr") or "-",
            }
        )

        st.subheader("Mock PNR Records")
        pnr_rows = [
            {
                "PNR": b.pnr,
                "Train": b.train_number,
                "Route": f"{b.origin_code}-{b.destination_code}",
                "Class": b.travel_class,
                "Status": b.status,
            }
            for b in dm.booking_service.list_bookings()
        ]
        st.dataframe(pnr_rows, hide_index=True, use_container_width=True)

    # Main Chat Window
    st.title("Railway Ticket Assistant")
    st.caption(
        "BITS Pilani Conversational AI (S1-26_AIMLCZG521) | Group 175: Preeti Pal, Sourav Agarwal, Sagar Konde, Vishal Pandey"
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Suggested quick replies for current turn
    last_resp = st.session_state.get("last_response")
    if last_resp and last_resp.suggestions:
        cols = st.columns(min(len(last_resp.suggestions), 4))
        for idx, suggestion in enumerate(last_resp.suggestions[:4]):
            if cols[idx].button(suggestion, key=f"sug_{len(st.session_state.messages)}_{idx}"):
                handle_user_input(suggestion)
                st.rerun()

    user_prompt = st.chat_input(
        "Type your question (e.g., 'Trains from Delhi to Mumbai this Saturday' or 'Cancel PNR RLY204819')..."
    )
    if user_prompt:
        handle_user_input(user_prompt)
        st.rerun()


if __name__ == "__main__":
    main()
