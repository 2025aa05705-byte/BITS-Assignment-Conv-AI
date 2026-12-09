# Railway Ticket Assistant - Group 175

Course: Conversational AI (S1-26_AIMLCZG521) - BITS Pilani WILP  
Assessment: Assignment 1 (Phase I - Core Implementation) | Tag: `assignment-1`  
Topic (Group 175): Answer fare and schedule questions from a sample timetable, resolve ambiguous station names, and simulate booking or cancellation with the applicable charges.

## Team Members (Group 175)

| Member | BITS ID | GitHub | Owned Module | Key Files |
|---|---|---|---|---|
| Preeti Pal | 2025aa05988 | preetisha5 | Module 1: NLU & Station Disambiguation | `rail_assistant/nlu/`, `data/intent_training_data.json`, `tests/test_member1_nlu_stations.py` |
| Sourav Agarwal | 2025aa05978 | hapsourav | Module 2: Multi-Turn Dialogue State & Validation | `rail_assistant/dialogue/`, `tests/test_member2_dialogue_dst.py`, `tests/test_e2e_scenarios.py` |
| Sagar Konde | 2025aa05923 | coderwings | Module 3: Timetable Search & Fare Calculation | `rail_assistant/services/timetable_service.py`, `rail_assistant/services/fare_engine.py`, `data/stations.json`, `data/timetable.json`, `data/fare_rules.json`, `tests/test_member3_timetable_fare.py` |
| Vishal Pandey | 2025aa05705 | vatsavish-commits | Module 4: Booking/Cancellation Service & Streamlit UI | `app.py`, `rail_assistant/services/booking_service.py`, `rail_assistant/nlg/response_generator.py`, `rail_assistant/cli.py`, `data/bookings_seed.json`, `tests/test_member4_booking_app.py` |

## Features

1. Understands free-text railway queries with multiple details in one message (origin, destination, date, class, passengers, PNR).
2. Resolves ambiguous city names with multiple stations (Delhi, Mumbai, Bengaluru, Kolkata, Hyderabad, Chennai) and common spelling typos.
3. Tracks multi-turn conversation state and updates fare/availability when the user changes date, class, or passenger count mid-conversation.
4. Searches a 17-train multi-stop synthetic timetable and calculates itemized fares (base fare, senior/child concessions, reservation/superfast fees, 5% AC GST, convenience fee).
5. Simulates ticket booking and slab-based ticket cancellation (Rules C1 to C6) only after explicit user confirmation.

## Local Setup & Run Instructions

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run the Streamlit Chatbot

```bash
streamlit run app.py
```

### Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (`vatsavish-commits/BITS-Assignment-1-Conv-AI`).
2. Go to https://share.streamlit.io and click **Create app**.
3. Select repository `vatsavish-commits/BITS-Assignment-1-Conv-AI`, branch `main`, and main file path `app.py`.
4. Click **Deploy** (no external API keys required).

### Run Terminal CLI or Automated Tests

```bash
python -m rail_assistant.cli
pytest -v
```
