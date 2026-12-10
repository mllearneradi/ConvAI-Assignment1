# Lab Test Booking Assistant (Group 144 – Conversational AI Assignment 1)

Task-oriented chatbot that (1) explains **test preparation** from a sample lab guide, (2) **books a mock
home-collection slot**, and (3) **reschedules / cancels / looks up** bookings. Synthetic data, mock back-end.

## How to run

**Requirements:** Python 3.9+, ~1 GB free disk and 2 GB+ RAM if you use the optional LLM (CPU only, no GPU needed).

### 1. Get the code and install
```bash
git clone https://github.com/mllearneradi/ConvAI-Assignment1.git
cd ConvAI-Assignment1
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. (Optional) Download the local LLM
The app works without it (rule-based only). The LLM adds a validated second chance for unusual phrasings.
```bash
python download_model.py             # one time, ~1 GB, saves to models/Qwen2.5-0.5B-Instruct
```
`models/` is git-ignored, so **every team member downloads it on their own machine**. It is picked up automatically afterwards.
Without the download, use `LAB_USE_LLM=0` (below) or `LAB_LOCAL_FILES_ONLY=0` to fetch it from the Hugging Face Hub on first run.

### 3. Start the assistant
```bash
python main.py                       # command-line chat (type 'exit' to quit)
streamlit run app.py                 # web UI at http://localhost:8501
```
Rule-based only (no model, fastest): `LAB_USE_LLM=0 python main.py`

### 4. Run the tests (no model needed)
```bash
python -m pytest -q tests            # 28 tests
```

### 5. Try these conversations
| Type | Result |
|---|---|
| `How should I prepare for a lipid profile?` | Preparation text, offers to book; reply `yes` to continue |
| `Book a CBC for Rahul Sharma tomorrow at 9am in Andheri West` | Booking summary; reply `yes` to get a booking ID |
| `make it Friday instead` (at the summary) | Date updated and slot availability re-checked |
| `Reschedule LAB001 to 3pm` | From/To summary; reply `yes` to apply |
| `status of LAB001` / `cancel LAB002` | Lookup / cancel (cancel asks for confirmation) |
| `Book a Lipid Profile on 2026-12-10 at 10am in Borivali West` | Slot taken, so free slots are offered |
| `what's the weather` | Out-of-scope reply |

Say `stop` to drop the current request and `reset` to restart. Sample bookings: `LAB001` (Borivali West, 2026-12-10 10:00) and `LAB002` (Andheri West, 2026-12-11 11:00). "Tomorrow"/"Friday" are relative to your computer's clock.

### Configuration (environment variables, see `.env.example`)
| Variable | Default | Meaning |
|---|---|---|
| `LAB_USE_LLM` | `1` | `0` = rule-based only |
| `LAB_LOCAL_FILES_ONLY` | `1` | `0` = allow downloading the model from the Hub |
| `LAB_MODEL_NAME` | `models/Qwen2.5-0.5B-Instruct` if present, else the Hub id | Model path or id |
| `LAB_BOOKINGS_FILE` | `bookings.json` | Point at a copy to keep the sample data untouched, e.g. `cp bookings.json /tmp/b.json && LAB_BOOKINGS_FILE=/tmp/b.json python main.py` |

Confirmed bookings are written to `bookings.json`; restore it with `git checkout bookings.json`.

### Troubleshooting
- **`No module named streamlit/torch`**: re-run `pip install -r requirements.txt` inside the activated venv.
- **"Local LLM unavailable" warning**: the model isn't downloaded; the app continues rule-based. Run `python download_model.py`.
- **First LLM reply is slow**: the model loads on first use; later calls take ~1-9 s on CPU and only happen when the rules find nothing.

## Design
| Module | Role |
|---|---|
| `nlu.py` | Rule-based intent + entity extraction (test, date, time, location, name, booking ID); date/time parsing and validation; optional LLM intent fallback |
| `manager.py` | Dialogue manager: state machine (`flow` × `stage`), slot filling, corrections, confirmation, error handling |
| `BookingService.py` | Mock back-end over `tests.json` (lab guide) and `bookings.json` (slot capacity, atomic writes) |
| `model_loader.py` | Lazy, failure-tolerant wrapper for the local Qwen model |
| `config.py` | Tests/aliases, areas, slot grid (hourly 07:00–18:00, 1 booking per slot per area), env settings |

Pipeline: user text → `nlu` (intent, entities, validation) → `manager` (state update, next question or confirmation)
→ `BookingService` (only after an explicit *Yes*) → reply. State (`flow`, `stage`, `entities`, `pending`) persists across turns,
so "make it Friday instead" updates the date and re-checks slot availability.
### Where the LLM (Qwen2.5-0.5B-Instruct) is used
Rules run first (deterministic, fast, testable). The local LLM is a *second chance* when the rules find nothing:
1. **Intent fallback** - only if the message contains a lab-related word (otherwise it is treated as out of scope).
2. **Entity extraction for `date`, `time` and `patient_name`** - e.g. "the fifth of January", "nine in the morning", "the patient goes by priya nair".

Testing the real 0.5B model showed it hallucinates (it invented tests, areas and wrong years from vague text), so its output is
never trusted directly. Every value is re-validated and must be *grounded in the user's own words*: names must be typed by the
user (and not be words like "sister"), dates need a typed month name (the year is computed in code), times need the hour typed
as a digit or word. Tests, areas and booking IDs are rule-only. Ungrounded or invalid LLM values are dropped and the assistant re-asks.

## Capabilities vs. assignment checklist
- Handles several details in one message ("Book a CBC for Rahul tomorrow 9am in Andheri West"), asks for whatever is missing, and accepts corrections at any time.
- Checks the test name (aliases allowed), the area, the date (today or later, within 60 days), the hourly slot and whether the slot is free. If it is taken, free slots are offered.
- Booking, rescheduling and cancelling always need a Yes, and the reply reports the real result from the service.
- Handles failures: unknown booking ID, ambiguous patient name (candidates are listed), cancelled booking, a slot taken between confirming and saving, an unreadable data file and out-of-scope text.

## Example conversations
```
You: How should I prepare for a lipid profile?   → preparation text, offers to book
You: yes → asks date, area, time (lists free slots), patient name → summary → "No, make it 12pm" → updated summary → Yes → "Booked! LAB003"
You: Reschedule LAB001 to 11am → From/To summary → Yes → "rescheduled"
```
`tests/test_scenarios.py` contains the scenario tests (S1-S7), the negative and edge tests (N1-N9), the mocked-LLM tests (L1-L10) and a config check.

## Known limitations
- Entity extraction is rule-based. Unusual phrasings (for example "the 3rd Friday of next month") and lower-case names outside a "name is …" pattern may be missed, and the assistant then asks again.
- The LLM is a checked second chance for intent and for date, time and name only. It never writes replies, and relative dates such as "a week from Monday" are understood only if the rules cover them.
- A real LLM call takes about 1 to 9 seconds on a CPU, and it happens only when the rules find nothing.
- One patient per booking, no phone or ID verification, and JSON-file storage is not safe for many users at once.
- Phase II ideas: retrieval over a richer lab guide, LLM entity extraction, multi-patient bookings and evaluation metrics.

## Note on commits
Some team members work on office machines where they could not commit or push to GitHub. In those cases the code was shared
over the team channel and another member committed it on their behalf. Commit authorship in the history therefore does not always
match who wrote a file. The contribution matrix in the project report lists the owner of each module.
