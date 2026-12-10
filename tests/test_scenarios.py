"""Functional tests: each runs a conversation against a temp copy of the mock data (LLM disabled)."""
import datetime
import json
import os
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["LAB_USE_LLM"] = "0"

import config  # noqa: E402
import nlu  # noqa: E402
import manager  # noqa: E402
from BookingService import BookingService  # noqa: E402

TODAY = datetime.date(2026, 12, 10)  # a Thursday


@pytest.fixture(autouse=True)
def fixed_today(monkeypatch):
    monkeypatch.setattr(nlu, "today", lambda: TODAY)


@pytest.fixture
def svc(tmp_path):
    shutil.copy(os.path.join(ROOT, "bookings.json"), tmp_path / "bookings.json")
    shutil.copy(os.path.join(ROOT, "tests.json"), tmp_path / "tests.json")
    return BookingService(str(tmp_path / "bookings.json"), str(tmp_path / "tests.json"))


class Chat:
    def __init__(self, svc):
        self.svc, self.state = svc, manager.new_state()

    def say(self, msg):
        self.state = manager.process_message(msg, self.state, self.svc)
        return self.state["response"]


@pytest.fixture
def chat(svc):
    return Chat(svc)


# ---------------- scenarios ----------------
def test_S1_preparation_then_book_offer(chat):
    r = chat.say("How do I prepare for a lipid profile?")
    assert "Fasting for 9-12 hours" in r and "book a home collection" in r
    r = chat.say("yes")  # follow-up resolved against earlier context (test already known)
    assert "date" in r.lower() and chat.state["entities"]["test_name"] == "Lipid Profile"


def test_S2_book_all_details_at_once(chat, svc):
    r = chat.say("Book a CBC for Rahul Sharma tomorrow at 9am in Andheri West")
    assert "Please review your booking" in r and "2026-12-11" in r and "09:00" in r
    assert svc.get_booking("LAB003") is None  # nothing written before confirmation
    r = chat.say("yes")
    assert "LAB003" in r and svc.get_booking("LAB003")["patient_name"] == "Rahul Sharma"


def test_S3_multi_turn_booking(chat, svc):
    assert "Which test" in chat.say("I want to book a test")
    assert "date" in chat.say("Thyroid Profile").lower()
    assert "area" in chat.say("2026-12-15").lower()
    assert "what time" in chat.say("Borivali West").lower()
    assert "patient" in chat.say("2pm").lower()
    assert "Please review" in chat.say("Priya")
    assert "LAB003" in chat.say("yes")
    b = svc.get_booking("LAB003")
    assert (b["date"], b["time"], b["location"], b["patient_name"]) == ("2026-12-15", "14:00", "Borivali West", "Priya")


def test_S4_correction_before_confirmation(chat, svc):
    chat.say("Book a Lipid Profile for Amit on 2026-12-14 at 8am in Andheri West")
    r = chat.say("make it Friday instead")
    assert "Updated date from 2026-12-14 to 2026-12-11" in r and "2026-12-11" in r
    r = chat.say("actually 12pm")
    assert "Updated time" in r and "12:00" in r
    chat.say("yes")
    assert svc.get_booking("LAB003")["date"] == "2026-12-11"


def test_S5_reschedule_time(chat, svc):
    r = chat.say("Reschedule LAB001 to 2026-12-12 at 3pm")
    assert "From: 2026-12-10 10:00" in r and "To: 2026-12-12 15:00" in r
    assert svc.get_booking("LAB001")["date"] == "2026-12-10"  # unchanged until confirmed
    r = chat.say("yes")
    assert "rescheduled" in r
    b = svc.get_booking("LAB001")
    assert (b["date"], b["time"]) == ("2026-12-12", "15:00")


def test_S6_reschedule_multi_turn_time_only(chat, svc):
    assert "What new date" in chat.say("I want to change my booking LAB002")
    r = chat.say("make it 4pm")
    assert "To: 2026-12-11 16:00" in r
    chat.say("yes")
    assert svc.get_booking("LAB002")["time"] == "16:00"


def test_S7_lookup_and_cancel(chat, svc):
    assert "Rahul" in chat.say("status of LAB001")
    assert "about to cancel" in chat.say("cancel LAB002")
    assert svc.get_booking("LAB002")["status"] == "confirmed"
    assert "cancelled" in chat.say("yes")
    assert svc.get_booking("LAB002")["status"] == "cancelled"
    assert "already cancelled" in chat.say("reschedule LAB002 to tomorrow")


# ---------------- negative / edge ----------------
def test_N1_slot_unavailable_offers_alternatives(chat):
    r = chat.say("Book a Lipid Profile for Sam on 2026-12-10 at 10:00 in Borivali West")  # LAB001 holds it
    assert "already booked" in r and "10:00" not in r.split("Available slots that day:")[1]
    r = chat.say("11am")
    assert "Please review" in r and "11:00" in r


def test_N2_invalid_values_rejected(chat):
    assert "in the past" in chat.say("Book a CBC for Sam on 2026-12-01 in Andheri")
    assert "doesn't exist" in chat.say("2026-02-30")
    assert "hourly" in chat.say("10:30")
    assert chat.state["entities"].get("date") is None


def test_N3_unknown_booking_and_ambiguity(chat, svc):
    assert "couldn't find a booking with ID LAB999" in chat.say("lookup LAB999")
    chat.say("stop")
    svc.save_booking({"booking_id": "LAB003", "test_name": "Thyroid Profile", "date": "2026-12-20",
                      "time": "09:00", "location": "Andheri West", "patient_name": "Rahul Verma"})
    r = chat.say("show my booking, patient name is Rahul")
    assert "several bookings" in r and "LAB001" in r and "LAB003" in r
    assert "Thyroid Profile" in chat.say("LAB003")


def test_N4_out_of_scope_and_garbage(chat):
    assert "only help with lab tests" in chat.say("what's the weather today?")
    assert "only help with lab tests" in chat.say("asdf qwer")
    assert "type your request" in chat.say("   ")
    assert "only help with lab tests" in chat.say("yes")


def test_N5_bare_yes_with_nothing_pending_writes_nothing(chat, svc):
    before = open(svc.bookings_file).read()
    chat.say("yes")
    assert open(svc.bookings_file).read() == before


def test_N6_service_failure_reported(chat, svc):
    open(svc.bookings_file, "w").write("{not json")
    r = chat.say("status of LAB001")
    assert "unavailable" in r and "Nothing has been changed" in r


def test_N7_slot_taken_between_confirm_and_save(chat, svc):
    chat.say("Book a CBC for Zoe on 2026-12-20 at 9am in Andheri West")
    svc.save_booking({"booking_id": "LAB050", "test_name": "Knee X-Ray", "date": "2026-12-20", "time": "09:00",
                      "location": "Andheri West", "patient_name": "Other"})
    r = chat.say("yes")
    assert "just taken" in r and svc.get_booking("LAB003") is None


def test_N8_stop_midway_and_unknown_test(chat):
    chat.say("book a test")
    r = chat.say("MRI brain")
    assert "didn't catch" in r and "Lipid Profile" in r  # re-asks, listing the supported tests
    assert "stopped" in chat.say("never mind")
    assert chat.state["flow"] is None


def test_N9_last_name_added_or_name_changed_after_summary(chat):
    chat.say("Book a CBC tomorrow 9am Andheri West for Rahul")
    r = chat.say("also add last name Sharma")
    assert "Patient: Rahul Sharma" in r
    r = chat.say("change patient name to Rahul Verma")
    assert "Patient: Rahul Verma" in r
    chat.say("stop")
    chat.say("Book a CBC tomorrow 9am Andheri West for Rahul")
    assert "Patient: Rahul Gupta" in chat.say("Gupta")  # bare surname completes a one-word name


def test_config_matches_lab_guide(svc):
    assert set(svc.list_tests()) == set(config.TEST_ALIASES)


# ---------------- LLM entity extraction (mocked model) ----------------
@pytest.fixture
def llm(monkeypatch):
    """Turn the LLM on with a scripted reply. Only entity prompts get the scripted JSON."""
    box = {"reply": "{}", "calls": 0}

    def fake(system_prompt, user_prompt, **kw):
        if "extract details" in system_prompt:
            box["calls"] += 1
            return box["reply"]
        return None

    monkeypatch.setattr(config, "USE_LOCAL_LLM", True)
    monkeypatch.setattr(nlu, "generate_response", fake)
    return box


def test_L1_llm_fills_what_rules_miss(chat, llm):
    chat.say("book a lipid profile for Asha in Andheri West at 9am")
    llm["reply"] = '{"date": "2027-01-05", "time": null}'
    r = chat.say("the fifth of January please")  # rules cannot parse "fifth"
    assert llm["calls"] >= 1 and "2027-01-05" in r and "Please review" in r


def test_L2_llm_not_called_when_rules_succeed(chat, llm):
    chat.say("Book a CBC for Rahul tomorrow 9am Andheri West")
    assert llm["calls"] == 0


def test_L3_hallucinated_values_are_dropped(chat, llm):
    chat.say("book a test")
    # none of these appear in / are supported by the user's message
    llm["reply"] = ('{"test_name": "MRI Brain", "patient_name": "Rahul Sharma", '
                    '"date": "2026-12-20", "location": "Mars", "time": "10:00"}')
    r = chat.say("hmm let me think")
    assert chat.state["entities"] == {} and "didn't catch" in r


def test_L4_llm_date_still_validated(chat, llm):
    chat.say("book a cbc for Sam in Andheri West at 9am")
    llm["reply"] = '{"date": "2026-11-01"}'
    r = chat.say("first of November 2026")
    assert "in the past" in r and not chat.state["entities"].get("date")


def test_L5_llm_name_must_be_in_user_text(chat, llm):
    chat.say("book a cbc tomorrow 9am Andheri West")
    llm["reply"] = '{"patient_name": "Priya Nair"}'
    chat.say("it is for my sister")  # name not typed by the user -> rejected
    assert not chat.state["entities"].get("patient_name")
    llm["reply"] = '{"patient_name": "Priya Nair"}'
    r = chat.say("the patient goes by priya nair")
    assert "Patient: Priya Nair" in r


def test_L7_wrong_year_from_llm_is_corrected_by_code(chat, llm):
    chat.say("book a lipid profile for Asha in Andheri West at 9am")
    llm["reply"] = '{"date": "2026-01-05"}'  # the real 0.5B model returned this for "fifth of January"
    assert "2027-01-05" in chat.say("the fifth of January please")


def test_L8_llm_time_must_match_words_in_message(chat, llm):
    chat.say("book a cbc for Asha tomorrow in Andheri West")
    llm["reply"] = '{"time": "09:00"}'
    assert "Time: 09:00" in chat.say("nine in the morning")      # "nine" is in the message
    chat.say("no")
    llm["reply"] = '{"time": "16:00"}'
    chat.say("some other time")                                   # no matching hour word -> ignored
    assert chat.state["entities"]["time"] == "09:00"


def test_L9_llm_intent_needs_lab_word(llm, monkeypatch):
    monkeypatch.setattr(nlu, "generate_response", lambda *a, **k: '{"intent": "lookup", "confidence": 0.99}')
    assert nlu.detect_intent_with_llm("what is the capital of France") is None
    assert nlu.detect_intent_with_llm("could you check my sample report") == "lookup"


def test_L10_relationship_words_are_not_names(chat, llm):
    chat.say("book a cbc tomorrow 9am Andheri West")
    llm["reply"] = '{"patient_name": "sister"}'
    r = chat.say("it is for my sister")
    assert not chat.state["entities"].get("patient_name") and "patient's name" in r


def test_preparation_intent_with_words_between():
    assert nlu.detect_intent("anything to know before my cholesterol test") == "preparation"


def test_L6_llm_failure_is_harmless(chat, llm):
    llm["reply"] = "not json at all"
    assert "On which date" in chat.say("book a cbc")  # nothing extracted, nothing crashed, normal question
