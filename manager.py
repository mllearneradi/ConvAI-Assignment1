"""Dialogue manager for the Lab Test Booking Assistant (Group 144).

state = {
  flow:     None | book | reschedule | cancel | lookup | preparation   (what we are doing)
  stage:    None | collect | confirm                                   (where we are in it)
  entities: values gathered so far (test_name, date, time, location, patient_name, booking_id)
  pending:  the field we just asked the user for
  offer:    a follow-up we proposed (e.g. book the test whose preparation we just explained)
  response: the assistant's latest reply
}
Nothing is written to the mock back-end until the user has explicitly confirmed.
"""
import logging

import config
import nlu
from BookingService import BookingService, BookingServiceError, SlotUnavailableError

log = logging.getLogger(__name__)

BOOK_FIELDS = ["test_name", "date", "location", "time", "patient_name"]
LABELS = {"test_name": "test", "date": "date", "time": "time", "location": "location",
          "patient_name": "patient name", "booking_id": "booking ID"}
INTENT_TO_FLOW = {"book": "book", "reschedule": "reschedule", "cancel": "cancel",
                  "lookup": "lookup", "preparation": "preparation"}

HELP = ("Hi! I'm the Lab Test Booking Assistant. I can:\n\n"
        "- explain how to prepare for a test (e.g. \"How do I prepare for a Lipid Profile?\")\n"
        "- book a home sample collection (e.g. \"Book a CBC for Rahul tomorrow at 10am in Andheri West\")\n"
        "- reschedule, cancel or look up a booking (e.g. \"Reschedule LAB001 to Friday 11am\")")
OUT_OF_SCOPE = ("Sorry, I can only help with lab tests: preparation guidance, booking a home collection, "
                "and rescheduling, cancelling or looking up a booking.")
SERVICE_DOWN = ("Sorry, the booking service is unavailable right now, so I couldn't complete that. "
                "Nothing has been changed - please try again in a moment.")


# public API
def new_state():
    return {"flow": None, "stage": None, "entities": {}, "pending": None, "offer": None,
            "response": None, "history": []}


def process_message(message, state=None, service=None):
    """Handle one user turn. Always returns the (updated) state with a non-empty 'response'."""
    if not isinstance(state, dict):
        state = {}
    for key, default in new_state().items():
        state.setdefault(key, default)
    service = service or BookingService()
    try:
        reply = _handle(message or "", state, service)
    except BookingServiceError as exc:
        log.error("Service error: %s", exc)
        reply = SERVICE_DOWN
    except Exception:  # noqa: BLE001 - never crash the chat loop
        log.exception("Unexpected error")
        reply = "Sorry, something went wrong on my side. Nothing has been changed - please try again."
    state["response"] = reply
    state["history"] = (state["history"] + [(message, reply)])[-20:]
    return state


# routing
def _reset(state, offer=None):
    state.update(flow=None, stage=None, entities={}, pending=None, offer=offer)


def _handle(message, state, service):
    text = message.strip()
    if not text:
        return "Please type your request, for example: \"I want to book a Lipid Profile\"."
    if text.lower() in {"reset", "restart"}:
        _reset(state)
        return "Conversation reset. " + HELP

    values, errors = nlu.extract_entities(text, state["pending"])
    intent = nlu.detect_intent(text)
    yn = nlu.yes_no(text)
    flow = state["flow"]
    if flow == "book":
        _name_followup(state, text, values, errors, intent, yn)

    if flow:
        # Abort words, or "cancel" while booking/rescheduling something (without naming a booking).
        if nlu.is_abort(text) or (intent == "cancel" and flow in ("book", "reschedule")
                                  and "booking_id" not in values):
            _reset(state)
            return "Okay, I've stopped that request. Nothing was changed. How else can I help?"

        new_flow = INTENT_TO_FLOW.get(intent)
        # "change the date to Friday" while booking is a correction, not a reschedule of an old booking.
        is_correction = flow == "book" and new_flow == "reschedule" and "booking_id" not in values
        if new_flow and new_flow != flow and not is_correction and not (yn and state["stage"] == "confirm"):
            carry = {k: v for k, v in state["entities"].items() if k == "test_name"}
            return _start(state, service, new_flow, carry, values, errors, text, yn)

        _llm_assist(flow, text, values, errors, yn)
        if state["stage"] == "confirm":
            return _on_confirm(state, service, values, errors, yn)
        return _on_collect(state, service, values, errors)

    # ---- no active flow ----
    offer, state["offer"] = state["offer"], None
    if yn == "yes" and offer and not intent:
        return _start(state, service, "book", {"test_name": offer}, values, errors, text, yn)
    if yn == "no" and offer and not intent:
        return "No problem. Let me know if you need anything else."
    new_flow = INTENT_TO_FLOW.get(intent)
    if not new_flow and not values and not errors and not nlu.is_greeting(text):
        llm_intent = nlu.detect_intent_with_llm(text)
        new_flow = INTENT_TO_FLOW.get(llm_intent)
    if not new_flow and "booking_id" in values:
        new_flow = "lookup"
    if new_flow:
        return _start(state, service, new_flow, {}, values, errors, text, yn)
    if nlu.is_greeting(text):
        return HELP
    if values.get("test_name"):
        state["offer"] = values["test_name"]
        return ("I can explain how to prepare for the %s or book a home collection for it. "
                "Which would you like? (say \"preparation\" or \"book\")" % values["test_name"])
    if errors:
        return "\n".join(errors)
    return OUT_OF_SCOPE


# Only fields whose LLM output can be verified against the user's own words (see nlu.LLM_FIELDS).
LLM_WANTED = {"book": ["date", "time", "patient_name"], "reschedule": ["date", "time"],
              "cancel": ["patient_name"], "lookup": ["patient_name"], "preparation": []}


def _llm_assist(flow, text, values, errors, yn):
    """Second chance: when the rules found nothing, let the local LLM try. Its output is validated by
    nlu.validate_llm_entities (real tests/areas only, names must appear in the user's text, dates/times re-checked)."""
    if values or errors or yn or not flow:
        return
    found, problems = nlu.llm_extract_entities(text, LLM_WANTED.get(flow, []))
    if found or problems:
        log.info("LLM supplied %s", found)
    values.update(found)
    errors.extend(problems)


def _name_followup(state, text, values, errors, intent, yn):
    """While booking, 'add last name Sharma' or a bare 'Sharma' completes/changes the patient name."""
    current = state["entities"].get("patient_name")
    if not current or "patient_name" in values:
        return
    surname = nlu.find_surname(text)
    if not surname and state["stage"] == "confirm" and not values and not errors and not intent and not yn:
        surname = nlu.looks_like_name(text)
        if surname and len(surname.split()) > 1:
            values["patient_name"] = surname  # a full new name replaces the old one
            return
        if surname and len(current.split()) > 1:
            return  # a lone word after a full name is ambiguous: don't guess, let the bot re-ask
    if surname and surname.lower() not in current.lower().split():
        values["patient_name"] = "%s %s" % (current, surname)


def _start(state, service, flow, carry, values, errors, text="", yn=None):
    _llm_assist(flow, text, values, errors, yn)
    state.update(flow=flow, stage="collect", entities=dict(carry), pending=None, offer=None)
    notes = _apply(state, values)
    return _join(notes, errors, _advance(state, service))


def _on_collect(state, service, values, errors):
    if not values and not errors and state["pending"]:
        return "Sorry, I didn't catch that.\n\n" + _question(state["pending"], state, service)
    notes = _apply(state, values)
    return _join(notes, errors, _advance(state, service))


def _on_confirm(state, service, values, errors, yn):
    changed = any(state["entities"].get(k) != v for k, v in values.items())
    notes = _apply(state, values)
    if changed or errors:  # user is changing something -> re-validate and re-summarise
        state["stage"] = "collect"
        return _join(notes, errors, _advance(state, service))
    if yn == "yes":
        return _execute(state, service)
    if yn == "no":
        if state["flow"] == "cancel":
            _reset(state)
            return "Okay, I've kept your booking as it is. Nothing was changed."
        state["pending"] = None
        return ("No problem, nothing has been done yet. Tell me what to change (for example a new date, "
                "time or location), or say \"stop\" to drop this request.")
    return "Please reply Yes to confirm or No to change something.\n\n" + _summary(state, service)


def _apply(state, values):
    """Store extracted values. Overwriting an earlier answer is a correction and is acknowledged."""
    ents, notes = state["entities"], []
    for key, value in values.items():
        old = ents.get(key)
        if old and old != value:
            notes.append("Updated %s from %s to %s." % (LABELS[key], old, value))
        ents[key] = value
    return notes


def _join(notes, errors, body):
    return "\n".join(notes + errors + ([""] if (notes or errors) else []) + [body])


# flows
def _advance(state, service):
    return {"book": _advance_book, "reschedule": _advance_reschedule, "cancel": _advance_cancel,
            "lookup": _advance_lookup, "preparation": _advance_preparation}[state["flow"]](state, service)


def _tests_list(service):
    return ", ".join(service.list_tests())


def _question(field, state, service=None):
    ents = state["entities"]
    if field == "test_name":
        return "Which test would you like? Available: %s." % ", ".join(config.TEST_ALIASES)
    if field == "date":
        return "On which date? (e.g. 2026-12-14, tomorrow, or Friday)"
    if field == "location":
        return "Which area should we collect from? We serve: %s." % ", ".join(config.SUPPORTED_LOCATIONS)
    if field == "time":
        slots = ""
        if service and ents.get("date") and ents.get("location"):
            slots = " Available: %s." % ", ".join(service.available_slots(ents["date"], ents["location"]))
        return "At what time? Slots are hourly from %s to %s.%s" % (
            config.SLOT_TIMES[0], config.SLOT_TIMES[-1], slots)
    if field == "patient_name":
        return "What is the patient's name?"
    if field == "booking_id":
        return "Please share the booking ID (for example LAB001), or the patient's name."
    if field == "new_slot":
        return "What new date and/or time would you like? (e.g. \"tomorrow 11am\" or just \"Friday\")"
    return "Could you rephrase that?"


def _ask(state, field, service=None):
    state["pending"] = field
    return _question(field, state, service)


def _slot_problem(state, service, date, location, time, exclude_id=None):
    """If the slot can't be had, clear what must be re-asked and return the explanation."""
    ents = state["entities"]
    if service.is_slot_available(date, location, time, exclude_id):
        return None
    slots = service.available_slots(date, location, exclude_id)
    if slots:
        ents["time"] = None
        state["pending"] = "time"
        return ("Sorry, %s on %s at %s is already booked. Available slots that day: %s. Which would you like?"
                % (time, date, location, ", ".join(slots)))
    ents["date"] = ents["time"] = None
    state["pending"] = "date"
    return "Sorry, there are no free slots on %s at %s. Please choose another date." % (date, location)


# ---- book ----
def _advance_book(state, service):
    ents = state["entities"]
    if ents.get("date") and ents.get("location"):  # all slots gone that day? ask for another date now
        if not service.available_slots(ents["date"], ents["location"]):
            gone = ents["date"]
            ents["date"] = None
            return "Sorry, there are no free slots on %s at %s.\n\n%s" % (
                gone, ents["location"], _ask(state, "date"))
    for field in BOOK_FIELDS:
        if not ents.get(field):
            if field == "patient_name" and ents.get("date") and ents.get("location") and ents.get("time"):
                problem = _slot_problem(state, service, ents["date"], ents["location"], ents["time"])
                if problem:
                    return problem
            return _ask(state, field, service)
    problem = _slot_problem(state, service, ents["date"], ents["location"], ents["time"])
    if problem:
        return problem
    state.update(stage="confirm", pending=None)
    return _summary(state, service)


# ---- booking lookup shared by reschedule / cancel / lookup ----
def _resolve_booking(state, service, active_only):
    """Return (booking, None) or (None, reply). Handles missing, unknown, ambiguous and cancelled bookings."""
    ents = state["entities"]
    bid, name = ents.get("booking_id"), ents.get("patient_name")
    if bid:
        booking = service.get_booking(bid)
        if not booking:
            ents["booking_id"] = None
            return None, "I couldn't find a booking with ID %s. Please check the ID and try again." % bid
        if active_only and booking["status"] == "cancelled":
            _reset(state)
            return None, "Booking %s is already cancelled, so it can't be changed." % bid
        return booking, None
    if name:
        matches = service.find_bookings_by_patient(name, active_only)
        if len(matches) == 1:
            ents["booking_id"] = matches[0]["booking_id"]
            return matches[0], None
        ents["patient_name"] = None
        if not matches:
            return None, ("I couldn't find any %sbookings for %s. If you have a booking ID, please share it."
                          % ("active " if active_only else "", name))
        lines = "\n".join("- %s: %s on %s at %s" % (b["booking_id"], b["test_name"], b["date"], b.get("time", "?"))
                          for b in matches)
        state["pending"] = "booking_id"
        return None, "I found several bookings for %s:\n\n%s\n\nWhich booking ID do you mean?" % (name, lines)
    return None, _ask(state, "booking_id")


def _describe(b):
    return ("- Booking ID: %s\n- Test: %s\n- Patient: %s\n- Date: %s\n- Time: %s\n- Location: %s\n- Status: %s"
            % (b["booking_id"], b["test_name"], b["patient_name"], b["date"], b.get("time", "-"),
               b["location"], b["status"]))


# ---- reschedule ----
def _advance_reschedule(state, service):
    ents = state["entities"]
    booking, reply = _resolve_booking(state, service, active_only=True)
    if reply:
        state["pending"] = state["pending"] or "booking_id"
        return reply
    if not (ents.get("date") or ents.get("time")):
        state["pending"] = "new_slot"
        return "Here is your booking:\n\n%s\n\n%s" % (_describe(booking), _question("new_slot", state))
    new_date = ents.get("date") or booking["date"]
    new_time = ents.get("time") or booking["time"]
    if (new_date, new_time) == (booking["date"], booking["time"]):
        ents["date"] = ents["time"] = None
        state["pending"] = "new_slot"
        return "That's the same slot you already have (%s %s). %s" % (new_date, new_time, _question("new_slot", state))
    problem = _slot_problem(state, service, new_date, booking["location"], new_time, booking["booking_id"])
    if problem:
        if not ents.get("date"):
            ents["date"] = None
        return problem
    state.update(stage="confirm", pending=None)
    return _summary(state, service)


# ---- cancel ----
def _advance_cancel(state, service):
    booking, reply = _resolve_booking(state, service, active_only=True)
    if reply:
        state["pending"] = state["pending"] or "booking_id"
        return reply
    state.update(stage="confirm", pending=None)
    return _summary(state, service)


# ---- lookup ----
def _advance_lookup(state, service):
    booking, reply = _resolve_booking(state, service, active_only=False)
    if reply:
        state["pending"] = state["pending"] or "booking_id"
        return reply
    _reset(state)
    return "Here are your booking details:\n\n%s" % _describe(booking)


# ---- preparation ----
def _advance_preparation(state, service):
    test = state["entities"].get("test_name")
    if not test:
        return _ask(state, "test_name")
    info = service.get_preparation(test)
    if not info:
        state["entities"]["test_name"] = None
        return "I couldn't find that test in our lab guide. %s" % _question("test_name", state)
    _reset(state, offer=test)
    return ("Preparation for %s (%s):\n\n%s\n\nWould you like me to book a home collection for this test?"
            % (info["test_name"], info["category"], info["preparations"]))


# confirm / execute
def _summary(state, service):
    ents, flow = state["entities"], state["flow"]
    tail = "\n\nReply Yes to confirm or No to change something."
    if flow == "book":
        return ("Please review your booking:\n\n- Test: %s\n- Patient: %s\n- Date: %s\n- Time: %s\n- Location: %s%s"
                % (ents["test_name"], ents["patient_name"], ents["date"], ents["time"], ents["location"], tail))
    booking = service.get_booking(ents["booking_id"])
    if flow == "reschedule":
        new_date = ents.get("date") or booking["date"]
        new_time = ents.get("time") or booking["time"]
        return ("Please review the change:\n\n- Booking ID: %s\n- Test: %s\n- Patient: %s\n- Location: %s\n"
                "- From: %s %s\n- To: %s %s%s"
                % (booking["booking_id"], booking["test_name"], booking["patient_name"], booking["location"],
                   booking["date"], booking["time"], new_date, new_time, tail))
    return "You are about to cancel this booking:\n\n%s%s" % (_describe(booking), tail)


def _execute(state, service):
    ents, flow = state["entities"], state["flow"]
    try:
        if flow == "book":
            booking = {"booking_id": service.generate_booking_id(), "test_name": ents["test_name"],
                       "date": ents["date"], "time": ents["time"], "location": ents["location"],
                       "patient_name": ents["patient_name"], "status": "confirmed"}
            service.save_booking(booking)
            prep = service.get_preparation(booking["test_name"])
            _reset(state)
            return ("Booked! Your booking ID is %s.\n\n%s\n\nPreparation: %s"
                    % (booking["booking_id"], _describe(booking), prep["preparations"] if prep else "-"))
        if flow == "reschedule":
            current = service.get_booking(ents["booking_id"])
            updated = service.update_booking(ents["booking_id"],
                                             date=ents.get("date") or current["date"],
                                             time=ents.get("time") or current["time"])
            _reset(state)
            return "Done - your booking has been rescheduled.\n\n%s" % _describe(updated)
        if flow == "cancel":
            cancelled = service.cancel_booking(ents["booking_id"])
            _reset(state)
            return "Your booking has been cancelled.\n\n%s" % _describe(cancelled)
    except SlotUnavailableError:
        # Someone else took the slot between our check and the write: report honestly and re-ask.
        ents["time"] = None
        state["stage"] = "collect"
        return "Sorry, that slot was just taken, so nothing was saved.\n\n" + _advance(state, service)
    _reset(state)
    return OUT_OF_SCOPE
