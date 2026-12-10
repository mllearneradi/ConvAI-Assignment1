"""Natural-language understanding: rule-based intent + entity extraction, with an optional LLM intent fallback.

Rules come first because they are fast, deterministic and testable; the local LLM is only asked when
no rule matches (see detect_intent_with_llm).
"""
import datetime
import re

import config
from model_loader import generate_response, extract_json

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = {"jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4,
          "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8,
          "sep": 9, "sept": 9, "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11,
          "dec": 12, "december": 12}
_MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))
NAME_STOPWORDS = {"on", "at", "in", "for", "and", "with", "to", "from", "the", "a", "an", "tomorrow", "today",
                  "tonight", "next", "this", "please", "test", "booking", "at", "by", "of", "my", "me", "is",
                  "yes", "no", "ok", "okay"} | set(WEEKDAYS) | set(MONTHS)


def today():
    """Single place to get 'now' so tests can fix the date."""
    return datetime.date.today()


# simple lookups
def _contains(text, phrase):
    return re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text, re.I) is not None


def _find_canonical(text, table):
    for canonical, aliases in table.items():
        for phrase in [canonical.lower()] + aliases:
            if _contains(text, phrase):
                return canonical
    return None


def find_test(text):
    return _find_canonical(text, config.TEST_ALIASES)


def find_location(text):
    return _find_canonical(text, config.SUPPORTED_LOCATIONS)


def find_booking_id(text):
    m = re.search(r"\bLAB(?=[0-9A-Z]*\d)[0-9A-Z]{3,}\b", text.upper())
    return m.group() if m else None


# date / time
def _make_date(y, m, d):
    try:
        return datetime.date(y, m, d), None
    except ValueError:
        return None, "That date doesn't exist (%04d-%02d-%02d). Please give a valid date." % (y, m, d)


def parse_date(text):
    """Return (date, error). (None, None) means no date mentioned."""
    t = text.lower()
    td = today()
    m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", t)
    if m:
        return _make_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", t)
    if m:
        return _make_date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    if re.search(r"\bday after tomorrow\b", t):
        return td + datetime.timedelta(days=2), None
    if re.search(r"\btomorrow\b", t):
        return td + datetime.timedelta(days=1), None
    if re.search(r"\btoday\b", t):
        return td, None
    m = re.search(r"\b(%s)\b" % "|".join(WEEKDAYS), t)
    if m:
        delta = (WEEKDAYS.index(m.group(1)) - td.weekday()) % 7 or 7
        return td + datetime.timedelta(days=delta), None
    m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(%s)\b(?:,?\s+(\d{4}))?" % _MONTH_RE, t)
    if m:
        day, month, year = int(m.group(1)), MONTHS[m.group(2)], m.group(3)
    else:
        m = re.search(r"\b(%s)\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+(\d{4}))?" % _MONTH_RE, t)
        if not m:
            return None, None
        month, day, year = MONTHS[m.group(1)], int(m.group(2)), m.group(3)
    if year:
        return _make_date(int(year), month, day)
    d, err = _make_date(td.year, month, day)
    if d and d < td:
        d, err = _make_date(td.year + 1, month, day)
    return d, err


def validate_date(d):
    """Business rules for a collection date. Returns an error string or None."""
    td = today()
    if d < td:
        return "%s is in the past. Please choose today or a later date." % d.isoformat()
    if (d - td).days > config.MAX_DAYS_AHEAD:
        return "We can only book up to %d days ahead. Please choose an earlier date." % config.MAX_DAYS_AHEAD
    return None


def parse_time(text):
    """Return ('HH:MM', error). (None, None) means no time mentioned."""
    t = text.lower()
    m = re.search(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?\b", t)
    if m:
        h, mi, ap = int(m.group(1)), int(m.group(2)), m.group(3)
    else:
        m = re.search(r"\b(\d{1,2})\s*(am|pm)\b", t)
        if m:
            h, mi, ap = int(m.group(1)), 0, m.group(2)
        elif re.search(r"\bnoon\b", t):
            return "12:00", None
        else:
            return None, None
    if ap:
        if not 1 <= h <= 12:
            return None, "That time isn't valid. Please give a time like 10:00 or 10am."
        h = h % 12 + (12 if ap == "pm" else 0)
    if h > 23 or mi > 59:
        return None, "That time isn't valid. Please give a time like 10:00 or 10am."
    return "%02d:%02d" % (h, mi), None


# names
_STRONG_NAME = re.compile(
    r"(?i:(?:patient(?:'s)? )?name (?:to|as)|patient(?:'s)? name(?: is)?|patient is|(?:my )?name is|for patient)\s+"
    r"([A-Za-z][A-Za-z.'-]*(?:\s+[A-Za-z][A-Za-z.'-]*){0,3})")
_WEAK_NAME = re.compile(
    r"(?i:\bfor|\bi am|\bi'm)\s+([A-Z][A-Za-z.'-]*(?:\s+[A-Z][A-Za-z.'-]*){0,2})")


NOT_NAMES = {"sister", "brother", "mother", "father", "mom", "dad", "wife", "husband", "son", "daughter",
             "friend", "myself", "someone", "somebody", "he", "she", "they", "them", "him", "her", "me", "patient",
             "person", "relative", "family", "child", "kid", "baby", "it", "one"}


def _clean_name(raw):
    words = []
    for w in raw.split():
        bare = w.strip(".,'-").lower()
        if bare in NOT_NAMES:
            return None  # relationship / pronoun words describe the patient; they are not a name
        if not bare.isalpha() or bare in NAME_STOPWORDS:
            break
        words.append(w.strip(".,"))
    name = " ".join(words)
    if not name or find_test(name) or find_location(name) or find_booking_id(name):
        return None
    return name.title() if name.islower() else name


def find_name(text):
    for pattern in (_STRONG_NAME, _WEAK_NAME):
        m = pattern.search(text)
        if m:
            name = _clean_name(m.group(1))
            if name:
                return name
    return None


_SURNAME = re.compile(r"(?i:last ?name|surname|family name)(?:\s+(?:is|to|as))?\s+([A-Za-z][A-Za-z.'-]*)")


def find_surname(text):
    """'also add last name Sharma' / 'surname is Sharma' -> 'Sharma'."""
    m = _SURNAME.search(text)
    return _clean_name(m.group(1)) if m else None


def looks_like_name(text):
    """Used only when we just asked 'what is the name?' and the user replies with a bare name."""
    text = text.strip()
    if not re.fullmatch(r"[A-Za-z][A-Za-z.'\- ]{1,40}", text) or len(text.split()) > 4:
        return None
    if yes_no(text) or detect_intent(text) or find_test(text) or find_location(text):
        return None
    name = _clean_name(text)
    return name if name and len(name.split()) == len(text.split()) else None  # whole text must be the name


# yes / no, intent
_YES = re.compile(r"^\s*(yes|y|yeah|yep|yup|sure|ok|okay|confirm|confirmed|correct|go ahead|proceed|please do)\b", re.I)
_NO = re.compile(r"^\s*(no|n|nope|nah|not now|don't|do not|wrong)\b", re.I)
_ABORT = re.compile(r"\b(stop|never ?mind|forget it|abort|start over|leave it)\b", re.I)
_GREETING = re.compile(r"^\s*(hi|hello|hey|good (morning|afternoon|evening)|help|what can you do)\b", re.I)

_INTENT_RULES = [
    ("cancel", r"\bcancel"),
    ("reschedule", r"re-?schedul|postpone|prepone|change (?:the |my |its )?(?:date|time|slot|booking|appointment)"
                   r"|move (?:it|my|the)\b|shift (?:it|my|the)\b"),
    ("preparation", r"prepar|\bfasting\b|\bfast\b|empty stomach|before (?:the |my |a |an )?(?:\w+ ){0,2}(?:test|sample|x-?ray|scan|blood)"
                    r"|what (?:do|should) i (?:need|do|bring|wear)|instructions|guidelines|precaution|\brules\b"),
    ("lookup", r"status|look ?up|(?:check|view|show|find|get|see)\b.{0,20}\bbooking|\bmy bookings?\b"
               r"|booking (?:details|info)"),
    ("book", r"\bbook|\bschedule\b|appointment|home (?:collection|visit)|sample collection|\barrange\b"
             r"|\bneed a\b|i want .*test|get .* test done"),
]


def yes_no(text):
    if _YES.search(text):
        return "yes"
    if _NO.search(text):
        return "no"
    return None


def is_abort(text):
    return _ABORT.search(text) is not None


def is_greeting(text):
    return _GREETING.search(text) is not None


def detect_intent(text):
    t = text.lower()
    for intent, pattern in _INTENT_RULES:
        if re.search(pattern, t):
            return intent
    return None


INTENT_PROMPT = """You classify messages for a Lab Test Booking Assistant.
Return ONLY a JSON object like {"intent": "book_test", "confidence": 0.9}.
Allowed intents: preparation, book_test, reschedule, lookup, cancel, out_of_scope.
Use out_of_scope for anything unrelated to lab tests or lab test bookings."""

_LLM_LABELS = {"book_test": "book", "preparation": "preparation", "reschedule": "reschedule",
               "lookup": "lookup", "cancel": "cancel"}


def detect_intent_with_llm(text):
    """Fallback used only when no rule matched. Returns an intent or None (never raises)."""
    if not _DOMAIN.search(text):  # the small model mislabels unrelated text; require a lab-related word
        return None
    parsed = extract_json(generate_response(INTENT_PROMPT, text))
    if not parsed:
        return None
    try:
        confidence = float(parsed.get("confidence", 1.0))
    except (TypeError, ValueError):
        confidence = 0.0
    if confidence < config.LLM_CONFIDENCE_THRESHOLD:
        return None
    return _LLM_LABELS.get(str(parsed.get("intent", "")).strip().lower())


# entities
def extract_entities(text, pending=None):
    """Pull every detail we can from one message. Returns (values, errors); values are already validated."""
    values, errors = {}, []
    test = find_test(text)
    if test:
        values["test_name"] = test
    location = find_location(text)
    if location:
        values["location"] = location
    bid = find_booking_id(text)
    if bid:
        values["booking_id"] = bid

    d, err = parse_date(text)
    if err:
        errors.append(err)
    elif d:
        err = validate_date(d)
        if err:
            errors.append(err)
        else:
            values["date"] = d.isoformat()

    t, err = parse_time(text)
    if err:
        errors.append(err)
    elif t:
        if t in config.SLOT_TIMES:
            values["time"] = t
        else:
            errors.append("We collect samples hourly between %s and %s, so %s isn't available. "
                          "Please pick an hourly time such as 10:00." % (config.SLOT_TIMES[0], config.SLOT_TIMES[-1], t))

    name = find_name(text)
    if name:
        values["patient_name"] = name
    elif pending in ("patient_name", "booking_id") and not values and not errors:
        name = looks_like_name(text)
        if name:
            values["patient_name"] = name
    return values, errors


# ------------------------------------------------------------------ LLM entity extraction (second chance)
# A 0.5B model hallucinates freely (it invented tests/areas/years when tried), so the LLM may only supply
# fields whose values can be verified against the user's own words. Tests, areas and booking IDs stay rule-only.
LLM_FIELDS = ("date", "time", "patient_name")

ENTITY_PROMPT = """You extract details from a user's message for a lab test home-collection assistant.
Today's date is {today} ({weekday}).
Return ONLY a JSON object with exactly these keys: {keys}.
Use null for anything the user did not explicitly state. Never guess or invent values.
- date: YYYY-MM-DD
- time: HH:MM in 24-hour format
- patient_name: the patient's name exactly as the user wrote it"""

_NULLS = {"", "null", "none", "n/a", "na", "unknown", "not specified"}
_NUMWORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
             9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
_DOMAIN = re.compile(r"\b(test|tests|lab|blood|sample|samples|booking|bookings|book|appointment|reschedul\w*|"
                     r"cancel\w*|report|x-?ray|scan|prepar\w*|fasting|collection|collect|slot|thyroid|lipid|"
                     r"cbc|cholesterol|doctor|health|checkup|check-up|screening)\b", re.I)


def _clean_value(value):
    if value is None:
        return None
    value = str(value).strip()
    return None if value.lower() in _NULLS else value


def _grounded_name(text, value):
    """Accept an LLM-proposed name only if every word of it was literally typed by the user."""
    words = value.split()
    if not words or len(words) > 4 or not all(re.fullmatch(r"[A-Za-z.'-]+", w) for w in words):
        return None
    if not all(re.search(r"(?<![A-Za-z])%s(?![A-Za-z])" % re.escape(w), text, re.I) for w in words):
        return None
    return _clean_name(value)


def _grounded_date(text, proposed):
    """The user must have typed the month; the year is resolved by code (the LLM often gets it wrong)."""
    d, err = parse_date(proposed)
    if err or not d:
        return None, err
    months = {MONTHS[m.lower()] for m in re.findall(r"\b(%s)\b" % _MONTH_RE, text, re.I)}
    if d.month not in months:
        return None, None
    year = re.search(r"\b(20\d\d)\b", text)
    td = today()
    if year:
        d, err = _make_date(int(year.group(1)), d.month, d.day)
    else:
        d, err = _make_date(td.year, d.month, d.day)
        if d and d < td:
            d, err = _make_date(td.year + 1, d.month, d.day)
    return d, err


def _grounded_time(text, proposed):
    """The hour the LLM chose must literally appear in the message, as a digit or a word like 'nine'."""
    t, err = parse_time(proposed)
    if err or not t:
        return None, err
    hour = int(t[:2])
    forms = {str(hour), str(hour % 12 or 12), _NUMWORDS.get(hour % 12 or 12, "")}
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    return (t, None) if forms & tokens else (None, None)


def validate_llm_entities(text, proposed):
    """Run LLM output through the same rules as rule-based extraction plus grounding checks.
    Anything not grounded in the user's own words, or invalid, is dropped."""
    values, errors = {}, []
    raw = {k: _clean_value(proposed.get(k)) for k in LLM_FIELDS}
    if raw["patient_name"]:
        name = _grounded_name(text, raw["patient_name"])
        if name:
            values["patient_name"] = name
    if raw["date"]:
        d, err = _grounded_date(text, raw["date"])
        err = err or (validate_date(d) if d else None)
        if err:
            errors.append(err)
        elif d:
            values["date"] = d.isoformat()
    if raw["time"]:
        t, err = _grounded_time(text, raw["time"])
        if err:
            errors.append(err)
        elif t in config.SLOT_TIMES:
            values["time"] = t
        elif t:
            errors.append("We collect samples hourly between %s and %s, so %s isn't available."
                          % (config.SLOT_TIMES[0], config.SLOT_TIMES[-1], t))
    return values, errors


def llm_extract_entities(text, wanted):
    """Ask the local LLM for the wanted fields. Returns (values, errors); ({}, []) if LLM off/unavailable."""
    wanted = [w for w in wanted if w in LLM_FIELDS]
    if not wanted or not config.USE_LOCAL_LLM:
        return {}, []
    td = today()
    prompt = ENTITY_PROMPT.format(today=td.isoformat(), weekday=WEEKDAYS[td.weekday()].title(),
                                  keys=", ".join(wanted))
    parsed = extract_json(generate_response(prompt, text))
    if not parsed:
        return {}, []
    return validate_llm_entities(text, {k: parsed.get(k) for k in wanted})
