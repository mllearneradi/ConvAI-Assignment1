"""Mock back-end: JSON-file lab guide (tests.json) and bookings (bookings.json)."""
import json
import os
import tempfile

import config


class BookingServiceError(Exception):
    """The mock service could not read/write its data."""


class SlotUnavailableError(BookingServiceError):
    """The requested date/time/location slot is already taken."""


class BookingService:
    def __init__(self, bookings_file=None, tests_file=None):
        self.bookings_file = bookings_file or config.BOOKINGS_FILE
        self.tests_file = tests_file or config.TESTS_FILE

    # ---------- file helpers ----------
    def _load(self, path, default=None):
        if not os.path.exists(path):
            if default is not None:
                return list(default)
            raise BookingServiceError("Data file not found: %s" % os.path.basename(path))
        try:
            with open(path, "r") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise BookingServiceError("Could not read %s: %s" % (os.path.basename(path), exc))
        if not isinstance(data, list):
            raise BookingServiceError("%s is not a JSON list" % os.path.basename(path))
        return data

    def _save_all(self, bookings):
        """Atomic write: temp file in the same folder, then rename over the original."""
        directory = os.path.dirname(os.path.abspath(self.bookings_file))
        try:
            fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump(bookings, f, indent=4)
            os.replace(tmp, self.bookings_file)
        except OSError as exc:
            raise BookingServiceError("Could not save bookings: %s" % exc)

    def _bookings(self):
        bookings = self._load(self.bookings_file, default=[])
        for b in bookings:
            b.setdefault("status", "confirmed")
        return bookings

    # ---------- lab guide (read) ----------
    def list_tests(self):
        return [t["test_name"] for t in self._load(self.tests_file)]

    def get_preparation(self, test_name):
        for test in self._load(self.tests_file):
            if test["test_name"].upper() == (test_name or "").upper():
                return test
        return None

    def checkIfTestExists(self, test_name):
        return self.get_preparation(test_name) is not None

    # ---------- bookings (read) ----------
    def get_booking(self, bid):
        for b in self._bookings():
            if b["booking_id"].upper() == (bid or "").upper():
                b.setdefault("status", "confirmed")
                return b
        return None

    def find_bookings_by_patient(self, name, active_only=True):
        name = (name or "").strip().lower()
        found = []
        for b in self._bookings():
            b.setdefault("status", "confirmed")
            if active_only and b["status"] == "cancelled":
                continue
            full = b["patient_name"].lower()
            if name and (name == full or name in full.split()):
                found.append(b)
        return found

    def _taken(self, bookings, date, location, time, exclude_id=None):
        count = 0
        for b in bookings:
            if b.get("status", "confirmed") == "cancelled":
                continue
            if exclude_id and b["booking_id"].upper() == exclude_id.upper():
                continue
            if (b.get("date") == date and b.get("time") == time
                    and b.get("location", "").lower() == location.lower()):
                count += 1
        return count

    def is_slot_available(self, date, location, time, exclude_id=None):
        return self._taken(self._bookings(), date, location, time, exclude_id) < config.SLOT_CAPACITY

    def available_slots(self, date, location, exclude_id=None):
        bookings = self._bookings()
        return [t for t in config.SLOT_TIMES
                if self._taken(bookings, date, location, t, exclude_id) < config.SLOT_CAPACITY]

    # ---------- bookings (write) ----------
    def generate_booking_id(self):
        numbers = [int(b["booking_id"][3:]) for b in self._bookings()
                   if b["booking_id"].upper().startswith("LAB") and b["booking_id"][3:].isdigit()]
        return "LAB%03d" % (max(numbers, default=0) + 1)

    def save_booking(self, booking):
        bookings = self._bookings()
        if any(b["booking_id"].upper() == booking["booking_id"].upper() for b in bookings):
            raise BookingServiceError("Booking ID already exists")
        if self._taken(bookings, booking["date"], booking["location"], booking["time"]) >= config.SLOT_CAPACITY:
            raise SlotUnavailableError("Slot already booked")
        booking.setdefault("status", "confirmed")
        bookings.append(booking)
        self._save_all(bookings)
        return booking

    def update_booking(self, bid, **fields):
        bookings = self._bookings()
        for b in bookings:
            if b["booking_id"].upper() == bid.upper():
                new = dict(b, **fields)
                if self._taken(bookings, new["date"], new["location"], new["time"], exclude_id=bid) >= config.SLOT_CAPACITY:
                    raise SlotUnavailableError("Slot already booked")
                b.update(fields)
                self._save_all(bookings)
                return b
        return None

    def cancel_booking(self, bid):
        return self.update_booking_status(bid, "cancelled")

    def update_booking_status(self, bid, status):
        bookings = self._bookings()
        for b in bookings:
            if b["booking_id"].upper() == bid.upper():
                b["status"] = status
                self._save_all(bookings)
                return b
        return None
