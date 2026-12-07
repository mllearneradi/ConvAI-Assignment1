import json
import uuid
import os

class BookingService:
    def __init__(self, bookings_file: str = "bookings.json", tests_file: str = "tests.json"):
        self.bookings_file = bookings_file
        self.tests_file = tests_file

    def checkIfTestExists(self, test_name):    
            with open(self.tests_file, "r") as f:
                tests = json.load(f)
    
            for test in tests:
                if test["test_name"].upper() == test_name.upper():
                    return True
            return False
    
    def get_booking(self, bid):

        with open(self.bookings_file, "r") as f:
            bookings = json.load(f)

        for booking in bookings:
            if booking["booking_id"].upper() == bid.upper():
                return booking

        return None

    def get_preparation(self, test_name):

        with open("tests.json", "r") as f:
            tests = json.load(f)

        for test in tests:
            if test["test_name"].upper() == test_name.upper():
                return test

        return None

    def save_booking(self, booking):

        

        # Read existing bookings
        if os.path.exists(self.bookings_file):
            with open(self.bookings_file, "r") as f:
                bookings = json.load(f)
        else:
            bookings = []

        # Check duplicate booking ID
        for b in bookings:
            if b["booking_id"].upper() == booking["booking_id"].upper():
                print("Booking ID already exists")
                return False

        # Append new booking
        bookings.append(booking)

        # Save updated JSON array
        with open(self.bookings_file, "w") as f:
            json.dump(bookings, f, indent=4)

        return True

    def generate_booking_id(self):
        return "LAB" + uuid.uuid4().hex[:8].upper()