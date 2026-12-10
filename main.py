import logging

from manager import process_message, new_state


def main():
    logging.basicConfig(level=logging.WARNING)
    state = new_state()
    print("Group 144 | Lab Test Booking Assistant")
    print("Type 'exit' to stop. Try: How do I prepare for a Lipid Profile?  /  I want to book a Lipid Profile")
    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower() in {"exit", "quit"}:
            break
        state = process_message(message, state)
        print("\nAssistant:", state["response"])


if __name__ == "__main__":
    main()
