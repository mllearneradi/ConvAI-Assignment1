from manager import process_message
def main():
    state={}
    print('Group 144 | Lab Test Booking Assistant')
    print('Type exit to stop. Try: I want to book a Lipid Profile')
    while True:
        try: message=input('\nYou: ').strip()
        except (EOFError,KeyboardInterrupt): break
        if message.lower() in {'exit','quit'}: break
        result=process_message(message,state); state=result;
        resp = state['response']
        print('\nAssistant:', resp)
        if result.get('booking'): print('Booking record:',json.dumps(result['booking'],indent=2))
if __name__=='__main__': main()