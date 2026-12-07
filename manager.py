

INTENT_PROMPT = """
You are an intent classification system for a Lab Test Booking Assistant.
If user message is not related to lab test booking mark it as out_of_scope.

Classify the user's latest message into EXACTLY ONE of these intents:

1. preparation
2. book_test
3. reschedule
4. lookup
5. cancel
6. confirm_yes
7. confirm_no
8. out_of_scope

STRICT RULES:

- Return only one of the exact intent labels listed above.
- Never create your own intent labels.
- "booking" is NOT a valid intent.
- Requests to book or schedule a new lab test -> book_test.
- Requests to reschedule an existing booking -> reschedule.
- Requests to check an existing booking -> lookup.
- Explicit requests to cancel an existing lab test booking. -> cancel.
- Questions about test preparation -> preparation.
- If user replies 'yes' to confirm booking -> confirm_yes
- If user replies 'no' to confirm booking -> confirm_no
- Any request unrelated to laboratory tests or lab test bookings. -> out_of_scope.

OUTPUT FORMAT:

Return exactly one valid JSON object:

{
    "intent": "book_test",
    "correction": false,
    "confidence": 0.95
}

The intent value must be EXACTLY one of the seven
allowed labels.

Do not include explanations, Markdown or additional text. Dont invent new labels
"""
ENTITY_PROMPT = '''Extract only values explicitly stated in the latest message. 
                    Return JSON only with keys test_name,date,time,location,patient_name,phone,
                    booking_id. Use null when absent. 
                    
                    Dates: YYYY-MM-DD, times HH:MM (24-hour) or tomorrow. If user message contains tomorrow then only return next day's date. 
                    
                    Available tests ( Validation only ): 
                    Lipid Profile, Complete Blood Count, Thyroid Profile, 
                    Chest X-Ray, Knee X-Ray. 
                    
                    Do not copy values from previous turns.
                    
                    Please check if any of the following entries are semantically present in current message:
                    {missing_fields}

                    Never invent details.
                    '''

REQUIRED_FIELDS = {
    "book_test": [
        "test_name",
        "date",
        "location",
        "patient_name"
    ],
    "reschedule": [
        "date"
    ],
    "lookup": [
        "booking_id"
    ],
    "prepare": [
        "test_name"
    ]

}

from model_loader import generate_response, extract_json
from BookingService import BookingService 

def process_message(message, state):
    service = BookingService()
    context = state.get("context", [])
    entities = state.setdefault("entities", {})
    intent = state.setdefault("intent", "")
    
    if state.get("question"):
        message = "Context: \n Lab-Assitant:" +state.get("question") +" \n" +" User: " +message
    resp = extract_intent(message, context)
    res_intent = resp.get("intent")
    if intent == 'book_test' and ( allEntitiesPresent(entities) or state.get('missing_fields') ):
        intent = state.get('intent')
    elif res_intent == 'lookup' and intent == 'book_test':
        intent = res_intent
    elif res_intent and intent == '':
        intent = res_intent
    elif res_intent == 'reschedule' and intent == 'book_test':
        intent = res_intent
    else:
        intent = res_intent
    print("Intent: ", intent)
    state['intent']=intent
    

    # Check required fields
    if intent in ['prepare']:
        missing_fields = checkRequiredFields(
                    intent,
                    entities
                    )
        if missing_fields:
            extracted_entities = extract_entities(
                        message,
                        context,
                        missing_fields
                        )
            for key, value in extracted_entities.items():
                if value and entities.get(key) != '':
                    entities[key] = value
            missing_fields = checkRequiredFields(
                                intent,
                            entities
                            )
            state["missing_fields"] = missing_fields
            state["entities"] = entities
            if missing_fields:
                if 'test_name' in missing_fields:
                    print("Test name is missing")
                    question = "Which test would you like to check preparations for ?"
                    state["question"] = question
                    state['response'] = state["question"]
                    return state
        test_name = entities['test_name']   
        test = service.get_preparation(test_name)     
        if test:
            preparations = test["preparations"]
            state["response"] = (f"Following are the preparations for the test named as {test_name} : "
             f"Preparations : {preparations}")
            return state
        else:
            state["response"] = "Test Not Found."
            return state 
        
    if intent in ['book_test']:
        missing_fields = checkRequiredFields(
            intent,
            entities
            )
        if missing_fields:
                extracted_entities = extract_entities(
                message,
                context,
                missing_fields
                )
                for key, value in extracted_entities.items():   
                    if value and entities.get(key) != '':
                        entities[key] = value
                missing_fields = checkRequiredFields(
                        intent,
                    entities
                    )
                state["missing_fields"] = missing_fields
                state["entities"] = entities
                if missing_fields:
                    if 'test_name' in missing_fields:
                        print("Test name is missing")
                        question = "Which test would you like to book ?"
                        state["question"] = question
                        state['response'] = state["question"]
                        return state
                    if 'date' in missing_fields:
                        question = "When would you like to book test ? Data format: YYYY-MM-DD or tomorrow"
                        state["question"] = question
                        state['response'] = state["question"]
                        return state
                    if 'location' in missing_fields:
                        question = "Which location would you like to pick ?"
                        state["question"] = question
                        state['response'] = state["question"]
                        return state
                    if 'patient_name' in missing_fields:
                        question = "What is patient name ?"
                        state["question"] = question
                        state['response'] = state["question"]
                        return state
                tname = entities.get('test_name')
                if tname:
                    if not service.checkIfTestExists(tname):
                        question = "Please enter correct test name. Which test would you like to book ?"
                        state["question"] = question
                        state['response'] = state["question"]
                        state['intent'] = 'book_test'
                        entities['test_name'] = None
                        return state
                confirm_booking = (f"Your Booking is as follows: \n"
                f"\n Test Name: {entities['test_name']}"
                f"\n Date:  {entities['date']}"
                f"\n Location:  {entities['location']}"     
                f"\n Can you confirm booking ? ( 'Yes' or 'No' )" )
                state['response'] = confirm_booking
                question = "Can you confirm above details ?"
                state["question"] = question
                state['intent'] = None
                return state
    if intent in ["reschedule"]:
        entities['date'] = None
        missing_fields = checkRequiredFields(
                    intent,
                    entities
                    )
        if missing_fields:
            extracted_entities = extract_entities(
            message,
            context,
            missing_fields
            )
            for key, value in extracted_entities.items():
                if value and entities.get(key) != '':
                    entities[key] = value
            missing_fields = checkRequiredFields(
                intent,
                entities
                )
            state["missing_fields"] = missing_fields
            state["entities"] = entities
            if missing_fields:
                if 'date' in missing_fields:
                    question = (
                    f"\n Current Booking Date : {entities['date']}" 
                    f"\n Please enter new date in form yyyy-mm-dd")
                    state["question"] = question
                    state['response'] = state["question"]
                    return state
            else:
                confirm_booking = (f"Your Booking is as follows: \n"
                        f"\n Test Name: {entities['test_name']}"
                        f"\n Date:  {entities['date']}"
                        f"\n Location:  {entities['location']}"     
                        f"\n Can you confirm booking ? ( 'Yes' or 'No' )" )
                state['response'] = confirm_booking
                state['intent'] = None
                return state

    if intent in ['confirm_no', 'cancel']:
        question = (
                    f"\n Current Booking Date : {entities['date']}" 
                    f"\n Please enter new date in form yyyy-mm-dd")
        state["question"] = question
        state["response"] = state["question"]
        state["intent"] = 'reschedule'
        return state

    if intent in ['lookup']:
        missing_fields = checkRequiredFields(
                    intent,
                    entities
                    )
        if missing_fields:
            extracted_entities = extract_entities(
                        message,
                        context,
                        missing_fields
                        )
            for key, value in extracted_entities.items():
                                #print("Key : ", key)
                                #print("Value : ", value)
                if value and entities.get(key) != '':
                    #print("Key : ", key)
                    #print("Value : ", value)
                    entities[key] = value
            missing_fields = checkRequiredFields(
                                    intent,
                                entities
                                )
            state["missing_fields"] = missing_fields
            state["entities"] = entities
            if missing_fields:
                if 'booking_id' in missing_fields:  
                    question = "Can you provide booking id ? "
                    state["question"] = question
                    state['response'] = state["question"]
                    return state
            else:
                bid = entities['booking_id']
                booking = service.get_booking(bid)
                resp = (f"Your Booking is as follows: \n\n"
                        f"Booking ID: {booking['booking_id']} \n\n"
                        f"Patient Name: {booking['patient_name']} \n\n"
                        f"Test Name: {booking['test_name']} \n\n"
                        f"Date:  {booking['date']} \n\n"
                        f"Location:  {booking['location']}")   
                entities["booking_id"] = None
                state["question"] = None
                state["response"] = resp
                state["intent"] = ""
                return state

    if intent in ['confirm_yes']:
        print("Confirmation Yes")
        ent = state.get('entities')
        booking = {}
        booking["patient_name"] = ent["patient_name"]
        booking['test_name'] = ent["test_name"]
        booking['date'] = ent['date']
        booking['location'] = ent['location']
        booking['booking_id'] = service.generate_booking_id()
        service.save_booking(booking)
        state["response"] = f"Your booking id is as follows : {booking['booking_id']}" 
        state["intent"] = ""
        state["question"] = ""
        return state

def generate_entity_prompt(missing_fields):
    prompt = ENTITY_PROMPT.format(
        missing_fields=", ".join(missing_fields)
    )
    return prompt

def checkRequiredFields(intent, entities):
    required_fields = REQUIRED_FIELDS.get(intent, [])
    missing_fields = []
    for field in required_fields:
        value = entities.get(field)
        if value is None or value == "":
            missing_fields.append(field)
    return missing_fields

def extract_intent(message, state):
    raw = generate_response(INTENT_PROMPT, message )
    parsed = extract_json(raw)
    if parsed and parsed.get('intent'):
        return parsed

def extract_entities(message, state, missing_fields):
    raw = generate_response(generate_entity_prompt(missing_fields), message )
    parsed = extract_json(raw)
    if parsed:
        return parsed

def allEntitiesPresent(entity):
    for k,v in entity.items():
        if not v:
            return False
    return True

