import streamlit as st
from manager import process_message
st.set_page_config(page_title='Team 144 Lab Booking Assistant',page_icon='🧪')
st.title('🧪 Lab Test Booking Assistant')
st.caption('Group 144 · Conversational AI Assignment 1 · Synthetic data and mock booking service')
if 'messages' not in st.session_state: st.session_state.messages=[]
if 'dialogue_state' not in st.session_state: st.session_state.dialogue_state={}
for m in st.session_state.messages:
    with st.chat_message(m['role']): st.markdown(m['content'])
if prompt:=st.chat_input('Ask about preparation or book a home collection...'):
    st.session_state.messages.append({'role':'user','content':prompt})
    with st.chat_message('user'): st.markdown(prompt)
    result=process_message(prompt,st.session_state.dialogue_state)
    st.session_state.dialogue_state=result
    with st.chat_message('assistant'): st.markdown(result['response'])
    st.session_state.messages.append({'role':'assistant','content':result['response']})
with st.sidebar:
    if st.button('Reset conversation'):
        st.session_state.messages=[]; st.session_state.dialogue_state={}; st.rerun()
    st.subheader('Supported tests')
    st.write('Lipid Profile · CBC · Thyroid Profile · Chest X-Ray · Knee X-Ray')
    st.subheader('Supported areas')
    st.write('Andheri West · Borivali West')
    