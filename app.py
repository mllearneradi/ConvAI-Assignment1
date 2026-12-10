import streamlit as st

import config
from manager import process_message, new_state

st.set_page_config(page_title="Group 144 Lab Booking Assistant", page_icon="🧪")
st.title("🧪 Lab Test Booking Assistant")
st.caption("Group 144 · Conversational AI Assignment 1 · Synthetic data and mock booking service")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "dialogue_state" not in st.session_state:
    st.session_state.dialogue_state = new_state()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("Ask about test preparation, book, reschedule or look up a booking..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    result = process_message(prompt, st.session_state.dialogue_state)
    st.session_state.dialogue_state = result
    with st.chat_message("assistant"):
        st.markdown(result["response"])
    st.session_state.messages.append({"role": "assistant", "content": result["response"]})

with st.sidebar:
    if st.button("Reset conversation"):
        st.session_state.messages = []
        st.session_state.dialogue_state = new_state()
        st.rerun()
    st.subheader("Supported tests")
    st.write(" · ".join(config.TEST_ALIASES))
    st.subheader("Supported areas")
    st.write(" · ".join(config.SUPPORTED_LOCATIONS))
    st.subheader("Collection slots")
    st.write("Hourly, %s to %s" % (config.SLOT_TIMES[0], config.SLOT_TIMES[-1]))
