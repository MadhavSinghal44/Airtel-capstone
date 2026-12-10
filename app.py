import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import Store, answer

CHOICE = json.load(open("outputs/rag_choice.json"))


@st.cache_resource
def get_store():
    return Store(CHOICE["strategy"])


st.title("Airtel Care Desk Assistant")
store = get_store()

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: " + decision)
        outcome = "Blocked: " + decision
    else:
        reply = answer(store, question, CHOICE["k"], CHOICE["threshold"])
        if reply in (FALLBACK, REFUSAL):
            st.error(reply)
        else:
            st.success(reply)
        outcome = reply
    st.session_state.history.append({"question": question, "outcome": outcome})

for item in st.session_state.history:
    st.sidebar.markdown("**Q:** %s  \n**A:** %s" % (item["question"], item["outcome"]))
    st.sidebar.divider()