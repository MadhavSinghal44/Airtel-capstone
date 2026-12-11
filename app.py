import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import Store, answer

st.set_page_config(page_title="Airtel Care Desk", page_icon="📡", layout="centered")

st.markdown(
    """
<style>
  #MainMenu, footer, .stDeployButton {visibility: hidden;}
  .block-container {padding-top: 2rem; max-width: 760px;}
  h1 {color: #e40000; letter-spacing: 0.5px;}
  div[data-testid="stTextInput"] input {border-radius: 10px; border: 1px solid #e40000;}
  div.stButton > button {
      background-color: #e40000; color: white; border-radius: 10px;
      padding: 0.5rem 1.6rem; border: none; font-weight: 600;
  }
  div.stButton > button:hover {background-color: #b30000; color: white;}
  section[data-testid="stSidebar"] {border-right: 1px solid #e40000;}
</style>
""",
    unsafe_allow_html=True,
)

CHOICE = json.load(open("outputs/rag_choice.json"))


@st.cache_resource
def get_store():
    return Store(CHOICE["strategy"])


st.title("Airtel Care Desk Assistant")
st.caption("Answers come only from the help-centre articles. Offline demo, no key needed.")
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

st.sidebar.markdown("### Question history")
for item in st.session_state.history:
    st.sidebar.markdown("**Q:** %s  \n**A:** %s" % (item["question"], item["outcome"]))
    st.sidebar.divider()