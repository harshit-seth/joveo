import json
import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

from agent.graph import build_graph
from agent.tools import require_jsearch_api_key
from main import to_markdown


@st.cache_resource
def get_graph():
    return build_graph()


def run(payload, config):
    try:
        st.session_state.result = get_graph().invoke(payload, config)
    except Exception as exc:
        st.error(f"Run failed ({type(exc).__name__}). Check your API keys and MODEL, then try again.")
        st.stop()
    st.rerun()


def main():
    load_dotenv()
    st.set_page_config(page_title="Talent Market Scout")
    st.title("Talent Market Scout")
    try:
        require_jsearch_api_key()
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "result" not in st.session_state:
        st.session_state.result = None

    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    result = st.session_state.result
    if result is None:
        with st.form("request_form"):
            request = st.text_input("Role and location", placeholder="Data Analyst, Bangalore")
            submitted = st.form_submit_button("Create market brief")
        if submitted:
            if not request.strip():
                st.error("Enter a role and location.")
            else:
                run({"request": request.strip()}, config)
        return

    if "__interrupt__" in result:
        questions = result["__interrupt__"][0].value["questions"]
        st.subheader("A few details needed")
        for question in questions:
            st.write(f"- {question}")
        with st.form("clarification_form"):
            answers = st.text_area("Your answers")
            submitted = st.form_submit_button("Continue")
        if submitted:
            run(Command(resume=answers), config)
        return

    brief = result["brief"]
    markdown = to_markdown(brief)
    st.markdown(markdown)
    st.download_button("Download JSON", json.dumps(brief, indent=2), "market-brief.json")
    st.download_button("Download Markdown", markdown, "market-brief.md")
    if st.button("Start another brief"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.result = None
        st.rerun()


if __name__ == "__main__":
    main()
