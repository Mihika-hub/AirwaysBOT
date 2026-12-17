"""Web page for asking the airline dataset questions.   Run: python -m streamlit run app.py"""

import streamlit as st

from rag import build_index, data_version, get_model, index_is_current, search

# Matches scoring below this are treated as "not in the dataset".
MIN_SCORE = 0.45

st.set_page_config(page_title="SkyNova Airways Support", page_icon="✈️")


@st.cache_resource(show_spinner="Loading the model and database...")
def prepare(version):
    """Runs once per data version, so changed data files are re-indexed automatically."""
    get_model()
    if not index_is_current():
        build_index()


prepare(data_version())

st.title("✈️ SkyNova Airways Support")
st.caption("Answers come from the airline Q&A dataset. SkyNova is a fictional airline.")

with st.form("ask"):
    question = st.text_input("Your question", placeholder="How much cabin baggage can I bring?")
    submitted = st.form_submit_button("Ask", type="primary")

if submitted and not question.strip():
    st.warning("Type a question first.")
elif submitted:
    matches = [m for m in search(question.strip()) if m["score"] >= MIN_SCORE]
    if not matches:
        st.info("Sorry, that information isn't available here. Try rewording your question.")
    else:
        best = matches[0]
        others = [m for m in matches[1:] if m["available"]]
        if best["available"]:
            st.subheader(best["question"])
            st.success(best["answer"])
            st.caption(f"{best['row_id']} · {best['category']} · similarity {best['score']:.2f}")
        else:
            st.info(best["answer"])
        if others:
            st.markdown("**Related questions I can answer:**")
            for match in others:
                with st.expander(match["question"]):
                    st.write(match["answer"])
