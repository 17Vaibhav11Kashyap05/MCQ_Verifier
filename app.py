import streamlit as st
from verifier import extract_pdf_chunks, verify_mcq

st.set_page_config(page_title="Source-Grounded MCQ Verifier", page_icon="✅", layout="wide")
st.title("Source-Grounded MCQ & Distractor Verifier")
st.caption("Upload a textbook chapter PDF and verify whether an MCQ is factually grounded and has strong distractors.")

with st.sidebar:
    st.header("1. Upload Textbook PDF")
    pdf_file = st.file_uploader("Choose a PDF chapter", type=["pdf"])
    if st.button("Load Sample Physics MCQ"):
        st.session_state["q"] = "Which law states that an object remains at rest or in uniform motion unless acted upon by a net external force?"
        st.session_state["ans"] = "Newton's First Law of Motion"
        st.session_state["d1"] = "Newton's Second Law of Motion"
        st.session_state["d2"] = "Law of Conservation of Energy"
        st.session_state["d3"] = "Banana"

col1, col2 = st.columns([1, 1])

with col1:
    st.header("2. Enter MCQ")
    question = st.text_area("Question", value=st.session_state.get("q", ""), height=90)
    correct_answer = st.text_input("Correct Answer", value=st.session_state.get("ans", ""))
    d1 = st.text_input("Distractor 1", value=st.session_state.get("d1", ""))
    d2 = st.text_input("Distractor 2", value=st.session_state.get("d2", ""))
    d3 = st.text_input("Distractor 3", value=st.session_state.get("d3", ""))
    verify_btn = st.button("Verify MCQ", type="primary", use_container_width=True)

with col2:
    st.header("3. Verification Report")
    if verify_btn:
        distractors = [d.strip() for d in [d1, d2, d3] if d.strip()]
        if not pdf_file:
            st.error("Please upload a PDF file in the sidebar first.")
        elif not question.strip() or not correct_answer.strip() or not distractors:
            st.warning("Please fill in the question, correct answer, and at least one distractor.")
        else:
            with st.spinner("Extracting PDF & running verification agents..."):
                chunks = extract_pdf_chunks(pdf_file)
                result = verify_mcq(question, correct_answer, distractors, chunks)

            if result.get("is_grounded"):
                st.success(f"GROUNDED (Confidence: {result.get('grounding_confidence', 0)}%) — Page {result.get('supporting_page')}")
            else:
                st.error(f"UNGROUNDED / HALLUCINATED (Confidence: {result.get('grounding_confidence', 0)}%)")

            st.write(result.get("grounding_verdict", ""))
            if result.get("supporting_quote"):
                st.info(f"**Supporting Quote (Page {result.get('supporting_page')}):** \"{result['supporting_quote']}\"")

            st.subheader("Distractor Quality")
            for idx, d in enumerate(result.get("distractors", []), start=1):
                score = d.get("plausibility_score", 0)
                badge = "🟢" if score >= 70 else ("🟡" if score >= 40 else "🔴")
                with st.expander(f"{badge} Distractor {idx}: {d.get('text')} — Plausibility {score}/100", expanded=True):
                    st.write(f"**Issue:** `{d.get('issue')}` | **Length Mismatch:** `{d.get('length_mismatch', False)}`")
                    st.write(d.get("feedback", ""))
                    if d.get("suggested_rewrite"):
                        st.caption(f"Suggested stronger distractor: **{d['suggested_rewrite']}**")
