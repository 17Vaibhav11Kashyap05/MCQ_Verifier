import json
import os
import pandas as pd
import streamlit as st
from verifier import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    extract_pdf_chunks,
    verify_mcq,
)

SAMPLE_PDF_PATH = os.path.join("samples", "DSA_90_MCQs_Cpp_Logical.pdf")
SAMPLE_JSON_PATH = os.path.join("samples", "sample_mcqs.json")

st.set_page_config(page_title="Source-Grounded MCQ Verifier", page_icon="✅", layout="wide")
st.title("Source-Grounded MCQ & Distractor Verifier")
st.caption("Verify factual grounding against textbook PDFs and audit distractor plausibility.")


@st.cache_data(show_spinner=False)
def get_cached_chunks(pdf_bytes: bytes, chunk_size: int, overlap: int) -> list[dict]:
    """Cache PDF parsing across runs so repeated verifications are instant."""
    return extract_pdf_chunks(pdf_bytes, chunk_size=chunk_size, overlap=overlap)


@st.cache_data(show_spinner=False)
def load_sample_mcqs(path: str) -> list[dict]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


with st.sidebar:
    st.header("1. Source Textbook PDF")
    uploaded_pdf = st.file_uploader("Upload a PDF chapter", type=["pdf"])
    use_sample_pdf = st.checkbox(
        "Use bundled sample DSA PDF",
        value=uploaded_pdf is None and os.path.exists(SAMPLE_PDF_PATH),
    )

    pdf_bytes = None
    if uploaded_pdf is not None:
        pdf_bytes = uploaded_pdf.getvalue()
        st.success(f"Loaded: `{uploaded_pdf.name}`")
    elif use_sample_pdf and os.path.exists(SAMPLE_PDF_PATH):
        with open(SAMPLE_PDF_PATH, "rb") as f:
            pdf_bytes = f.read()
        st.success(f"Loaded: `{os.path.basename(SAMPLE_PDF_PATH)}`")
    else:
        st.warning("Upload a PDF or enable the sample DSA PDF.")

    with st.expander("Pipeline Settings", expanded=False):
        chunk_size = st.slider("Chunk Size (chars)", 400, 1500, DEFAULT_CHUNK_SIZE, 100)
        chunk_overlap = st.slider("Chunk Overlap (chars)", 50, 300, DEFAULT_CHUNK_OVERLAP, 50)
        top_k = st.slider("Top-K Retrieved Passages", 1, 5, DEFAULT_TOP_K, 1)

    st.divider()
    st.subheader("Quick Demo Presets")
    sample_list = load_sample_mcqs(SAMPLE_JSON_PATH)
    if sample_list:
        if st.button("Load Grounded DSA MCQ"):
            st.session_state["q"] = sample_list[0]["question"]
            st.session_state["ans"] = sample_list[0]["correct_answer"]
            st.session_state["d1"], st.session_state["d2"], st.session_state["d3"] = sample_list[0]["distractors"]
        if len(sample_list) >= 3 and st.button("Load Ungrounded DSA MCQ"):
            st.session_state["q"] = sample_list[-1]["question"]
            st.session_state["ans"] = sample_list[-1]["correct_answer"]
            st.session_state["d1"], st.session_state["d2"], st.session_state["d3"] = sample_list[-1]["distractors"]


def render_verification_report(result: dict):
    if result.get("is_grounded"):
        st.success(f"GROUNDED (Confidence: {result.get('grounding_confidence', 0)}%) — Page {result.get('supporting_page')}")
    else:
        st.error(f"UNGROUNDED / HALLUCINATED (Confidence: {result.get('grounding_confidence', 0)}%)")

    st.write(result.get("grounding_verdict", ""))
    if result.get("supporting_quote"):
        st.info(f"**Supporting Quote (Page {result.get('supporting_page')}):** \"{result['supporting_quote']}\"")

    with st.expander("Retrieved Textbook Passages (TF-IDF Match)", expanded=False):
        for chunk in result.get("retrieved_chunks", []):
            st.markdown(f"**Page {chunk['page']}** — Similarity Score: `{chunk['score']:.3f}`")
            st.caption(chunk["text"])

    st.subheader("Distractor Quality")
    for idx, d in enumerate(result.get("distractors", []), start=1):
        score = d.get("plausibility_score", 0)
        badge = "🟢" if score >= 70 else ("🟡" if score >= 40 else "🔴")
        with st.expander(f"{badge} Distractor {idx}: {d.get('text')} — Plausibility {score}/100", expanded=True):
            st.write(
                f"**Issue:** `{d.get('issue')}` | "
                f"**Length Mismatch:** `{d.get('length_mismatch', False)}` | "
                f"**Char Similarity:** `{d.get('lexical_similarity', 0)}%`"
            )
            st.write(d.get("feedback", ""))
            if d.get("suggested_rewrite"):
                st.caption(f"Suggested stronger distractor: **{d['suggested_rewrite']}**")


tab1, tab2 = st.tabs(["Single MCQ Verifier", "Batch Quiz Scorecard"])

with tab1:
    col1, col2 = st.columns([1, 1])
    with col1:
        st.header("2. Enter MCQ")
        question = st.text_area("Question", value=st.session_state.get("q", ""), height=100)
        correct_answer = st.text_input("Correct Answer", value=st.session_state.get("ans", ""))
        d1 = st.text_input("Distractor 1", value=st.session_state.get("d1", ""))
        d2 = st.text_input("Distractor 2", value=st.session_state.get("d2", ""))
        d3 = st.text_input("Distractor 3", value=st.session_state.get("d3", ""))
        verify_btn = st.button("Verify MCQ", type="primary", use_container_width=True)

    with col2:
        st.header("3. Verification Report")
        if verify_btn:
            distractors = [d.strip() for d in [d1, d2, d3] if d.strip()]
            if pdf_bytes is None:
                st.error("Please upload a PDF or enable the sample PDF in the sidebar.")
            elif not question.strip() or not correct_answer.strip() or not distractors:
                st.warning("Please fill in the question, correct answer, and at least one distractor.")
            else:
                with st.spinner("Extracting PDF (cached) & running verification agents..."):
                    chunks = get_cached_chunks(pdf_bytes, chunk_size, chunk_overlap)
                    result = verify_mcq(question, correct_answer, distractors, chunks, top_k=top_k)
                render_verification_report(result)

with tab2:
    st.header("Batch Quiz Verification")
    st.caption("Paste a JSON array of MCQs or run the bundled DSA sample quiz.")

    default_batch = json.dumps(sample_list, indent=2) if sample_list else "[]"
    batch_text = st.text_area("MCQs JSON", value=default_batch, height=220)
    run_batch_btn = st.button("Run Batch Audit", type="primary")

    if run_batch_btn:
        if pdf_bytes is None:
            st.error("Please upload a PDF or enable the sample PDF in the sidebar.")
        else:
            try:
                items = json.loads(batch_text)
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")
                items = []

            if items:
                with st.spinner(f"Auditing {len(items)} MCQs against cached PDF..."):
                    chunks = get_cached_chunks(pdf_bytes, chunk_size, chunk_overlap)
                    results = []
                    for item in items:
                        res = verify_mcq(
                            item["question"],
                            item["correct_answer"],
                            item["distractors"],
                            chunks,
                            top_k=top_k,
                        )
                        res["question"] = item["question"]
                        results.append(res)

                grounded_count = sum(1 for r in results if r.get("is_grounded"))
                all_scores = [
                    d.get("plausibility_score", 0)
                    for r in results
                    for d in r.get("distractors", [])
                ]
                avg_plaus = round(sum(all_scores) / max(len(all_scores), 1), 1)

                m1, m2, m3 = st.columns(3)
                m1.metric("Grounded Questions", f"{grounded_count}/{len(results)}")
                m2.metric("Flagged / Ungrounded", len(results) - grounded_count)
                m3.metric("Avg Distractor Plausibility", f"{avg_plaus}/100")

                export_rows = [
                    {
                        "question": r["question"],
                        "is_grounded": r.get("is_grounded"),
                        "confidence": r.get("grounding_confidence"),
                        "supporting_page": r.get("supporting_page"),
                        "verdict": r.get("grounding_verdict"),
                    }
                    for r in results
                ]
                st.download_button(
                    "Download Audit Report (CSV)",
                    data=pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8"),
                    file_name="mcq_audit_report.csv",
                    mime="text/csv",
                )

                for i, r in enumerate(results, start=1):
                    status = "✅ Grounded" if r.get("is_grounded") else "❌ Ungrounded"
                    with st.expander(f"Q{i} ({status}): {r['question'][:75]}..."):
                        render_verification_report(r)
