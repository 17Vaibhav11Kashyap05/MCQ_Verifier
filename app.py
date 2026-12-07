from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import altair as alt
import pandas as pd
import streamlit as st
from verifier import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_HYBRID_WEIGHT,
    DEFAULT_TOP_K,
    embed_texts,
    extract_pdf_chunks,
    generate_mcqs_from_chunks,
    prescreen_batch_mcqs,
    verify_batch_group,
    verify_mcq,
)

SAMPLE_PDF_PATH = os.path.join("samples", "DSA_90_MCQs_Cpp_Logical.pdf")
SAMPLE_JSON_PATH = os.path.join("samples", "sample_mcqs.json")

st.set_page_config(page_title="Source-Grounded MCQ Verifier", page_icon="✅", layout="wide")

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.16), rgba(16, 185, 129, 0.12));
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 14px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .hero-sub {
        opacity: 0.85;
        margin: 0;
        font-size: 0.96rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 0.75rem 1rem;
    }
    </style>
    <div class="hero-box">
        <div class="hero-title">Source-Grounded MCQ &amp; Distractor Verifier</div>
        <p class="hero-sub">Multi-Agent Quiz Auditor: Hybrid Semantic + TF-IDF Retrieval · Gemini Grounding Agent · Distractor Critic · Self-Verifying Generator</p>
    </div>
    """,
    unsafe_allow_html=True,
)

for key in ["q", "ans", "d1", "d2", "d3"]:
    st.session_state.setdefault(key, "")


def apply_rewrite(field_key: str, new_value: str):
    """Callback to safely update a distractor field before widgets re-render."""
    st.session_state[field_key] = new_value


@st.cache_data(show_spinner=False)
def get_cached_chunks(pdf_bytes: bytes, chunk_size: int, overlap: int) -> list[dict]:
    """Cache PDF parsing across runs so repeated verifications are instant."""
    return extract_pdf_chunks(pdf_bytes, chunk_size=chunk_size, overlap=overlap)


@st.cache_data(show_spinner=False)
def get_cached_embeddings(chunk_texts: tuple[str, ...]):
    """Cache dense Gemini embeddings for the active PDF chunks."""
    return embed_texts(list(chunk_texts), task_type="RETRIEVAL_DOCUMENT")


@st.cache_data(show_spinner=False)
def load_sample_mcqs(path: str) -> list[dict]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def parse_uploaded_quiz(uploaded_file) -> list[dict]:
    """Parse an uploaded .json or .csv quiz file into a standard MCQ list."""
    if uploaded_file.name.lower().endswith(".json"):
        return json.loads(uploaded_file.getvalue().decode("utf-8"))

    df = pd.read_csv(uploaded_file)
    items = []
    for _, row in df.iterrows():
        if "distractors" in df.columns and pd.notna(row.get("distractors")):
            raw_d = str(row["distractors"])
            distractors = (
                json.loads(raw_d) if raw_d.strip().startswith("[") else [x.strip() for x in raw_d.split("|") if x.strip()]
            )
        else:
            distractors = [
                str(row[col]).strip()
                for col in ["distractor_1", "distractor_2", "distractor_3"]
                if col in df.columns and pd.notna(row.get(col)) and str(row[col]).strip()
            ]
        items.append(
            {
                "question": str(row["question"]),
                "correct_answer": str(row["correct_answer"]),
                "distractors": distractors,
            }
        )
    return items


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
        use_hybrid = st.checkbox("Enable Hybrid Semantic Search (Gemini Embeddings)", value=True)
        semantic_weight = st.slider("Semantic vs. TF-IDF Weight", 0.0, 1.0, DEFAULT_HYBRID_WEIGHT, 0.1)

    st.divider()
    st.subheader("Quick Demo Presets")
    sample_list = load_sample_mcqs(SAMPLE_JSON_PATH)
    if sample_list:
        if st.button("Load Grounded DSA MCQ"):
            st.session_state["q"] = sample_list[0]["question"]
            st.session_state["ans"] = sample_list[0]["correct_answer"]
            st.session_state["d1"], st.session_state["d2"], st.session_state["d3"] = sample_list[0]["distractors"]
            st.session_state.pop("last_single_result", None)
        if len(sample_list) >= 3 and st.button("Load Ungrounded DSA MCQ"):
            st.session_state["q"] = sample_list[-1]["question"]
            st.session_state["ans"] = sample_list[-1]["correct_answer"]
            st.session_state["d1"], st.session_state["d2"], st.session_state["d3"] = sample_list[-1]["distractors"]
            st.session_state.pop("last_single_result", None)


def render_verification_report(result: dict, allow_rewrite: bool = False):
    if result.get("is_grounded"):
        st.success(f"GROUNDED (Confidence: {result.get('grounding_confidence', 0)}%) — Page {result.get('supporting_page')}")
    else:
        st.error(f"UNGROUNDED / HALLUCINATED (Confidence: {result.get('grounding_confidence', 0)}%)")

    st.write(result.get("grounding_verdict", ""))
    if result.get("supporting_quote"):
        st.info(f"**Supporting Quote (Page {result.get('supporting_page')}):** \"{result['supporting_quote']}\"")

    with st.expander("Retrieved Textbook Passages (Hybrid Match)", expanded=False):
        for chunk in result.get("retrieved_chunks", []):
            sem = chunk.get("semantic_score", 0.0)
            lex = chunk.get("tfidf_score", chunk["score"])
            st.markdown(
                f"**Page {chunk['page']}** — Hybrid: `{chunk['score']:.3f}` "
                f"(Semantic: `{sem:.3f}` | TF-IDF: `{lex:.3f}`)"
            )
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
            rewrite = (d.get("suggested_rewrite") or "").strip()
            if rewrite:
                st.caption(f"Suggested stronger distractor: **{rewrite}**")
                if allow_rewrite and idx <= 3:
                    st.button(
                        f"Apply Rewrite to Distractor {idx}",
                        key=f"rewrite_btn_{idx}",
                        on_click=apply_rewrite,
                        args=(f"d{idx}", rewrite),
                    )


def render_batch_dashboard(results: list[dict], export_filename: str):
    """Render KPI metrics, Altair quality chart, CSV download, and per-question reports."""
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

    chart_rows = []
    for i, r in enumerate(results, start=1):
        d_scores = [d.get("plausibility_score", 0) for d in r.get("distractors", [])]
        q_plaus = round(sum(d_scores) / max(len(d_scores), 1), 1)
        chart_rows.append({"Question": f"Q{i}", "Metric": "Grounding Confidence", "Score": r.get("grounding_confidence", 0)})
        chart_rows.append({"Question": f"Q{i}", "Metric": "Avg Distractor Plausibility", "Score": q_plaus})

    chart_df = pd.DataFrame(chart_rows)
    chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Question:N", sort=None),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Metric:N", scale=alt.Scale(range=["#10b981", "#3b82f6"])),
            xOffset="Metric:N",
            tooltip=["Question", "Metric", "Score"],
        )
        .properties(height=250, title="Quiz Quality Breakdown (Grounding vs. Distractor Plausibility)")
    )
    st.altair_chart(chart, use_container_width=True)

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
        file_name=export_filename,
        mime="text/csv",
    )

    for i, r in enumerate(results, start=1):
        status = "✅ Grounded" if r.get("is_grounded") else "❌ Ungrounded"
        with st.expander(f"Q{i} ({status}): {r['question'][:75]}..."):
            render_verification_report(r)


tab1, tab2, tab3 = st.tabs([
    "Single MCQ Verifier",
    "Batch Quiz Scorecard",
    "Auto-Generate & Verify (Multi-Agent)",
])

with tab1:
    col1, col2 = st.columns([1, 1])
    with col1:
        st.header("2. Enter MCQ")
        question = st.text_area("Question", key="q", height=100)
        correct_answer = st.text_input("Correct Answer", key="ans")
        d1 = st.text_input("Distractor 1", key="d1")
        d2 = st.text_input("Distractor 2", key="d2")
        d3 = st.text_input("Distractor 3", key="d3")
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
                with st.spinner("Extracting PDF, indexing embeddings & running verification agents..."):
                    chunks = get_cached_chunks(pdf_bytes, chunk_size, chunk_overlap)
                    chunk_embs = (
                        get_cached_embeddings(tuple(c["text"] for c in chunks))
                        if use_hybrid
                        else None
                    )
                    st.session_state["last_single_result"] = verify_mcq(
                        question,
                        correct_answer,
                        distractors,
                        chunks,
                        top_k=top_k,
                        chunk_embeddings=chunk_embs,
                        semantic_weight=semantic_weight,
                    )

        if "last_single_result" in st.session_state:
            render_verification_report(st.session_state["last_single_result"], allow_rewrite=True)

with tab2:
    st.header("Batch Quiz Verification")
    st.caption("Upload a `.json` or `.csv` quiz file (200, 400, or 800+ MCQs supported), or edit the JSON below.")

    uploaded_quiz = st.file_uploader("Upload Quiz File (.json or .csv)", type=["json", "csv"])
    default_batch = json.dumps(sample_list, indent=2) if sample_list else "[]"

    if uploaded_quiz is not None:
        try:
            parsed_upload = parse_uploaded_quiz(uploaded_quiz)
            default_batch = json.dumps(parsed_upload, indent=2)
            st.success(f"Loaded {len(parsed_upload)} MCQs from `{uploaded_quiz.name}`.")
        except Exception as e:
            st.error(f"Could not parse `{uploaded_quiz.name}`: {e}")

    batch_text = st.text_area("MCQs JSON", value=default_batch, height=220)
    audit_col1, audit_col2 = st.columns([2, 1])
    with audit_col1:
        audit_limit = st.number_input(
            "Gemini Deep Audit Limit (all MCQs still get instant TF-IDF pre-screening)",
            min_value=1,
            max_value=5000,
            value=10,
            step=10,
        )
    with audit_col2:
        audit_all = st.checkbox("Audit All Loaded MCQs", value=False)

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
                chunks = get_cached_chunks(pdf_bytes, chunk_size, chunk_overlap)
                with st.spinner(f"Pre-screening all {len(items)} MCQs locally..."):
                    prescreen = prescreen_batch_mcqs(items, chunks, top_k=top_k)

                strong_matches = sum(1 for p in prescreen if p["tfidf_score"] >= 0.15)
                p1, p2, p3 = st.columns(3)
                p1.metric("Total MCQs Loaded", len(items))
                p2.metric("TF-IDF Source Matches", f"{strong_matches}/{len(items)}")
                p3.metric("Length-Mismatch Flags", sum(p["length_flag_count"] for p in prescreen))

                audit_subset = items if audit_all else items[: int(audit_limit)]
                GROUP_SIZE = 20
                groups = [audit_subset[i : i + GROUP_SIZE] for i in range(0, len(audit_subset), GROUP_SIZE)]
                progress = st.progress(0, text=f"Auditing {len(audit_subset)} MCQs in {len(groups)} fast batches...")
                grouped_results = [None] * len(groups)

                def _run_group(g_idx, group_items):
                    try:
                        return g_idx, verify_batch_group(group_items, chunks, top_k=top_k)
                    except Exception:
                        fallback = []
                        for offset, item in enumerate(group_items):
                            local = prescreen[g_idx * GROUP_SIZE + offset]
                            fallback.append({
                                "question": item["question"],
                                "is_grounded": local["tfidf_score"] >= 0.15,
                                "grounding_confidence": min(int(local["tfidf_score"] * 250), 95),
                                "supporting_page": local["best_page"],
                                "supporting_quote": "",
                                "grounding_verdict": "Local TF-IDF fallback used (API busy).",
                                "distractors": [],
                                "retrieved_chunks": [],
                            })
                        return g_idx, fallback

                done_q = 0
                with ThreadPoolExecutor(max_workers=3) as pool:
                    futures = [pool.submit(_run_group, g_i, g) for g_i, g in enumerate(groups)]
                    for fut in as_completed(futures):
                        g_i, g_res = fut.result()
                        grouped_results[g_i] = g_res
                        done_q += len(g_res)
                        progress.progress(min(done_q / len(audit_subset), 1.0), text=f"Verified {done_q}/{len(audit_subset)} MCQs")

                results = [r for grp in grouped_results for r in grp]
                render_batch_dashboard(results, export_filename="mcq_audit_report.csv")

with tab3:
    st.header("Self-Verifying MCQ Studio")
    st.caption("Agent 1 drafts fresh MCQs from your textbook PDF; Agent 2 & Agent 3 immediately verify grounding and distractor quality.")

    gen_count = st.slider("Number of MCQs to generate & verify", 2, 5, 3)
    gen_btn = st.button("Generate & Audit MCQs from PDF", type="primary")

    if gen_btn:
        if pdf_bytes is None:
            st.error("Please upload a PDF or enable the sample PDF in the sidebar.")
        else:
            with st.spinner("Agent 1 drafting MCQs from PDF..."):
                chunks = get_cached_chunks(pdf_bytes, chunk_size, chunk_overlap)
                generated_items = generate_mcqs_from_chunks(chunks, count=gen_count)

            if not generated_items:
                st.error("No MCQs could be generated from this PDF.")
            else:
                with st.spinner(f"Agent 2 & 3 verifying {len(generated_items)} generated MCQs..."):
                    chunk_embs = (
                        get_cached_embeddings(tuple(c["text"] for c in chunks))
                        if use_hybrid
                        else None
                    )
                    gen_results = []
                    for item in generated_items:
                        res = verify_mcq(
                            item["question"],
                            item["correct_answer"],
                            item["distractors"],
                            chunks,
                            top_k=top_k,
                            chunk_embeddings=chunk_embs,
                            semantic_weight=semantic_weight,
                        )
                        res["question"] = item["question"]
                        gen_results.append(res)

                render_batch_dashboard(gen_results, export_filename="generated_verified_mcqs.csv")
