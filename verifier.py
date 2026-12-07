import io
import json
import os
import time
import numpy as np
import pdfplumber
import requests
import urllib3
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# --- Configuration Constants ---
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
]
EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 3
DEFAULT_HYBRID_WEIGHT = 0.5
LENGTH_MISMATCH_RATIO = 2.0
REQUEST_TIMEOUT_SEC = 60

SYSTEM_INSTRUCTION = (
    "You are an academic MCQ Grounding & Distractor Verification Agent. "
    "Evaluate every question and option strictly against the provided textbook passages. "
    "Never invent facts outside the source text, cite exact verbatim quotes when grounded, "
    "and return ONLY valid JSON matching the requested schema."
)

GENERATOR_SYSTEM_INSTRUCTION = (
    "You are an academic MCQ Authoring Agent. "
    "Create clear, conceptual multiple-choice questions strictly grounded in the provided passages, "
    "with 1 unambiguous correct answer and 3 plausible, same-domain distractors. "
    "Return ONLY valid JSON matching the requested schema."
)


def extract_pdf_chunks(
    pdf_bytes: bytes,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """Extract overlapping text chunks with exact page numbers from raw PDF bytes."""
    chunks = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            start = 0
            while start < len(text):
                end = start + chunk_size
                chunk_text = text[start:end].strip()
                if chunk_text:
                    chunks.append({"page": page_idx, "text": chunk_text})
                start += max(chunk_size - overlap, 1)
    return chunks


def retrieve_top_chunks(
    query: str, chunks: list[dict], top_k: int = DEFAULT_TOP_K
) -> list[dict]:
    """Rank textbook passages by TF-IDF cosine similarity and return the top-K matches."""
    if not chunks:
        return []
    corpus = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(corpus + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    top_indices = scores.argsort()[::-1][:top_k]
    return [
        {"page": chunks[i]["page"], "text": chunks[i]["text"], "score": float(scores[i])}
        for i in top_indices
    ]


def embed_texts(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    dimensionality: int = 768,
) -> np.ndarray | None:
    """Embed a list of texts via Gemini Embeddings with batching and SSL fallback."""
    if not texts:
        return None
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None

    all_vectors = []
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        batch = [t[:6000] for t in texts[i : i + batch_size]]
        try:
            client = genai.Client(api_key=api_key)
            resp = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=dimensionality,
                ),
            )
            all_vectors.extend([e.values for e in resp.embeddings])
        except Exception as sdk_err:
            err_text = str(sdk_err).lower()
            if "certificate" in err_text or "ssl" in err_text:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{EMBEDDING_MODEL}:batchEmbedContents?key={api_key}"
                requests_payload = [
                    {
                        "model": f"models/{EMBEDDING_MODEL}",
                        "content": {"parts": [{"text": t}]},
                        "taskType": task_type,
                        "outputDimensionality": dimensionality,
                    }
                    for t in batch
                ]
                r = requests.post(
                    url,
                    json={"requests": requests_payload},
                    verify=False,
                    timeout=REQUEST_TIMEOUT_SEC,
                )
                r.raise_for_status()
                all_vectors.extend([e["values"] for e in r.json()["embeddings"]])
            else:
                return None

    arr = np.array(all_vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-12, None)


def retrieve_hybrid_chunks(
    query: str,
    chunks: list[dict],
    top_k: int = DEFAULT_TOP_K,
    chunk_embeddings: np.ndarray | None = None,
    query_embedding: np.ndarray | None = None,
    semantic_weight: float = DEFAULT_HYBRID_WEIGHT,
) -> list[dict]:
    """Rank chunks using weighted TF-IDF + dense semantic cosine similarity."""
    if not chunks:
        return []

    corpus = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(corpus + [query])
    tfidf_scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()

    if (
        chunk_embeddings is not None
        and query_embedding is not None
        and len(chunk_embeddings) == len(chunks)
    ):
        sem_scores = cosine_similarity(query_embedding.reshape(1, -1), chunk_embeddings).flatten()
        combined = semantic_weight * sem_scores + (1.0 - semantic_weight) * tfidf_scores
    else:
        sem_scores = np.zeros_like(tfidf_scores)
        combined = tfidf_scores

    top_indices = combined.argsort()[::-1][:top_k]
    return [
        {
            "page": chunks[i]["page"],
            "text": chunks[i]["text"],
            "score": float(combined[i]),
            "tfidf_score": float(tfidf_scores[i]),
            "semantic_score": float(sem_scores[i]),
        }
        for i in top_indices
    ]


def analyze_length_parity(correct_answer: str, distractors: list[str]) -> list[bool]:
    """Flag distractors whose word count differs from the correct answer by >= threshold."""
    ans_len = max(len(correct_answer.split()), 1)
    flags = []
    for d in distractors:
        d_len = max(len(d.split()), 1)
        ratio = max(ans_len / d_len, d_len / ans_len)
        flags.append(ratio >= LENGTH_MISMATCH_RATIO)
    return flags


def compute_lexical_similarity(correct_answer: str, distractors: list[str]) -> list[float]:
    """Compute character n-gram TF-IDF similarity (%) between the answer and each distractor."""
    if not distractors:
        return []
    try:
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        matrix = vectorizer.fit_transform([correct_answer] + distractors)
        sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
        return [round(float(s) * 100, 1) for s in sims]
    except ValueError:
        return [0.0 for _ in distractors]


def build_user_prompt(
    question: str,
    correct_answer: str,
    distractors: list[str],
    top_chunks: list[dict],
) -> str:
    """Build the dynamic user-level prompt containing retrieved passages and MCQ inputs."""
    context_block = "\n\n".join(
        [f"[Page {c['page']}]\n{c['text']}" for c in top_chunks]
    )
    return f"""
TEXTBOOK PASSAGES:
{context_block}

MCQ TO VERIFY:
Question: {question}
Correct Answer: {correct_answer}
Distractors: {json.dumps(distractors)}

Return JSON with this exact schema:
{{
  "is_grounded": true or false,
  "grounding_confidence": integer 0-100,
  "supporting_page": integer or null,
  "supporting_quote": "exact short verbatim quote from the passages, or empty string if ungrounded",
  "grounding_verdict": "1-2 sentence explanation of whether the question and correct answer are supported",
  "distractors": [
    {{
      "text": "distractor text",
      "plausibility_score": integer 0-100,
      "issue": "none, too_obvious, identical_to_answer, or off_topic",
      "feedback": "short reason",
      "suggested_rewrite": "better distractor grounded in the topic, or empty string if already strong"
    }}
  ]
}}
"""


def _call_gemini_json(
    user_prompt: str, system_instruction: str = SYSTEM_INSTRUCTION
) -> dict:
    """Send system + user instructions to Gemini with SSL and transient-error fallbacks."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to your .env file.")

    gen_config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type="application/json",
    )
    last_error = None

    for model_id in FALLBACK_MODELS:
        for attempt in range(2):
            try:
                try:
                    client = genai.Client(api_key=api_key)
                    response = client.models.generate_content(
                        model=model_id,
                        contents=user_prompt,
                        config=gen_config,
                    )
                    return json.loads(response.text)
                except Exception as sdk_err:
                    err_text = str(sdk_err).lower()
                    if "certificate" in err_text or "ssl" in err_text:
                        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
                        payload = {
                            "systemInstruction": {"parts": [{"text": system_instruction}]},
                            "contents": [{"parts": [{"text": user_prompt}]}],
                            "generationConfig": {"responseMimeType": "application/json"},
                        }
                        r = requests.post(
                            url, json=payload, verify=False, timeout=REQUEST_TIMEOUT_SEC
                        )
                        r.raise_for_status()
                        raw_text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                        return json.loads(raw_text)
                    raise sdk_err
            except Exception as err:
                last_error = err
                time.sleep(0.5)

    raise RuntimeError(f"Gemini API failed after retries: {last_error}")


def verify_mcq(
    question: str,
    correct_answer: str,
    distractors: list[str],
    chunks: list[dict],
    top_k: int = DEFAULT_TOP_K,
    chunk_embeddings: np.ndarray | None = None,
    semantic_weight: float = DEFAULT_HYBRID_WEIGHT,
) -> dict:
    """Retrieve matching passages (hybrid TF-IDF + semantic) and run verification agents."""
    query = f"{question} {correct_answer}"
    query_emb = None
    if chunk_embeddings is not None:
        q_vecs = embed_texts([query], task_type="RETRIEVAL_QUERY")
        if q_vecs is not None:
            query_emb = q_vecs[0]

    top_chunks = retrieve_hybrid_chunks(
        query,
        chunks,
        top_k=top_k,
        chunk_embeddings=chunk_embeddings,
        query_embedding=query_emb,
        semantic_weight=semantic_weight,
    )
    length_flags = analyze_length_parity(correct_answer, distractors)
    lex_sims = compute_lexical_similarity(correct_answer, distractors)

    user_prompt = build_user_prompt(question, correct_answer, distractors, top_chunks)
    result = _call_gemini_json(user_prompt, system_instruction=SYSTEM_INSTRUCTION)

    if isinstance(result, list):
        result = result[0] if result and isinstance(result[0], dict) else {}
    if not isinstance(result, dict):
        result = {}

    for idx, item in enumerate(result.get("distractors", [])):
        if idx < len(length_flags):
            item["length_mismatch"] = length_flags[idx]
        if idx < len(lex_sims):
            item["lexical_similarity"] = lex_sims[idx]

    result["retrieved_chunks"] = top_chunks
    return result


def generate_mcqs_from_chunks(chunks: list[dict], count: int = 3) -> list[dict]:
    """Sample diverse passages from the PDF and generate grounded MCQs for self-audit."""
    if not chunks:
        return []
    step = max(len(chunks) // count, 1)
    sampled = [chunks[i] for i in range(0, len(chunks), step)][:count]
    passages_block = "\n\n".join(
        [f"[Page {c['page']}]\n{c['text']}" for c in sampled]
    )

    user_prompt = f"""
SOURCE PASSAGES:
{passages_block}

Generate exactly {count} distinct multiple-choice questions strictly based on the passages above.
Return JSON with this exact schema:
{{
  "mcqs": [
    {{
      "question": "question text",
      "correct_answer": "exact correct answer",
      "distractors": ["distractor 1", "distractor 2", "distractor 3"]
    }}
  ]
}}
"""
    data = _call_gemini_json(user_prompt, system_instruction=GENERATOR_SYSTEM_INSTRUCTION)
    return data.get("mcqs", [])


def prescreen_batch_mcqs(
    items: list[dict], chunks: list[dict], top_k: int = DEFAULT_TOP_K
) -> list[dict]:
    """Run instant vectorized TF-IDF matching & parity checks across 200-800+ MCQs."""
    if not chunks or not items:
        return []
    corpus = [c["text"] for c in chunks]
    queries = [f"{m['question']} {m['correct_answer']}" for m in items]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(corpus + queries)
    chunk_vecs = matrix[: len(corpus)]
    query_vecs = matrix[len(corpus) :]
    sim_matrix = cosine_similarity(query_vecs, chunk_vecs)

    screened = []
    for idx, item in enumerate(items):
        scores = sim_matrix[idx]
        top_idx = int(scores.argmax())
        best_score = float(scores[top_idx])
        best_page = chunks[top_idx]["page"]
        len_flags = analyze_length_parity(item["correct_answer"], item["distractors"])
        screened.append({
            "question": item["question"],
            "best_page": best_page,
            "tfidf_score": round(best_score, 3),
            "length_flag_count": sum(1 for f in len_flags if f),
        })
    return screened


def verify_batch_group(
    items_group: list[dict], chunks: list[dict], top_k: int = DEFAULT_TOP_K
) -> list[dict]:
    """Verify up to 20 MCQs in a single Gemini API call for fast batch audits."""
    payload_items = []
    per_item_meta = []
    for idx, item in enumerate(items_group):
        query = f"{item['question']} {item['correct_answer']}"
        top_chunks = retrieve_top_chunks(query, chunks, top_k=top_k)
        passages = " | ".join([f"[Page {c['page']}] {c['text'][:450]}" for c in top_chunks])
        payload_items.append({
            "id": idx,
            "question": item["question"],
            "correct_answer": item["correct_answer"],
            "distractors": item["distractors"],
            "passages": passages,
        })
        per_item_meta.append({
            "top_chunks": top_chunks,
            "length_flags": analyze_length_parity(item["correct_answer"], item["distractors"]),
            "lex_sims": compute_lexical_similarity(item["correct_answer"], item["distractors"]),
        })

    user_prompt = f"""
Verify each MCQ below strictly against its attached passages.
INPUT_MCQS:
{json.dumps(payload_items)}

Return ONLY valid JSON:
{{
  "results": [
    {{
      "id": integer,
      "is_grounded": true or false,
      "grounding_confidence": integer 0-100,
      "supporting_page": integer or null,
      "supporting_quote": "short verbatim quote or empty string",
      "grounding_verdict": "1 sentence explanation",
      "distractors": [
        {{
          "text": "distractor text",
          "plausibility_score": integer 0-100,
          "issue": "none, too_obvious, identical_to_answer, or off_topic",
          "feedback": "short reason",
          "suggested_rewrite": "better distractor or empty string"
        }}
      ]
    }}
  ]
}}
"""
    data = _call_gemini_json(user_prompt, system_instruction=SYSTEM_INSTRUCTION)
    if isinstance(data, list):
        data = {"results": data}
    raw_results = data.get("results", [])

    final_results = []
    for idx, item in enumerate(items_group):
        meta = per_item_meta[idx]
        res = raw_results[idx] if idx < len(raw_results) and isinstance(raw_results[idx], dict) else {}
        for d_idx, d in enumerate(res.get("distractors", [])):
            if d_idx < len(meta["length_flags"]):
                d["length_mismatch"] = meta["length_flags"][d_idx]
            if d_idx < len(meta["lex_sims"]):
                d["lexical_similarity"] = meta["lex_sims"][d_idx]
        res["question"] = item["question"]
        res["retrieved_chunks"] = meta["top_chunks"]
        final_results.append(res)
    return final_results
