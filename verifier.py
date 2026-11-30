import json
import os
import pdfplumber
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

MODEL_ID = "gemini-3.5-flash-lite"


def extract_pdf_chunks(pdf_file, chunk_size: int = 900, overlap: int = 150):
    """Extract overlapping text chunks with exact page numbers from a PDF."""
    chunks = []
    with pdfplumber.open(pdf_file) as pdf:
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
                start += chunk_size - overlap
    return chunks


def retrieve_top_chunks(query: str, chunks: list[dict], top_k: int = 3):
    """Find the top matching textbook passages using TF-IDF cosine similarity."""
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


def analyze_length_parity(correct_answer: str, distractors: list[str]):
    """Flag obvious length giveaways between the correct answer and distractors."""
    ans_len = max(len(correct_answer.split()), 1)
    flags = []
    for d in distractors:
        d_len = max(len(d.split()), 1)
        ratio = max(ans_len / d_len, d_len / ans_len)
        flags.append(ratio >= 2.0)
    return flags


def verify_mcq(question: str, correct_answer: str, distractors: list[str], chunks: list[dict]):
    """Run retrieval + Gemini grounding & distractor critique."""
    query = f"{question} {correct_answer}"
    top_chunks = retrieve_top_chunks(query, chunks, top_k=3)
    context_block = "\n\n".join(
        [f"[Page {c['page']}]\n{c['text']}" for c in top_chunks]
    )

    length_flags = analyze_length_parity(correct_answer, distractors)

    prompt = f"""
You are an academic MCQ Grounding & Distractor Verification Agent.
Analyze the MCQ strictly against the retrieved textbook passages below.

TEXTBOOK PASSAGES:
{context_block}

MCQ TO VERIFY:
Question: {question}
Correct Answer: {correct_answer}
Distractors: {json.dumps(distractors)}

Return ONLY valid JSON with this exact schema:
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

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    result = json.loads(response.text)

    for idx, item in enumerate(result.get("distractors", [])):
        if idx < len(length_flags):
            item["length_mismatch"] = length_flags[idx]

    result["retrieved_chunks"] = top_chunks
    return result
