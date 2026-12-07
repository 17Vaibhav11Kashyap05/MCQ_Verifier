import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from verifier import (
    analyze_length_parity,
    build_user_prompt,
    compute_lexical_similarity,
    extract_pdf_chunks,
    prescreen_batch_mcqs,
    retrieve_hybrid_chunks,
    retrieve_top_chunks,
)

MINIMAL_PDF = (
    b"%PDF-1.4\n"
    b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
    b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
    b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
    b"4 0 obj << /Length 55 >> stream\nBT /F1 12 Tf 72 720 Td (Queue follows FIFO principle.) Tj ET\nendstream endobj\n"
    b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
    b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n0000000241 00000 n \n0000000346 00000 n \n"
    b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n414\n%%EOF"
)


def test_extract_pdf_chunks_preserves_page_numbers():
    chunks = extract_pdf_chunks(MINIMAL_PDF, chunk_size=200, overlap=50)
    assert len(chunks) == 1
    assert chunks[0]["page"] == 1
    assert "Queue follows FIFO principle." in chunks[0]["text"]


def test_retrieve_top_chunks_ranks_relevant_passage_first():
    chunks = [
        {"page": 1, "text": "Stacks use LIFO order for push and pop operations."},
        {"page": 2, "text": "Queues follow FIFO First In First Out ordering."},
        {"page": 3, "text": "Binary trees store hierarchical parent child nodes."},
    ]
    top = retrieve_top_chunks("Which structure follows FIFO order? Queue", chunks, top_k=2)
    assert len(top) == 2
    assert top[0]["page"] == 2
    assert top[0]["score"] > top[1]["score"]


def test_retrieve_top_chunks_handles_empty_input():
    assert retrieve_top_chunks("Queue", [], top_k=3) == []


def test_retrieve_hybrid_chunks_combines_semantic_and_tfidf():
    chunks = [
        {"page": 1, "text": "Stacks use LIFO order."},
        {"page": 2, "text": "Queues use FIFO order."},
    ]
    chunk_embs = np.array([[0.1, 0.9], [0.95, 0.05]], dtype=np.float32)
    query_emb = np.array([1.0, 0.0], dtype=np.float32)

    top = retrieve_hybrid_chunks(
        "first in first out data structure",
        chunks,
        top_k=2,
        chunk_embeddings=chunk_embs,
        query_embedding=query_emb,
        semantic_weight=0.7,
    )
    assert top[0]["page"] == 2
    assert top[0]["semantic_score"] > top[1]["semantic_score"]


def test_analyze_length_parity_flags_giveaways():
    flags = analyze_length_parity("8", ["4", "12", "Address of a[1]"])
    assert flags == [False, False, True]


def test_compute_lexical_similarity_returns_percentages():
    sims = compute_lexical_similarity("HTTPS", ["HTTP", "Banana"])
    assert len(sims) == 2
    assert sims[0] > sims[1]
    assert compute_lexical_similarity("Queue", []) == []


def test_build_user_prompt_contains_passages_and_mcq():
    prompt = build_user_prompt(
        question="What order does a Queue use?",
        correct_answer="FIFO",
        distractors=["LIFO", "Random", "Sorted"],
        top_chunks=[{"page": 4, "text": "A queue is a FIFO structure."}],
    )
    assert "[Page 4]" in prompt
    assert "What order does a Queue use?" in prompt
    assert "FIFO" in prompt


def test_prescreen_batch_mcqs_scores_and_counts_flags():
    chunks = [
        {"page": 1, "text": "A queue follows the FIFO First In First Out principle."},
        {"page": 2, "text": "A stack follows the LIFO Last In First Out principle."},
    ]
    items = [
        {
            "question": "Which principle does a queue follow?",
            "correct_answer": "FIFO",
            "distractors": ["LIFO", "A very long unrelated distractor option", "Random"],
        }
    ]
    results = prescreen_batch_mcqs(items, chunks)
    assert len(results) == 1
    assert results[0]["best_page"] == 1
    assert results[0]["tfidf_score"] > 0
    assert results[0]["length_flag_count"] == 1
