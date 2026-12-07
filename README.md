# Source-Grounded MCQ & Distractor Verifier

An AI-powered quiz auditing and authoring studio that verifies whether multiple-choice questions are strictly grounded in source textbooks and evaluates distractor quality.

**Live Demo:** `<[url](https://mcqverifier-uxgzfpklktjvl9nu7onryw.streamlit.app/)>`

## Problem
AI-generated practice quizzes often hallucinate facts absent from the assigned material or include weak distractors (off-topic choices or length giveaways) that fail to test real understanding.

## Key Features
* **Single MCQ Verifier:** Indexes textbook PDFs by page, retrieves the top matching passages via TF-IDF cosine similarity, verifies verbatim source support with page citations, and scores each distractor (`0–100`) with **One-Click Apply Rewrite** suggestions.
* **Batch Quiz Scorecard:** Supports `.json` and `.csv` uploads (`200–400+` MCQs), runs instant local TF-IDF pre-screening, audits in parallel grouped Gemini batches, plots a Grounding vs. Distractor Plausibility chart (`Altair`), and exports an audit report CSV.
* **Self-Verifying MCQ Studio (Multi-Agent):** Agent 1 drafts fresh MCQs from sampled PDF passages while the Grounding and Distractor Critic agents immediately verify them.
* **Resilient Pipeline:** Cached PDF parsing (`@st.cache_data`), live sidebar tuning (`Chunk Size`, `Overlap`, `Top-K`), and automatic model/REST fallbacks.

## Tech Stack
* **AI & Agents:** Google Gemini API (`gemini-3.5-flash-lite` with automatic fallback models via `google-genai`)
* **Retrieval & Scoring:** `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`), `pdfplumber`
* **Frontend & Visuals:** `Streamlit`, `Altair`, `pandas`
* **Testing:** `pytest`

## Run Locally
1. Clone the repository:
   ```bat
   git clone https://github.com/17Vaibhav11Kashyap05/MCQ_Verifier.git
   cd MCQ_Verifier
   ```
2. Create a virtual environment and install dependencies:
   ```bat
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Add your Gemini API key in a `.env` file:
   ```env
   GEMINI_API_KEY=your_key_here
   ```
4. Launch the app:
   ```bat
   streamlit run app.py
   ```

## Run Tests
```bat
pip install pytest
pytest
```
