# Source-Grounded MCQ & Distractor Verifier

Built for **NEXTGEN AI Hackathon 2026** (Theme: *AI for Education* — [PS-08](https://aihackathon-t.vercel.app/problems/ps-08)).

## Problem
AI-generated practice quizzes often hallucinate facts not present in the source material or include obviously weak distractors (off-topic options or length giveaways) that fail to test real understanding.

## Solution
An agentic verification pipeline that:
1. **Indexes textbook PDFs** into overlapping, page-numbered passages.
2. **Retrieves matching source context** for each MCQ using TF-IDF cosine similarity.
3. **Verifies factual grounding** via a Gemini-powered Grounding Agent that returns a `Grounded / Ungrounded` verdict, confidence score, and exact supporting page/quote.
4. **Scores distractor quality** via a Distractor Critic Agent + length-parity checks, flagging weak options and suggesting stronger replacements.

## AI Tools, APIs & Libraries Used
* **LLM & Agentic Verification:** Google Gemini API (`gemini-3.5-flash-lite` via `google-genai`)
* **PDF Extraction:** `pdfplumber`
* **Retrieval & Similarity:** `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`)
* **Frontend UI:** `streamlit`
* **Environment Management:** `python-dotenv`
* **Sample Data:** `samples/DSA_90_MCQs_Cpp_Logical.pdf`

## How to Run Locally
1. Clone the repo and navigate to the project folder:
   ```bat
   git clone https://github.com/17Vaibhav11Kashyap05/MCQ_Verifier.git
   cd MCQ_Verifier
   ```
2. Create a virtual environment and install dependencies:
   ```bat
   python -m venv .venv
   .venv\Scripts\activate
   pip install streamlit pdfplumber google-genai python-dotenv scikit-learn
   ```
3. Add your Gemini API key in a `.env` file:
   ```env
   GEMINI_API_KEY=your_key_here
   ```
4. Launch the app:
   ```bat
   streamlit run app.py
   ```
