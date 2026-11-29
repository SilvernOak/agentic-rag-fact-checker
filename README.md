# 📚 Autonomous Literary Fact-Checker (Agentic RAG)

An autonomous Retrieval-Augmented Generation (RAG) agent that verifies narrative and character claims against full-length novels and long-form `.txt` documents. Instead of relying on single-pass semantic search, the system combines **Hybrid Retrieval**, **Cross-Encoder Re-ranking**, and an **iterative LLM reasoning loop** that dynamically reformulates search queries until it gathers enough evidence for a verdict.

## 🏗️ Architecture

```text
User Claim + Uploaded Document (.txt)
               │
               ▼
   Recursive Chunking (1000 chars, 200 overlap)
         ┌─────┴─────┐
         ▼           ▼
   ChromaDB Vector   BM25 Keyword
   (all-MiniLM)      Index
         └─────┬─────┘
               ▼
    Reciprocal Rank Fusion (RRF) — Top 20
               │
               ▼
   Cross-Encoder Re-ranker (ms-marco-MiniLM) — Top 5
               │
               ▼
  ┌───▶ Autonomous Agent (Llama 3.3 70B via Groq)
  │            │
  │    Needs more evidence?
  │      ├── YES ──▶ Generate 2–4 targeted keywords (with query memory) ──┐
  │      │                                                                │
  └──────┴────────────────────────────────────────────────────────────────┘
         └── NO  ──▶ Structured JSON Output (Verdict + Reasoning + Evidence)
```

## ✨ Key Features
Hybrid Search with Reciprocal Rank Fusion (RRF): Combines dense vector search (ChromaDB + all-MiniLM-L6-v2) with sparse lexical search (BM25Okapi) to eliminate "keyword blindness" on proper nouns, character aliases, and dates.

Cross-Encoder Re-ranking: Uses cross-encoder/ms-marco-MiniLM-L-6-v2 to deeply score query–passage pairs from the top 20 hybrid candidates and pass only the top 5 passages to the LLM.

Autonomous Multi-Step Agent Loop: Powered by llama-3.3-70b-versatile (via Groq) enforcing strict JSON tool-use schemas. The agent tracks past queries to avoid redundant searches, self-corrects when initial evidence is insufficient, and enforces a step budget.

Interactive Streamlit UI: Supports uploading any .txt story, caches vector/BM25 indexes for fast repeat queries, streams live agent reasoning steps, and displays retrieved evidence passages.

## 🛠️ Tech Stack
LLM & Inference: Meta Llama 3.3 70B via Groq (langchain-groq)

Embeddings & Re-ranking: sentence-transformers/all-MiniLM-L6-v2, cross-encoder/ms-marco-MiniLM-L-6-v2

Retrieval & Storage: ChromaDB, rank_bm25, LangChain

Frontend: Streamlit

## 🚀 Getting Started
Prerequisites

Python 3.10+

A free Groq API Key

Local Setup
```Bash
# 1. Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/agentic-rag-fact-checker.git
cd agentic-rag-fact-checker

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app
streamlit run app.py
```
### Usage
Enter your Groq API key in the sidebar.

Upload any .txt novel or story (tested on full-length works like The Count of Monte Cristo — 3,600+ chunks).

Enter a claim about a character or plot event and click Verify Claim to watch the agent's step-by-step investigation.

## 🗺️ Roadmap
[ ] Add automated evaluation benchmark suite comparing Standard RAG, CoT, Hybrid Search, and Agentic RAG

[ ] Deploy live demo on Streamlit Community Cloud

[ ] Support PDF/EPUB document ingestion and chapter-level metadata filtering
