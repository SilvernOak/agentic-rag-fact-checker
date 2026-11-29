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
