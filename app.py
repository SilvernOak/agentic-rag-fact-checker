import sys
try:  # newer SQLite for ChromaDB on Linux/Colab; skipped where pysqlite3 isn't installed
    __import__('pysqlite3')
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass

import os
import json
import numpy as np
import torch
import streamlit as st
import time

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi

# ─────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────
st.set_page_config(page_title="Literary Fact-Checker", page_icon="📚", layout="wide")

# Sidebar for API Key
with st.sidebar:
    st.header("🔑 Authentication")
    groq_api_key = st.text_input("Enter your Groq API Key:", type="password")
    st.markdown("[Get your free Groq key here](https://console.groq.com/keys)")
    st.divider()
    st.info("This app uses a Hybrid Search pipeline with a Cross-Encoder re-ranker and an autonomous LLM Agent.")

# ─────────────────────────────────────────────
# CACHED BACKEND FUNCTIONS
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading Cross-Encoder Model...")
def load_cross_encoder():
    return CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)

@st.cache_resource(show_spinner="Processing Story & Building Databases...")
def process_document(file_content: str):
    """Chunks the text, builds Vector DB, and builds BM25 Index. Caches the result!"""
    # 1. Split Text
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(file_content)

    # 2. Build Vector DB
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )
    vector_db = Chroma.from_texts(texts=chunks, embedding=embedding_model)

    # 3. Build BM25 Index
    tokenized_corpus = [chunk.lower().split() for chunk in chunks]
    bm25_index = BM25Okapi(tokenized_corpus)

    return vector_db, bm25_index, chunks

# ─────────────────────────────────────────────
# SEARCH PIPELINE
# ─────────────────────────────────────────────
def retrieve_context_hybrid(claim: str, vector_db, bm25_index, chunks_list, k: int = 10) -> list[str]:
    """Retrieves chunks using Vector + BM25, fuses with RRF."""
    # 1. Vector Search
    vector_results = vector_db._collection.query(query_texts=[claim], n_results=k)
    vector_chunks = vector_results['documents'][0]

    # 2. BM25 Search
    tokenized_query = claim.lower().split()
    bm25_scores = bm25_index.get_scores(tokenized_query)
    top_bm25_indices = np.argsort(bm25_scores)[::-1][:k]
    bm25_chunks = [chunks_list[i] for i in top_bm25_indices]

    # 3. Reciprocal Rank Fusion
    rrf_scores = {}
    for rank, chunk in enumerate(vector_chunks):
        rrf_scores[chunk] = rrf_scores.get(chunk, 0) + (1.0 / (rank + 60))
    for rank, chunk in enumerate(bm25_chunks):
        rrf_scores[chunk] = rrf_scores.get(chunk, 0) + (1.0 / (rank + 60))

    fused_chunks = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [chunk for chunk, score in fused_chunks[:k]]

def retrieve_context_reranked(claim: str, vector_db, bm25_index, chunks_list, cross_encoder, final_k: int = 5) -> list[str]:
    """Uses Hybrid Search to grab 10, then Cross-Encoder to pick the top 5."""
    hybrid_chunks = retrieve_context_hybrid(claim, vector_db, bm25_index, chunks_list, k=20)
    pairs = [[claim, chunk] for chunk in hybrid_chunks]
    scores = cross_encoder.predict(pairs)
    ranked_indices = np.argsort(scores)[::-1]
    return [hybrid_chunks[i] for i in ranked_indices[:final_k]]

# ─────────────────────────────────────────────
# AGENT LOGIC
# ─────────────────────────────────────────────
def call_llm(prompt: str, api_key: str) -> str:
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, groq_api_key=api_key)
    response = llm.invoke(prompt)
    return response.content.strip()

def agent_verify_claim(claim: str, vector_db, bm25_index, chunks_list, cross_encoder, api_key: str, status_container):
    """The autonomous JSON loop, modified to update the Streamlit UI!"""

    # Formatting the query to make it easier for the LLM
    clean_search_query = claim.replace("Regarding ", "").replace("regarding ", "").replace(":", "").strip()

    past_queries = [clean_search_query]
    # Initial search
    context_chunks = retrieve_context_reranked(clean_search_query, vector_db, bm25_index, chunks_list, cross_encoder)

    step = 1
    max_steps = 4

    while step <= max_steps:
        status_container.write(f"**Step {step}:** Analyzing current context...")

        context_str = "\n\n".join([f"[Passage {i+1}]: {c}" for i, c in enumerate(context_chunks)])

        agent_prompt = f"""You are an insightful literary fact-checking agent.
Your goal is to evaluate if this claim aligns with the story: "{claim}"

CURRENT KNOWLEDGE BASE:
{context_str}

PAST SEARCHES YOU ALREADY TRIED: {past_queries}
CURRENT STEP: {step} out of {max_steps}

INSTRUCTIONS:
Read the retrieved passages. Do you have enough narrative context to determine if the claim is Consistent (1) or Inconsistent (0)?
- If YES: Output a final verdict.
- If NO: Formulate a new search query to find the missing context.

CRITICAL GUIDELINES FOR LITERATURE:
1. Semantic Leniency: Be mindful of synonyms, archaic translations, and narrative phrasing. Do not be overly pedantic about exact word matches.
2. Keyword-Optimized Searching: If you must search, use 2-4 highly specific keywords (e.g., "Faria deduce Danglars Fernand"). Do not use full sentences.
3. Unsupported Claims: If you have searched multiple times and found no evidence, reasonably infer it is a fabricated contradiction and output a final verdict of 0 (Inconsistent).
4. TIME LIMIT AWARENESS: If your CURRENT STEP equals {max_steps}, you are out of time. You CANNOT search again. You MUST output a final_verdict (1 or 0) based on whatever information you currently have.

FORMATTING INSTRUCTIONS:
You MUST respond in strict, valid JSON format.
DO NOT output any conversational text, preamble, or labels before or after the JSON. Output ONLY the JSON object.
You must generate the "reasoning" key FIRST.

Your JSON must match ONE of these two exact schemas:

Schema for Searching:
{{"reasoning": "why you need more info", "action": "search", "query": "2-4 specific keywords"}}

Schema for Final Verdict:
{{"reasoning": "your detailed explanation comparing the text to the claim", "action": "final_verdict", "verdict": 1}}
"""
        try:
            raw_response = call_llm(agent_prompt, api_key)
            clean_json = raw_response.replace('```json', '').replace('```', '').strip()
            decision = json.loads(clean_json)
        except Exception as e:
            status_container.error(f"JSON Error. The Agent said: {raw_response}")
            step += 1
            continue

        action = decision.get("action")
        reasoning = decision.get("reasoning", "")

        if action == "search":
            new_query = decision.get("query")
            status_container.info(f"🤔 **Agent Reasoning:** {reasoning}")
            status_container.write(f"🔍 **Action:** Triggering search for `{new_query}`...")

            past_queries.append(new_query)
            new_chunks = retrieve_context_reranked(new_query, vector_db, bm25_index, chunks_list, cross_encoder)
            context_chunks.extend(new_chunks)
            step += 1

        elif action == "final_verdict":
            status_container.success("🎯 Final Verdict Reached!")
            return {
                "verdict": decision.get("verdict"),
                "reasoning": reasoning,
                "context": context_chunks
            }
        else:
            step += 1

    return {"verdict": -1, "reasoning": "Max steps reached.", "context": context_chunks}

# ─────────────────────────────────────────────
# STREAMLIT UI BUILDER
# ─────────────────────────────────────────────
st.title("📚 Autonomous Literary Fact-Checker")
st.markdown("Upload *any* story or novel (.txt), enter a claim, and watch the RAG agent investigate.")

# 1. File Upload
uploaded_file = st.file_uploader("Upload Story (.txt)", type=["txt"])

if uploaded_file is not None:
    # Read file and build DBs (Cached)
    file_content = uploaded_file.read().decode("utf-8")
    vector_db, bm25_index, chunks_list = process_document(file_content)
    cross_encoder = load_cross_encoder()

    st.success(f"✅ Document loaded and indexed! ({len(chunks_list)} chunks generated)")

    # 2. User Input
    user_claim = st.text_input("Enter a claim to fact-check:", placeholder="e.g., Faria dug a tunnel in the Château d'If")

    if st.button("Verify Claim", type="primary"):
        if not groq_api_key:
            st.error("⚠️ Please enter your Groq API Key in the sidebar first!")
        elif not user_claim:
            st.warning("⚠️ Please enter a claim!")
        else:
            st.divider()
            st.subheader("🧠 Live Agent Reasoning")

            # The Status Box
            with st.status("Agent is investigating...", expanded=True) as status:
                result = agent_verify_claim(
                    claim=user_claim,
                    vector_db=vector_db,
                    bm25_index=bm25_index,
                    chunks_list=chunks_list,
                    cross_encoder=cross_encoder,
                    api_key=groq_api_key,
                    status_container=st
                )
                status.update(label="Investigation Complete!", state="complete", expanded=False)

            # Final Verdict Display
            st.divider()
            verdict_val = result.get("verdict")
            if verdict_val == 1:
                st.success("### ✅ VERDICT: CONSISTENT")
            elif verdict_val == 0:
                st.error("### ❌ VERDICT: INCONSISTENT")
            else:
                st.warning("### ⚠️ VERDICT: UNDECIDED")

            st.markdown(f"**Agent Explanation:** {result.get('reasoning')}")

            # Optional: Show the context it used
            with st.expander("View Retrieved Evidence"):
                for i, chunk in enumerate(result.get("context", [])[:3]):
                    st.markdown(f"**Passage {i+1}:**\n> {chunk}")
