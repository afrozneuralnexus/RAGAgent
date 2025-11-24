# streamlit_rag_gemini_vertex.py
"""
Robust single-file Streamlit RAG app (Google Generative AI — Gemini).

Features / design choices in this corrected version:
- Uses `google-generativeai` (`genai`) for embeddings and generation.
- Token-based chunking via `tiktoken` with a safe char-fallback.
- FAISS for vector search when available, with a NumPy brute-force fallback if faiss is missing.
- Multiple named indexes persisted under ./indexes as .index (FAISS) + .meta.json.
- Chat-style UI with conversation history, ingestion tab, summarization tab, and index management.
- Defensive error handling and clear UI messages so Streamlit deploys won't crash.
- Auto-writes requirements.txt and README_RAG.txt (but does not attempt experimental Vertex integration to avoid runtime errors on Streamlit Cloud).

Run:
    1) Create a Python venv: python -m venv .venv && source .venv/bin/activate
    2) pip install -r requirements.txt
    3) export GOOGLE_API_KEY="YOUR_KEY"
    4) streamlit run streamlit_rag_gemini_vertex.py

Note: this file intentionally avoids Vertex code paths to reduce runtime errors on Streamlit Cloud. If you want Vertex, ask and I will add a tested Vertex implementation.
"""

import os
import json
import streamlit as st
from typing import List, Dict, Any, Optional
from pathlib import Path
import traceback

# Optional imports — each wrapped so the app still runs (with degraded functionality) when not present
try:
    import google.generativeai as genai
except Exception:
    genai = None

try:
    import tiktoken
except Exception:
    tiktoken = None

try:
    import faiss
    import numpy as np
except Exception:
    faiss = None
    import numpy as np  # still try numpy for fallback searches

try:
    from PyPDF2 import PdfReader
except Exception:
    PdfReader = None

try:
    import pandas as pd
except Exception:
    pd = None

# ---------------------------
# Write requirements.txt if missing
# ---------------------------
REQUIREMENTS = """
streamlit>=1.20
google-generativeai
faiss-cpu
numpy
pandas
PyPDF2
tiktoken
python-dotenv
""".strip()

Path("requirements.txt").write_text(REQUIREMENTS)

# ---------------------------
# Config & environment
# ---------------------------
INDEX_DIR = Path("indexes")
INDEX_DIR.mkdir(exist_ok=True)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if GOOGLE_API_KEY and genai:
    try:
        genai.configure(api_key=GOOGLE_API_KEY)
    except Exception:
        # configure may raise if library incompatible — we'll catch later when used
        pass

EMBED_MODEL = "models/embedding-001"
CHAT_MODEL = "gemini-1.5"  # change as needed

# ---------------------------
# Utilities: robust file reading
# ---------------------------

def read_pdf(file) -> str:
    if PdfReader is None:
        raise RuntimeError("PyPDF2 library is required to read PDFs. Add PyPDF2 to requirements.")
    reader = PdfReader(file)
    texts = []
    for p in reader.pages:
        t = p.extract_text()
        if t:
            texts.append(t)
    return "\n".join(texts)


def read_txt(file) -> str:
    raw = file.read()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    return raw


def read_csv(file) -> str:
    if pd is None:
        raise RuntimeError("pandas is required to read CSVs. Add pandas to requirements.")
    df = pd.read_csv(file)
    return df.to_csv(index=False)

# ---------------------------
# Token-based chunking (tiktoken fallback to char chunks)
# ---------------------------

def _get_token_encoder():
    if tiktoken is None:
        return None
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        # try a generic fallback
        try:
            return tiktoken.encoding_for_model("gpt-4o")
        except Exception:
            return None


def token_chunk_text(text: str, chunk_tokens: int = 500, overlap_tokens: int = 50) -> List[str]:
    enc = _get_token_encoder()
    if enc is None:
        # fallback to char-based chunking
        return char_chunk_text(text, chunk_size=2500, overlap=400)
    tokens = enc.encode(text)
    chunks: List[str] = []
    start = 0
    L = len(tokens)
    while start < L:
        end = min(start + chunk_tokens, L)
        chunk_tokens_slice = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens_slice)
        chunks.append(chunk_text)
        start = end - overlap_tokens
        if start < 0:
            start = 0
    return chunks


def char_chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(start + chunk_size, L)
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

# ---------------------------
# Embeddings via Google Generative AI (genai)
# ---------------------------

def embed_with_genai(texts: List[str]) -> List[List[float]]:
    if genai is None:
        raise RuntimeError("google-generativeai not installed or GOOGLE_API_KEY not set")
    embeddings: List[List[float]] = []
    BATCH = 32
    for i in range(0, len(texts), BATCH):
        batch = texts[i : i + BATCH]
        resp = genai.embed_content(model=EMBED_MODEL, content=batch, task_type="retrieval_document")
        # response shapes may vary by SDK version
        if isinstance(resp, dict) and "embedding" in resp:
            embeddings.append(resp["embedding"])
        else:
            # assume iterable
            for item in resp:
                if isinstance(item, dict) and "embedding" in item:
                    embeddings.append(item["embedding"])
                else:
                    # last-resort try: convert to list
                    embeddings.append(list(item))
    return embeddings

# ---------------------------
# FAISS helpers with fallback search
# ---------------------------

def build_faiss_index(embeddings: List[List[float]]):
    if faiss is None:
        raise RuntimeError("faiss not installed — install faiss-cpu or use the fallback search path")
    arr = np.array(embeddings).astype("float32")
    if arr.ndim != 2:
        raise RuntimeError("Embeddings must be 2D array")
    # normalize and build inner-product index (cosine similarity with normalized vectors)
    faiss.normalize_L2(arr)
    dim = arr.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(arr)
    return index


def save_index_faiss(index, metas: List[Dict[str, Any]], path_prefix: str):
    faiss.write_index(index, path_prefix + ".index")
    with open(path_prefix + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(metas, f, ensure_ascii=False, indent=2)


def load_index_faiss(path_prefix: str):
    index = faiss.read_index(path_prefix + ".index")
    with open(path_prefix + ".meta.json", "r", encoding="utf-8") as f:
        metas = json.load(f)
    return index, metas

# Fallback brute-force nearest neighbor using numpy (if faiss is missing)

def brute_force_search(embeddings_array: np.ndarray, query_emb: List[float], top_k: int):
    # embeddings_array: shape (N, D), normalized or not
    q = np.array(query_emb, dtype="float32")
    # cosine similarity: (a·b) / (||a||*||b||) — we normalize both
    def normalize(v):
        n = np.linalg.norm(v)
        return v / (n + 1e-12)
    qn = normalize(q)
    M = embeddings_array.astype("float32")
    # normalize rows
    rows_norm = np.linalg.norm(M, axis=1, keepdims=True)
    Mnorm = M / (rows_norm + 1e-12)
    sims = Mnorm.dot(qn)
    idx = np.argsort(-sims)[:top_k]
    scores = sims[idx]
    return list(zip(idx.tolist(), scores.tolist()))

# ---------------------------
# Query path (embed query, search index)
# ---------------------------

def embed_query_genai(query: str) -> List[float]:
    resp = genai.embed_content(model=EMBED_MODEL, content=query, task_type="retrieval_query")
    if isinstance(resp, dict) and "embedding" in resp:
        return resp["embedding"]
    else:
        return list(resp)

# ---------------------------
# LLM generation (Gemini) wrapper
# ---------------------------

def generate_with_genai(prompt: str, max_output_tokens: int = 512) -> str:
    if genai is None:
        raise RuntimeError("google-generativeai not installed or GOOGLE_API_KEY not set")
    model = genai.GenerativeModel(CHAT_MODEL)
    # Some versions accept generate_text / generate_content; generative model wrappers vary.
    try:
        resp = model.generate_content(prompt)
        if hasattr(resp, "text"):
            return resp.text
        # fallback
        return str(resp)
    except Exception as e:
        # try alternate API shape — genai.text.generate etc
        try:
            resp2 = genai.generate_text(model=CHAT_MODEL, prompt=prompt)
            # resp2 may be dict-like
            if isinstance(resp2, dict) and "candidates" in resp2:
                return resp2["candidates"][0].get("output", "")
            return str(resp2)
        except Exception:
            raise

# ---------------------------
# Prompt utilities
# ---------------------------

def build_prompt_for_answer(retrieved: List[Dict[str, Any]], question: str, max_context_chars: int = 3000) -> str:
    header = "You are a helpful assistant. Use ONLY the following document excerpts to answer the question. If the answer is not contained in the excerpts, say 'The document does not contain this information.'\n\n"
    context = ""
    current = 0
    for r in retrieved:
        snippet = f"Source: {r.get('source','unknown')}\n{r.get('text','')}\n---\n"
        if current + len(snippet) > max_context_chars:
            break
        context += snippet
        current += len(snippet)
    prompt = header + context + f"\nQuestion: {question}\nAnswer concisely and cite sources."
    return prompt

def build_prompt_for_summary(retrieved: List[Dict[str, Any]]) -> str:
    ctx = "".join([f"Source: {r.get('source','unknown')}\n{r.get('text','')}\n---\n" for r in retrieved])
    prompt = f"You are an assistant that summarizes documents. Provide (1) a short executive summary (3-5 sentences); (2) per-source 1-2 line bullet points; (3) any contradictions or missing info. Use ONLY the excerpts below as source.\n\n{ctx}\n\nProduce a clear labeled output."
    return prompt

# ---------------------------
# Streamlit UI
# ---------------------------

st.set_page_config(page_title="RAG — Gemini (robust)", layout="wide")
st.title("RAG Streamlit — Gemini (robust single-file)")

# Sidebar
with st.sidebar:
    st.header("Configuration")
    provider_info = st.markdown("Provider: Google Generative AI (Gemini). Set env var GOOGLE_API_KEY.")
    chunk_tokens = st.number_input("Chunk size (tokens)", min_value=64, max_value=2000, value=500, step=50)
    overlap_tokens = st.number_input("Overlap (tokens)", min_value=0, max_value=500, value=50, step=10)
    top_k = st.number_input("Top K retrieved", min_value=1, max_value=12, value=4)
    INDEX_NAME = st.text_input("Index name (new or existing)", value="default_index")

# Tabs
tabs = st.tabs(["Ingest & Index", "Chat (RAG)", "Multi-doc Summarize", "Manage Indexes", "Env / Logs"])

# ---------- INGEST TAB ----------
with tabs[0]:
    st.header("Upload files to ingest")
    uploaded = st.file_uploader("Upload PDF/TXT/CSV (multiple allowed)", accept_multiple_files=True)
    ingest_button = st.button("Ingest & Build Index")

    if ingest_button:
        if not uploaded:
            st.warning("Please upload one or more files to ingest.")
        else:
            all_texts: List[str] = []
            metas: List[Dict[str, Any]] = []
            for f in uploaded:
                name = f.name
                try:
                    if name.lower().endswith('.pdf'):
                        text = read_pdf(f)
                    elif name.lower().endswith('.csv'):
                        text = read_csv(f)
                    else:
                        text = read_txt(f)
                except Exception as e:
                    st.error(f"Error reading {name}: {e}")
                    continue
                text = text.replace('\r', ' ')
                chunks = token_chunk_text(text, chunk_tokens, overlap_tokens)
                for i, c in enumerate(chunks):
                    metas.append({"source": name, "chunk": i, "text": c})
                    all_texts.append(c)

            if not all_texts:
                st.error("No text extracted from uploaded files.")
            else:
                try:
                    with st.spinner("Creating embeddings..."):
                        embeds = embed_with_genai(all_texts)
                except Exception as e:
                    st.error("Embedding step failed: {}".format(e))
                    st.exception(traceback.format_exc())
                    st.stop()

                try:
                    if faiss is not None:
                        index = build_faiss_index(embeds)
                        save_index_faiss(index, metas, str(INDEX_DIR / INDEX_NAME))
                        st.success(f"FAISS index created with {len(all_texts)} chunks at indexes/{INDEX_NAME}.")
                    else:
                        # Save fallback data: embeddings + metas as JSON/npy
                        np_emb = np.array(embeds, dtype="float32")
                        np.save(INDEX_DIR / (INDEX_NAME + ".npy"), np_emb)
                        with open(INDEX_DIR / (INDEX_NAME + ".meta.json"), "w", encoding="utf-8") as f:
                            json.dump(metas, f, ensure_ascii=False, indent=2)
                        st.success(f"Fallback index saved (npy + meta) with {len(all_texts)} chunks at indexes/{INDEX_NAME}.")
                except Exception as e:
                    st.error(f"Failed building/saving index: {e}")
                    st.exception(traceback.format_exc())

# ---------- CHAT TAB ----------
with tabs[1]:
    st.header("Chat with your documents")
    # session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "selected_index" not in st.session_state:
        st.session_state.selected_index = INDEX_NAME

    # list indexes
    index_options = []
    for p in INDEX_DIR.glob("*.index"):
        index_options.append(p.stem)
    for p in INDEX_DIR.glob("*.npy"):
        index_options.append(p.stem)
    if not index_options:
        index_options = [INDEX_NAME]

    selected_index = st.selectbox("Choose index", options=index_options, index=0)
    st.session_state.selected_index = selected_index

    user_q = st.text_input("Enter your question:")
    send = st.button("Send")

    # show chat history
    for u, a in st.session_state.chat_history:
        st.markdown(f"**You:** {u}")
        st.markdown(f"**Assistant:** {a}")

    if send and user_q.strip():
        path_prefix = str(INDEX_DIR / selected_index)
        # load index
        try:
            if faiss is not None and Path(path_prefix + ".index").exists():
                idx, metas = load_index_faiss(path_prefix)
                # embed query
                qemb = embed_query_genai(user_q)
                # search
                qarr = np.array(qemb, dtype="float32").reshape(1, -1)
                faiss.normalize_L2(qarr)
                D, I = idx.search(qarr, int(top_k))
                retrieved = []
                for score, i_idx in zip(D[0], I[0]):
                    if i_idx < 0:
                        continue
                    m = dict(metas[i_idx])
                    m["score"] = float(score)
                    retrieved.append(m)
            elif Path(path_prefix + ".npy").exists():
                # fallback
                emb_arr = np.load(Path(path_prefix + ".npy"))
                with open(Path(path_prefix + ".meta.json"), "r", encoding="utf-8") as f:
                    metas = json.load(f)
                qemb = embed_query_genai(user_q)
                ranked = brute_force_search(emb_arr, qemb, int(top_k))
                retrieved = []
                for idx_i, score in ranked:
                    m = dict(metas[idx_i])
                    m["score"] = float(score)
                    retrieved.append(m)
            else:
                st.error("Selected index not found. Create an index in the Ingest tab first.")
                st.stop()
        except Exception as e:
            st.error(f"Error during retrieval: {e}")
            st.exception(traceback.format_exc())
            st.stop()

        # show retrieved
        st.write("### Retrieved snippets")
        for r in retrieved:
            st.markdown(f"**Source:** {r.get('source')} (score: {r.get('score'):.3f})")
            st.write(r.get('text','')[:500] + ("..." if len(r.get('text',''))>500 else ""))

        # build prompt and call model
        try:
            prompt = build_prompt_for_answer(retrieved, user_q)
            ans = generate_with_genai(prompt)
        except Exception as e:
            st.error(f"Error generating answer: {e}")
            st.exception(traceback.format_exc())
            st.stop()

        st.write("### Answer")
        st.write(ans)
        st.session_state.chat_history.append((user_q, ans))

# ---------- MULTI-DOC SUMMARIZE TAB ----------
with tabs[2]:
    st.header("Multi-document summarization")
    idx_choice = st.selectbox("Choose index to summarize", options=index_options, key="summ_idx")
    summarize_btn = st.button("Summarize index")

    if summarize_btn:
        path_prefix = str(INDEX_DIR / idx_choice)
        try:
            if faiss is not None and Path(path_prefix + ".index").exists():
                idx, metas = load_index_faiss(path_prefix)
                # simple approach: pick first 3 chunks from each source
                by_src = {}
                for m in metas:
                    by_src.setdefault(m.get('source','unknown'), []).append(m)
                sampled = []
                for s, items in by_src.items():
                    sampled.extend(items[:3])
                sampled = sampled[:200]
            elif Path(path_prefix + ".npy").exists():
                with open(Path(path_prefix + ".meta.json"), "r", encoding="utf-8") as f:
                    metas = json.load(f)
                by_src = {}
                for m in metas:
                    by_src.setdefault(m.get('source','unknown'), []).append(m)
                sampled = []
                for s, items in by_src.items():
                    sampled.extend(items[:3])
                sampled = sampled[:200]
            else:
                st.error("Index not found.")
                st.stop()

            prompt = build_prompt_for_summary(sampled)
            summary = generate_with_genai(prompt)
            st.subheader("Multi-document Summary")
            st.write(summary)
        except Exception as e:
            st.error(f"Error summarizing: {e}")
            st.exception(traceback.format_exc())

# ---------- MANAGE INDEXES TAB ----------
with tabs[3]:
    st.header("Manage Indexes")
    idx_files = list(INDEX_DIR.glob("*.index")) + list(INDEX_DIR.glob("*.npy"))
    if not idx_files:
        st.info("No indexes present. Create one under Ingest & Index.")
    for p in idx_files:
        name = p.stem
        cols = st.columns([3,1,1])
        cols[0].write(name)
        if cols[1].button("Inspect", key=f"inspect_{name}"):
            try:
                if (INDEX_DIR / (name + ".meta.json")).exists():
                    with open(INDEX_DIR / (name + ".meta.json"), "r", encoding="utf-8") as f:
                        metas = json.load(f)
                    st.write(f"Index {name}: {len(metas)} chunks")
                    st.write(metas[:5])
                else:
                    st.write("No meta.json available for this index.")
            except Exception as e:
                st.error(f"Error inspecting index: {e}")
                st.exception(traceback.format_exc())
        if cols[2].button("Delete", key=f"delete_{name}"):
            try:
                for ext in [".index", ".npy", ".meta.json"]:
                    fp = INDEX_DIR / (name + ext)
                    if fp.exists():
                        fp.unlink()
                st.success(f"Deleted index {name}")
                st.experimental_rerun()
            except Exception as e:
                st.error(f"Could not delete index: {e}")
                st.exception(traceback.format_exc())

# ---------- ENV / LOGS TAB ----------
with tabs[4]:
    st.header("Environment & Status")
    st.write(f"google-generativeai installed: {'yes' if genai else 'no'}")
    st.write(f"tiktoken installed: {'yes' if tiktoken else 'no'}")
    st.write(f"faiss installed: {'yes' if faiss else 'no'}")
    st.write(f"PyPDF2 installed: {'yes' if PdfReader else 'no'}")
    st.write(f"pandas installed: {'yes' if pd else 'no'}")
    st.write(f"GOOGLE_API_KEY set: {'yes' if GOOGLE_API_KEY else 'no'}")

# Write a short README file
README = """
RAG Streamlit (Gemini) — corrected single-file app

Run:
    pip install -r requirements.txt
    export GOOGLE_API_KEY="YOUR_KEY"
    streamlit run streamlit_rag_gemini_vertex.py

This version avoids experimental Vertex code to reduce deployment failures on Streamlit Cloud.
"""
Path("README_RAG.txt").write_text(README)

# End of file
