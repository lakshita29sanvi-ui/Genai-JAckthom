"""
StudyMate — single-file Streamlit app (PDF -> FAISS -> LLM answers)

Save as: studymate_singlefile.py
Run:     streamlit run studymate_singlefile.py

Suggested requirements (put in requirements.txt):
streamlit
pymupdf
sentence-transformers
faiss-cpu
transformers
torch
tqdm
python-dotenv

Notes:
- This file tries to use GPU if available for the model (transformers/torch).
- The chosen generation model 'ibm-granite/granite-4.0-h-1b' may be large; ensure you have the resources.
- If the model/tokenizer doesn't support `apply_chat_template`, the code will fall back to a simple prompt template.
- Index and metadata are saved to data/indexes by default.
"""

import os
import io
import sys
import time
import pickle
import pathlib
import tempfile
import threading
from typing import List, Dict, Any

import streamlit as st

# PDF extraction
import fitz  # PyMuPDF

# Embeddings
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# LLM
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Utility
from tqdm.auto import tqdm

# ---------------------------
# Config / Defaults
# ---------------------------
BASE_DIR = pathlib.Path("data")
UPLOAD_DIR = BASE_DIR / "uploads"
INDEX_DIR = BASE_DIR / "indexes"
INDEX_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 dim; change if using another model
FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
META_PATH = INDEX_DIR / "meta.pkl"

# Generation model (from user snippet)
GEN_MODEL_NAME = os.getenv("GEN_MODEL", "ibm-granite/granite-4.0-h-1b")

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))         # words per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))   # words overlap

# Retrieval
TOP_K = int(os.getenv("TOP_K", "5"))

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------
# Utilities: PDF extraction & chunking
# ---------------------------
def extract_pages_from_pdf(path: str) -> List[Dict[str, Any]]:
    """Extracts text per page from a PDF file using PyMuPDF.
    Returns list of dicts: {'page': int, 'text': str}
    """
    doc = fitz.open(path)
    pages = []
    for i in range(len(doc)):
        page = doc.load_page(i)
        raw = page.get_text("text")
        # basic cleaning
        text = " ".join(raw.split())
        pages.append({"page": i + 1, "text": text})
    doc.close()
    return pages


def chunk_pages(pages: List[Dict[str, Any]], chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> List[Dict[str, Any]]:
    """Chunk page-level text into overlapping chunks (word-based)."""
    chunks = []
    for p in pages:
        text = p.get("text", "")
        if not text:
            continue
        tokens = text.split()
        if len(tokens) <= chunk_size:
            chunks.append({"page": p["page"], "text": " ".join(tokens)})
            continue
        i = 0
        while i < len(tokens):
            chunk_tokens = tokens[i:i + chunk_size]
            chunk_text = " ".join(chunk_tokens)
            chunks.append({"page": p["page"], "text": chunk_text})
            if i + chunk_size >= len(tokens):
                break
            i += chunk_size - overlap
    return chunks


# ---------------------------
# Indexer: embed + FAISS
# ---------------------------
class StudyMateIndexer:
    def __init__(self, embedding_model_name=EMBEDDING_MODEL_NAME, dim=EMBEDDING_DIM,
                 index_path=str(FAISS_INDEX_PATH), meta_path=str(META_PATH), use_gpu=False):
        self.embedding_model_name = embedding_model_name
        self.dim = dim
        self.index_path = index_path
        self.meta_path = meta_path
        self.use_gpu = use_gpu and faiss.get_num_gpus() > 0
        self.model = SentenceTransformer(self.embedding_model_name)
        self.index = None
        self.meta = None

    def build(self, docs: List[Dict[str, Any]], normalize=True, use_multiprocessing=False):
        """
        docs: list of dicts with keys: 'text', 'page', 'source'
        """
        texts = [d["text"] for d in docs]
        # compute embeddings
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        if embeddings.shape[1] != self.dim:
            # adapt dim
            self.dim = embeddings.shape[1]

        # normalize for cosine if requested
        if normalize:
            faiss.normalize_L2(embeddings.astype(np.float32))

        # create index (inner product)
        index = faiss.IndexFlatIP(self.dim)
        if self.use_gpu:
            # convert to gpu index
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
        index.add(embeddings.astype(np.float32))
        # save
        self.index = index
        self.meta = docs
        faiss.write_index(faiss.index_gpu_to_cpu(index) if self.use_gpu else index, self.index_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.meta, f)

    def load(self):
        if not os.path.exists(self.index_path) or not os.path.exists(self.meta_path):
            raise FileNotFoundError("Index or metadata not found. Build index first.")
        self.index = faiss.read_index(self.index_path)
        with open(self.meta_path, "rb") as f:
            self.meta = pickle.load(f)

    def query(self, query_text: str, top_k=TOP_K) -> List[Dict[str, Any]]:
        """Return top_k metadata dicts for query_text."""
        if self.index is None:
            self.load()
        q_emb = self.model.encode([query_text], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        D, I = self.index.search(q_emb.astype(np.float32), top_k)
        results = []
        for idx in I[0]:
            if idx < 0 or idx >= len(self.meta):
                continue
            results.append(self.meta[int(idx)])
        return results


# ---------------------------
# LLM generation via transformers
# ---------------------------
class StudyMateLLM:
    def __init__(self, model_name=GEN_MODEL_NAME, device=DEVICE, dtype=torch.float16 if DEVICE == "cuda" else torch.float32):
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.tokenizer = None
        self.model = None
        self._load_model()

    def _load_model(self):
        st.info(f"Loading generation model '{self.model_name}' onto {self.device} (may take a while)...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
            # Some tokenizers require padding side or settings — handled by tokenizer defaults
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=self.dtype, device_map="auto" if self.device == "cuda" else None)
            # Move to device if not using device_map
            if self.device == "cpu" and hasattr(self.model, "to"):
                self.model.to(self.device)
        except Exception as e:
            st.error(f"Failed to load model {self.model_name}: {e}")
            raise

    def _build_prompt(self, question: str, contexts: List[Dict[str, Any]]) -> str:
        """Create a prompt including contexts with page citations. Keep it simple and deterministic."""
        system_prompt = "You are StudyMate, an academic assistant. Answer using ONLY the provided context. Cite page numbers in square brackets like [page 5]. If the answer is not in the context, say you couldn't find it."
        ctxs = []
        for c in contexts:
            # limit context length to avoid huge prompts
            text_snip = c["text"]
            ctxs.append(f"[source: {c.get('source','unknown')} page {c.get('page','?')}]\n{text_snip}")
        context_block = "\n\n---\n\n".join(ctxs)
        prompt = f"{system_prompt}\n\nContext:\n{context_block}\n\nUser Question:\n{question}\n\nAnswer concisely and include citations."
        return prompt

    def generate(self, question: str, contexts: List[Dict[str, Any]], max_new_tokens: int = 256, temperature: float = 0.0) -> str:
        """Generate a response given question and retrieved contexts."""
        prompt = self._build_prompt(question, contexts)

        # The user gave an example using a chat template method; attempt to use it if available:
        try:
            # some tokenizers provide apply_chat_template or helper utilities
            inputs = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt"
            )
            # move tensors to device
            for k, v in inputs.items():
                inputs[k] = v.to(self.model.device)
            # generate
            outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=(temperature > 0.0), temperature=temperature)
            # decode only generated portion
            input_len = inputs["input_ids"].shape[-1]
            gen = self.tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
            return gen.strip()
        except Exception:
            # fallback: standard text generation by tokenizing the prompt
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(self.model.device)
            output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=(temperature > 0.0), temperature=temperature)
            gen = self.tokenizer.decode(output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
            return gen.strip()


# ---------------------------
# Streamlit UI logic
# ---------------------------
st.set_page_config(page_title="StudyMate — PDF Q&A", layout="wide")
st.title("StudyMate — Conversational Q&A for PDFs")

col1, col2 = st.columns([1, 2])

with col1:
    st.header("Upload & Index")
    uploaded_files = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)
    if uploaded_files:
        saved_paths = []
        for up in uploaded_files:
            safe_name = up.name.replace("/", "_").replace("\\", "_")
            save_path = UPLOAD_DIR / safe_name
            with open(save_path, "wb") as f:
                f.write(up.read())
            saved_paths.append(save_path)
        st.success(f"Saved {len(saved_paths)} file(s) to {UPLOAD_DIR}")

    index_building = st.button("Build / Rebuild Index from uploaded PDFs")
    if index_building:
        # Gather all PDFs in UPLOAD_DIR
        pdf_paths = list(UPLOAD_DIR.glob("*.pdf"))
        if not pdf_paths:
            st.error("No PDFs found in uploads. Upload files first.")
        else:
            with st.spinner("Extracting, chunking, embedding, and indexing — this may take a while..."):
                all_chunks = []
                for p in pdf_paths:
                    try:
                        pages = extract_pages_from_pdf(str(p))
                    except Exception as e:
                        st.error(f"Failed to extract {p}: {e}")
                        continue
                    chunks = chunk_pages(pages)
                    for c in chunks:
                        c.update({"source": p.name})
                    all_chunks.extend(chunks)

                if not all_chunks:
                    st.error("No text was extracted from uploaded PDFs.")
                else:
                    st.info(f"Total chunks to index: {len(all_chunks)}")
                    indexer = StudyMateIndexer(embedding_model_name=EMBEDDING_MODEL_NAME, dim=EMBEDDING_DIM,
                                               index_path=str(FAISS_INDEX_PATH), meta_path=str(META_PATH))
                    indexer.build(all_chunks)
                    st.success(f"Built FAISS index with {len(all_chunks)} chunks. Index saved to {INDEX_DIR}")

    st.markdown("---")
    st.header("Settings")
    st.text_input("Embedding model name", value=EMBEDDING_MODEL_NAME, key="embed_name")
    st.text_input("Generation model name", value=GEN_MODEL_NAME, key="gen_name")
    st.number_input("Chunk size (words)", value=CHUNK_SIZE, step=100, key="chunk_size")
    st.number_input("Chunk overlap (words)", value=CHUNK_OVERLAP, step=50, key="chunk_overlap")
    st.number_input("Top-k retrieval", value=TOP_K, min_value=1, max_value=50, key="top_k")
    st.write(f"Device for generation model: **{DEVICE}**")

with col2:
    st.header("Ask questions")
    question = st.text_input("Ask a question about the uploaded PDFs (press Enter to submit):")
    gen_button = st.button("Get Answer")
    if gen_button and question:
        # Load or create indexer
        try:
            indexer = StudyMateIndexer(embedding_model_name=st.session_state.get("embed_name", EMBEDDING_MODEL_NAME),
                                       dim=EMBEDDING_DIM, index_path=str(FAISS_INDEX_PATH), meta_path=str(META_PATH))
            indexer.load()
        except Exception as e:
            st.error(f"Could not load index: {e}. Build the index first.")
            st.stop()

        # retrieve
        top_k = st.session_state.get("top_k", TOP_K)
        with st.spinner("Retrieving relevant passages..."):
            contexts = indexer.query(question, top_k=top_k)
        if not contexts:
            st.warning("No relevant passages retrieved.")
        else:
            st.subheader("Retrieved passages (short preview)")
            for i, c in enumerate(contexts):
                txt = c.get("text", "")
                preview = txt if len(txt) < 500 else txt[:500] + "..."
                st.markdown(f"**{i+1}. {c.get('source','unknown')} — page {c.get('page','?')}**  \n{preview}")

            # Load generation model (may be heavy)
            gen_model_name = st.session_state.get("gen_name", GEN_MODEL_NAME)
            try:
                llm = StudyMateLLM(model_name=gen_model_name, device=DEVICE)
            except Exception as e:
                st.error(f"Failed to initialize generation model: {e}")
                st.stop()

            # Generate
            with st.spinner("Generating answer (LLM)..."):
                try:
                    answer = llm.generate(question, contexts, max_new_tokens=512, temperature=0.0)
                except Exception as e:
                    st.error(f"Generation failed: {e}")
                    answer = ""

            if answer:
                st.subheader("Answer")
                st.write(answer)
            else:
                st.warning("No answer generated.")

            st.markdown("---")
            st.subheader("Full retrieved contexts (for traceability)")
            for i, c in enumerate(contexts):
                st.markdown(f"**{i+1}. Source: {c.get('source','unknown')} — page {c.get('page','?')}**")
                st.write(c.get("text", ""))


# ---------------------------
# Helper: quick index status and cleanup
# ---------------------------
st.sidebar.header("Index & Storage")
if FAISS_INDEX_PATH.exists():
    st.sidebar.success("FAISS index found.")
    size = FAISS_INDEX_PATH.stat().st_size / 1024**2
    st.sidebar.write(f"Index size: {size:.2f} MB")
else:
    st.sidebar.warning("No FAISS index found (build index from uploaded PDFs).")

if st.sidebar.button("List uploaded PDFs"):
    pdfs = list(UPLOAD_DIR.glob("*.pdf"))
    if not pdfs:
        st.sidebar.info("No PDFs uploaded yet.")
    else:
        for p in pdfs:
            st.sidebar.write(f"- {p.name} ({p.stat().st_size / 1024:.1f} KB)")

if st.sidebar.button("Clear uploads and index (DELETE)"):
    try:
        # Danger: delete folder contents
        for p in list(UPLOAD_DIR.glob("*")):
            p.unlink()
        if FAISS_INDEX_PATH.exists():
            FAISS_INDEX_PATH.unlink()
        if META_PATH.exists():
            META_PATH.unlink()
        st.sidebar.success("Cleared uploads and index files.")
    except Exception as e:
        st.sidebar.error(f"Failed to clear: {e}")

st.sidebar.markdown("---")
st.sidebar.write("StudyMate — built with PyMuPDF, SentenceTransformers, FAISS, Transformers, Streamlit.")
