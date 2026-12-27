"""
rag.py — Document processing, retrieval (BM25 / Embeddings), and grounded QA for DocQuery.
Runs fully locally using pdfplumber, python-docx, rank-bm25, numpy, and Ollama.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import docx
import numpy as np
import ollama
import pdfplumber
from rank_bm25 import BM25Okapi

# Local Ollama models
LLM_MODEL = "granite4.2:3b"
EMBED_MODEL = "nomic-embed-text"

# Chunking & retrieval settings
TARGET_MIN_WORDS = 120
MAX_WORDS_PER_CHUNK = 150
TOP_K = 4
EMBED_CACHE_DIR = Path(".cache/embeddings")
EMBED_CACHE_VERSION = "v2_prefixed"

# Exact fixed reply enforced in code when a question cannot be answered from the document
FIXED_REPLY = "Sorry, I can only answer questions based on the uploaded document."

# Common English stopwords filtered out during BM25 tokenization
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves",
}


@dataclass
class DocumentChunk:
    """A paragraph-based chunk of ~120-150 words with citation metadata."""

    chunk_id: int
    text: str
    page: int | None  # 1-indexed for PDF; None for DOCX/TXT
    para_start: int
    para_end: int

    @property
    def citation_label(self) -> str:
        """Format a short citation label like 'Page 12, Para 3' or 'Para 3-4'."""
        para_part = (
            f"Para {self.para_start}"
            if self.para_start == self.para_end
            else f"Para {self.para_start}-{self.para_end}"
        )
        if self.page is not None:
            return f"Page {self.page}, {para_part}"
        return para_part


@dataclass
class DocumentIndex:
    """Holds extracted chunks, BM25 index, and precomputed embeddings."""

    file_hash: str
    filename: str
    page_count: int | None
    chunks: list[DocumentChunk]
    bm25: BM25Okapi | None
    embeddings: np.ndarray | None = field(default=None)


@dataclass
class QAResult:
    """Structured result returned to the Streamlit UI."""

    answer: str
    citations: list[DocumentChunk]
    is_fixed_reply: bool
    retrieval_time: float
    generation_time: float
    response_time: float
    used_retrieved_fallback: bool = False


def compute_file_hash(file_bytes: bytes) -> str:
    """Return a stable SHA-256 hex digest for the uploaded file bytes."""
    return hashlib.sha256(file_bytes).hexdigest()


def _tokenize_bm25(text: str) -> list[str]:
    """Lowercase word tokenizer that removes common English stopwords for BM25."""
    tokens = re.findall(r"\b\w+\b", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def _split_paragraphs(raw_text: str) -> list[str]:
    """Split text into non-empty paragraphs."""
    blocks = re.split(r"\n\s*\n", raw_text.strip())
    paragraphs = [re.sub(r"\s+", " ", b).strip() for b in blocks if b.strip()]
    if len(paragraphs) <= 1 and "\n" in raw_text.strip():
        lines = [re.sub(r"\s+", " ", line).strip() for line in raw_text.splitlines()]
        paragraphs = [line for line in lines if line]
    return paragraphs


def _pack_paragraphs_into_chunks(
    paragraphs: list[tuple[int | None, int, str]],
    min_words: int = TARGET_MIN_WORDS,
    max_words: int = MAX_WORDS_PER_CHUNK,
) -> list[DocumentChunk]:
    """
    Group consecutive paragraphs into chunks of 120-150 words at paragraph boundaries.
    Never merges paragraphs across different PDF pages so each chunk has one exact page number.
    If a single paragraph exceeds `max_words`, splits it into word slices keeping its paragraph number.
    """
    chunks: list[DocumentChunk] = []
    buf_texts: list[str] = []
    buf_words = 0
    buf_page: int | None = None
    buf_para_start: int | None = None
    buf_para_end: int | None = None

    def flush_buffer() -> None:
        nonlocal buf_texts, buf_words, buf_page, buf_para_start, buf_para_end
        if buf_texts and buf_para_start is not None and buf_para_end is not None:
            chunks.append(
                DocumentChunk(
                    chunk_id=len(chunks) + 1,
                    text="\n\n".join(buf_texts),
                    page=buf_page,
                    para_start=buf_para_start,
                    para_end=buf_para_end,
                )
            )
        buf_texts = []
        buf_words = 0
        buf_page = None
        buf_para_start = None
        buf_para_end = None

    for page_num, para_num, text in paragraphs:
        words = text.split()
        if not words:
            continue

        # If a single paragraph exceeds max_words, flush any buffer and split by words
        if len(words) > max_words:
            flush_buffer()
            for start in range(0, len(words), max_words):
                part = " ".join(words[start : start + max_words])
                chunks.append(
                    DocumentChunk(
                        chunk_id=len(chunks) + 1,
                        text=part,
                        page=page_num,
                        para_start=para_num,
                        para_end=para_num,
                    )
                )
            continue

        # Flush if page changes, or if we reached min_words and adding this paragraph exceeds max_words,
        # or if adding this paragraph would exceed max_words
        if buf_texts and (
            buf_page != page_num
            or buf_words >= min_words
            or buf_words + len(words) > max_words
        ):
            flush_buffer()

        if not buf_texts:
            buf_page = page_num
            buf_para_start = para_num
        buf_para_end = para_num
        buf_texts.append(text)
        buf_words += len(words)

    flush_buffer()
    return chunks


def extract_chunks(file_bytes: bytes, filename: str) -> tuple[list[DocumentChunk], int | None]:
    """
    Extract text from PDF, DOCX, or TXT and return (chunks, page_count).
    Raises ValueError if the file has no readable text or unsupported extension.
    """
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    tagged_paragraphs: list[tuple[int | None, int, str]] = []
    page_count: int | None = None

    if ext == "pdf":
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            page_count = len(pdf.pages)
            for page_idx, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text() or ""
                for para_idx, para in enumerate(_split_paragraphs(page_text), start=1):
                    tagged_paragraphs.append((page_idx, para_idx, para))

    elif ext == "docx":
        document = docx.Document(io.BytesIO(file_bytes))
        para_idx = 0
        for para in document.paragraphs:
            cleaned = re.sub(r"\s+", " ", para.text).strip()
            if cleaned:
                para_idx += 1
                tagged_paragraphs.append((None, para_idx, cleaned))

    elif ext == "txt":
        try:
            raw_text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raw_text = file_bytes.decode("latin-1", errors="ignore")
        for para_idx, para in enumerate(_split_paragraphs(raw_text), start=1):
            tagged_paragraphs.append((None, para_idx, para))

    else:
        raise ValueError("Unsupported file type. Please upload a PDF, DOCX, or TXT file.")

    chunks = _pack_paragraphs_into_chunks(
        tagged_paragraphs,
        min_words=TARGET_MIN_WORDS,
        max_words=MAX_WORDS_PER_CHUNK,
    )
    if not chunks:
        raise ValueError("This file contains no readable text.")

    return chunks, page_count


def _embedding_cache_path(file_hash: str) -> Path:
    """Return the disk cache path keyed by file hash, chunk settings, and prefix version."""
    safe_model = re.sub(r"[^a-zA-Z0-9_-]", "_", EMBED_MODEL)
    filename = (
        f"{file_hash}_min{TARGET_MIN_WORDS}_max{MAX_WORDS_PER_CHUNK}"
        f"_{safe_model}_{EMBED_CACHE_VERSION}.npy"
    )
    return EMBED_CACHE_DIR / filename


def _load_or_compute_embeddings(file_hash: str, chunks: list[DocumentChunk]) -> np.ndarray:
    """Load cached embeddings from disk if valid, otherwise embed all chunks in batches and save."""
    cache_path = _embedding_cache_path(file_hash)
    if cache_path.exists():
        try:
            cached = np.load(cache_path)
            if isinstance(cached, np.ndarray) and cached.ndim == 2 and cached.shape[0] == len(chunks):
                return cached
        except Exception:
            pass  # Recompute if cache file is corrupt or unreadable

    prefixed_texts = [f"search_document: {c.text}" for c in chunks]
    vectors = _embed_texts(prefixed_texts)
    EMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, vectors)
    return vectors


def build_document_index(
    file_bytes: bytes,
    filename: str,
    file_hash: str | None = None,
) -> DocumentIndex:
    """
    Parse the uploaded document, build the BM25 index, and embed all chunks
    (reusing disk-cached vectors keyed by file hash and chunk settings).
    """
    doc_hash = file_hash or compute_file_hash(file_bytes)
    chunks, page_count = extract_chunks(file_bytes, filename)

    tokenized_corpus = [_tokenize_bm25(chunk.text) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus) if any(tokenized_corpus) else None

    embeddings = _load_or_compute_embeddings(doc_hash, chunks)

    return DocumentIndex(
        file_hash=doc_hash,
        filename=filename,
        page_count=page_count,
        chunks=chunks,
        bm25=bm25,
        embeddings=embeddings,
    )


def _get_model_names() -> list[str]:
    """Return installed Ollama model names, or raise ConnectionError if Ollama is unreachable."""
    try:
        response = ollama.list()
    except Exception as exc:
        raise ConnectionError(
            "Ollama is not running. Start Ollama and try again."
        ) from exc

    models = getattr(response, "models", None)
    if models is None and isinstance(response, dict):
        models = response.get("models", [])

    names: list[str] = []
    for item in models or []:
        name = getattr(item, "model", None)
        if name is None and isinstance(item, dict):
            name = item.get("model") or item.get("name")
        if name:
            names.append(str(name))
    return names


def check_ollama_status(require_embeddings: bool = False) -> tuple[bool, str | None]:
    """
    Check that Ollama is running and required models are installed.
    Returns (is_ready, error_message).
    """
    try:
        installed = _get_model_names()
    except ConnectionError as exc:
        return False, str(exc)

    def has_model(target: str) -> bool:
        target_base = target.split(":")[0]
        for name in installed:
            if name == target or name == f"{target}:latest":
                return True
            if ":" not in target and name.split(":")[0] == target_base:
                return True
        return False

    missing: list[str] = []
    if not has_model(LLM_MODEL):
        missing.append(LLM_MODEL)
    if require_embeddings and not has_model(EMBED_MODEL):
        missing.append(EMBED_MODEL)

    if missing:
        pulls = " and ".join(f"`ollama pull {m}`" for m in missing)
        return False, f"Missing Ollama model(s): {', '.join(missing)}. Run {pulls} first."

    return True, None


def _embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Compute L2-normalized embeddings for a list of texts using nomic-embed-text."""
    all_vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        try:
            response = ollama.embed(model=EMBED_MODEL, input=batch)
        except ollama.ResponseError as exc:
            raise RuntimeError(
                f"Embedding model '{EMBED_MODEL}' is missing or failed: {exc}"
            ) from exc
        except Exception as exc:
            raise ConnectionError(
                "Could not connect to Ollama while generating embeddings."
            ) from exc

        vectors = getattr(response, "embeddings", None)
        if vectors is None and isinstance(response, dict):
            vectors = response.get("embeddings", [])
        all_vectors.extend(vectors)

    matrix = np.array(all_vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def retrieve_chunks(
    query: str,
    index: DocumentIndex,
    method: str = "bm25",
    top_k: int = TOP_K,
) -> list[DocumentChunk]:
    """
    Retrieve up to `top_k` most relevant chunks using 'bm25' or 'embeddings'.
    """
    k = min(top_k, len(index.chunks))
    if k == 0:
        return []

    if method.lower() == "embeddings":
        if index.embeddings is None:
            index.embeddings = _load_or_compute_embeddings(index.file_hash, index.chunks)
        query_vec = _embed_texts([f"search_query: {query}"])[0]
        scores = index.embeddings @ query_vec
        top_indices = np.argsort(scores)[::-1][:k]
        return [index.chunks[int(i)] for i in top_indices]

    # Default: BM25 with stopword removal
    if index.bm25 is None:
        return []
    query_tokens = _tokenize_bm25(query)
    if not query_tokens:
        return []
    scores = index.bm25.get_scores(query_tokens)
    if float(np.max(scores)) <= 0.0:
        return []
    top_indices = np.argsort(scores)[::-1][:k]
    return [index.chunks[int(i)] for i in top_indices if scores[int(i)] > 0.0]


def _is_invalid_question(question: str) -> bool:
    """Return True for empty, whitespace-only, or pure-punctuation/nonsense questions."""
    stripped = question.strip()
    if not stripped:
        return True
    if not re.search(r"[A-Za-z0-9]", stripped):
        return True
    return False


def _parse_model_json(raw_content: str) -> dict[str, Any] | None:
    """Parse JSON returned by the LLM, tolerating markdown code fences if present."""
    text = raw_content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
        return None


def _extract_used_chunk_ids(raw_used: Any, max_chunks: int) -> list[int]:
    """Parse used_chunks whether the model returns ints, strings, 'Chunk 1', or a single value."""
    if raw_used is None:
        return []
    items = raw_used if isinstance(raw_used, list) else [raw_used]
    valid_ids: list[int] = []
    seen: set[int] = set()
    for item in items:
        for num_str in re.findall(r"\d+", str(item)):
            idx = int(num_str)
            if 1 <= idx <= max_chunks and idx not in seen:
                seen.add(idx)
                valid_ids.append(idx)
    return valid_ids


def answer_question(
    question: str,
    index: DocumentIndex,
    method: str = "bm25",
) -> QAResult:
    """
    Answer a user question strictly from the top K retrieved chunks.
    Enforces FIXED_REPLY when the question is invalid or unsupported, and raises
    RuntimeError if the model returns an unreadable/truncated response.
    """
    total_start = time.perf_counter()

    # 1. Reject empty or nonsense questions immediately without calling the model
    if _is_invalid_question(question):
        elapsed = time.perf_counter() - total_start
        return QAResult(
            answer=FIXED_REPLY,
            citations=[],
            is_fixed_reply=True,
            retrieval_time=0.0,
            generation_time=0.0,
            response_time=elapsed,
        )

    # 2. Retrieve top K chunks and measure retrieval time
    retrieval_start = time.perf_counter()
    retrieved = retrieve_chunks(question, index, method=method, top_k=TOP_K)
    retrieval_time = time.perf_counter() - retrieval_start

    if not retrieved:
        return QAResult(
            answer=FIXED_REPLY,
            citations=[],
            is_fixed_reply=True,
            retrieval_time=retrieval_time,
            generation_time=0.0,
            response_time=time.perf_counter() - total_start,
        )

    # 3. Build grounded prompt with numbered chunks
    context_blocks = []
    for i, chunk in enumerate(retrieved, start=1):
        context_blocks.append(f"[Chunk {i} | {chunk.citation_label}]\n{chunk.text}")
    context_text = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a strict document question-answering assistant. "
        "Answer the user's question ONLY using facts explicitly stated in the provided chunks. "
        "Do NOT use outside knowledge, do NOT guess, and do NOT extrapolate. "
        "If the question is unrelated, nonsensical, or the answer is not explicitly in the chunks, "
        "you MUST set supported to false.\n\n"
        "Respond ONLY with valid JSON in this exact schema:\n"
        '{"supported": true or false, "answer": "concise answer from chunks", "used_chunks": [1, 2]}\n'
        "Rules:\n"
        "- If supported is false, set answer to \"\" and used_chunks to [].\n"
        "- If supported is true, used_chunks must list the 1-based chunk numbers you actually used."
    )

    user_prompt = f"Document Chunks:\n{context_text}\n\nQuestion: {question.strip()}"

    # 4. Call Ollama chat and measure answer generation time
    gen_start = time.perf_counter()
    try:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            format="json",
            think=False,
            keep_alive="30m",
            options={"temperature": 0, "num_predict": 800},
        )
    except ollama.ResponseError as exc:
        raise RuntimeError(f"Model '{LLM_MODEL}' is missing or failed: {exc}") from exc
    except Exception as exc:
        raise ConnectionError("Ollama is not running or connection was lost.") from exc
    generation_time = time.perf_counter() - gen_start

    raw_content = getattr(getattr(response, "message", None), "content", None)
    if raw_content is None and isinstance(response, dict):
        raw_content = response.get("message", {}).get("content", "")

    parsed = _parse_model_json(raw_content or "")
    total_time = time.perf_counter() - total_start

    # Unreadable or truncated model reply -> raise error so UI shows an error, not FIXED_REPLY
    if not parsed:
        raise RuntimeError("The model returned an unreadable response. Please try again.")

    # Model explicitly determined the answer is not in the document -> FIXED_REPLY
    if not parsed.get("supported"):
        return QAResult(
            answer=FIXED_REPLY,
            citations=[],
            is_fixed_reply=True,
            retrieval_time=retrieval_time,
            generation_time=generation_time,
            response_time=total_time,
        )

    answer_text = str(parsed.get("answer", "")).strip()
    if not answer_text:
        raise RuntimeError("The model returned an empty answer. Please try again.")

    if FIXED_REPLY.lower() in answer_text.lower():
        return QAResult(
            answer=FIXED_REPLY,
            citations=[],
            is_fixed_reply=True,
            retrieval_time=retrieval_time,
            generation_time=generation_time,
            response_time=total_time,
        )

    valid_ids = _extract_used_chunk_ids(parsed.get("used_chunks"), len(retrieved))
    if valid_ids:
        citations = [retrieved[i - 1] for i in valid_ids]
        used_fallback = False
    else:
        # Supported answer with no valid chunk IDs: show it with all retrieved passages
        citations = retrieved
        used_fallback = True

    return QAResult(
        answer=answer_text,
        citations=citations,
        is_fixed_reply=False,
        retrieval_time=retrieval_time,
        generation_time=generation_time,
        response_time=total_time,
        used_retrieved_fallback=used_fallback,
    )
