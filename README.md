# DocQuery

**Ask your document. See the proof.**

DocQuery is a local document question-answering web app built with Streamlit and Ollama. It runs 100% locally on a laptop (16 GB RAM) with no paid APIs and no cloud models.

## Features

- **Supported Formats:** PDF (`pdfplumber`), DOCX (`python-docx`), and TXT.
- **Paragraph-Based Chunking:** Splits documents into chunks of up to 300 words while preserving page numbers (PDF) and paragraph numbers.
- **Switchable Retrieval:** Choose between **BM25** (`rank-bm25`) and **Embeddings** (`nomic-embed-text` + `numpy`) to retrieve the top 4 relevant chunks.
- **Grounded Answers & Proof:** `granite4.2:3b` (`temperature=0`) answers strictly from the retrieved chunks and displays page/paragraph citations, expandable source passages, and response time.
- **Strict Fixed Reply:** Empty, unrelated, or unsupported questions return the exact fixed message in a soft amber box with no citations.

## Project Structure

- `app.py` — Streamlit front-end interface
- `rag.py` — Document extraction, chunking, BM25/embedding retrieval, and grounded QA
- `.streamlit/config.toml` — Light theme (off-white background, deep indigo accent, dark readable text)
- `requirements.txt` — Python dependencies

## Exact Run Steps

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Install and start Ollama:**
   Make sure [Ollama](https://ollama.com/) is installed and running (`ollama serve`, or open the Ollama desktop app).

3. **Pull the required local models:**
   ```bash
   ollama pull granite4.2:3b
   ollama pull nomic-embed-text
   ```

4. **Launch DocQuery:**
   ```bash
   streamlit run app.py
   ```

5. Open the local URL shown in your terminal (usually `http://localhost:8501`), upload a PDF, DOCX, or TXT file from the sidebar, and start asking questions.
