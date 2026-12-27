"""
app.py — Streamlit front end for DocQuery (Light 2-Screen Workspace).
Run with: streamlit run app.py
"""

from __future__ import annotations

import html
import json
import re

import streamlit as st
import streamlit.components.v1 as components

from rag import (
    FIXED_REPLY,
    LLM_MODEL,
    answer_question,
    build_document_index,
    check_ollama_status,
    compute_file_hash,
)

# Page configuration
st.set_page_config(
    page_title="DocQuery",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Blue rounded-square logo with white document + magnifying glass SVG
LOGO_HTML = """
<div class="dq-logo">
  <div class="dq-logo-badge">
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <path d="M6 3.5H14L18.5 8V19.5C18.5 20.05 18.05 20.5 17.5 20.5H6C5.45 20.5 5 20.05 5 19.5V4.5C5 3.95 5.45 3.5 6 3.5Z" stroke="#FFFFFF" stroke-width="1.9" stroke-linejoin="round"/>
      <path d="M13.5 3.5V8.5H18.5" stroke="#FFFFFF" stroke-width="1.9" stroke-linejoin="round"/>
      <circle cx="11" cy="13.8" r="2.7" stroke="#FFFFFF" stroke-width="1.8"/>
      <path d="M13 15.8L15.2 18" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round"/>
    </svg>
  </div>
  <span class="dq-logo-text">DocQuery</span>
</div>
"""

AMBER_ICON_SVG = """
<svg width="18" height="18" viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true" style="flex-shrink:0;">
  <circle cx="10" cy="10" r="8.5" stroke="#B45309" stroke-width="1.6"/>
  <path d="M10 6V10.5" stroke="#B45309" stroke-width="1.8" stroke-linecap="round"/>
  <circle cx="10" cy="13.5" r="1" fill="#B45309"/>
</svg>
"""

BASE_CSS = """
<style>
.stApp {
    background-color: #F4F5F8;
    color: #10131F;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
}

.block-container {
    padding-top: 1.25rem;
    padding-bottom: 2rem;
    max-width: 1280px;
}

/* Logo */
.dq-logo {
    display: inline-flex;
    align-items: center;
    gap: 10px;
}
.dq-logo-badge {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background-color: #2B44D9;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 12px rgba(43, 68, 217, 0.24);
    flex-shrink: 0;
}
.dq-logo-text {
    font-size: 1.25rem;
    font-weight: 700;
    color: #10131F;
    letter-spacing: -0.02em;
}

/* Screen 1 Top Bar */
.dq-topbar {
    background-color: #FFFFFF;
    border: 1px solid #E3E5EC;
    border-radius: 16px;
    padding: 12px 20px;
    margin-bottom: 28px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    box-shadow: 0 4px 16px rgba(16, 19, 31, 0.04);
}
.dq-device-status {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 0.88rem;
    font-weight: 600;
    color: #4A5065;
    background-color: #F4F5F8;
    border: 1px solid #E3E5EC;
    padding: 6px 12px;
    border-radius: 999px;
}
.dq-green-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background-color: #16A34A;
    display: inline-block;
}

/* Screen 1 Left Column */
.dq-hero-heading {
    font-size: 2.55rem;
    font-weight: 800;
    line-height: 1.16;
    color: #10131F;
    letter-spacing: -0.03em;
    margin: 6px 0 14px 0;
}
.dq-hl-yellow {
    background-color: #FFE98F;
    color: #10131F;
    padding: 2px 8px;
    border-radius: 8px;
    display: inline-block;
}
.dq-hero-desc {
    font-size: 1.02rem;
    color: #4A5065;
    line-height: 1.6;
    margin-bottom: 18px;
}
.dq-trust-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 14px;
}
.dq-trust-pill {
    background-color: #FFFFFF;
    border: 1px solid #E3E5EC;
    color: #4A5065;
    font-size: 0.82rem;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 999px;
}

/* Dashed blue upload box */
[data-testid="stFileUploaderDropzone"] {
    background-color: #EEF1FF;
    border: 2px dashed #2B44D9;
    border-radius: 16px;
    padding: 18px;
}

/* Screen 1 Right Column: Sample Page Card */
.dq-sample-card {
    background-color: #FFFFFF;
    border: 1px solid #E3E5EC;
    border-radius: 20px;
    padding: 22px 24px;
    box-shadow: 0 10px 28px rgba(16, 19, 31, 0.06);
}
.dq-sample-label {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #4A5065;
    margin-bottom: 12px;
}
.dq-sample-passage {
    font-size: 0.95rem;
    color: #10131F;
    line-height: 1.65;
    margin-bottom: 16px;
}
.dq-sample-answer-box {
    background-color: #EEF1FF;
    border: 1px solid #D9DEFA;
    border-radius: 14px;
    padding: 14px 16px;
}
.dq-sample-answer-title {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #2B44D9;
    margin-bottom: 4px;
}
.dq-sample-answer-text {
    font-size: 0.94rem;
    color: #10131F;
    line-height: 1.5;
    margin-bottom: 8px;
}
.dq-sample-proof {
    font-size: 0.80rem;
    font-weight: 600;
    color: #2B44D9;
}

/* Screen 2 Sidebar (Light Blue) */
section[data-testid="stSidebar"] {
    background-color: #EEF1FF;
    border-right: 1px solid #D9DEFA;
}
.dq-sidebar-doc-card {
    background-color: #FFFFFF;
    border: 1px solid #D9DEFA;
    border-radius: 14px;
    padding: 14px;
    margin: 14px 0;
    box-shadow: 0 2px 8px rgba(43, 68, 217, 0.06);
}
.dq-doc-filename {
    font-size: 0.90rem;
    font-weight: 700;
    color: #10131F;
    word-break: break-word;
    margin-bottom: 10px;
}
.dq-doc-stats {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
}
.dq-doc-stat {
    background-color: #F4F5F8;
    border: 1px solid #E3E5EC;
    border-radius: 10px;
    padding: 8px 10px;
}
.dq-doc-stat-label {
    font-size: 0.70rem;
    text-transform: uppercase;
    color: #4A5065;
    font-weight: 600;
}
.dq-doc-stat-val {
    font-size: 1.05rem;
    font-weight: 700;
    color: #10131F;
}
.dq-sidebar-footer {
    margin-top: 14px;
    font-size: 0.82rem;
    font-weight: 600;
    color: #4A5065;
    display: flex;
    align-items: center;
    gap: 7px;
}

/* Screen 2 Chat Bubbles & Cards */
.dq-panel-title {
    font-size: 0.82rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #4A5065;
    margin-bottom: 10px;
}
.dq-user-row {
    display: flex;
    justify-content: flex-end;
    margin: 12px 0 10px 0;
}
.dq-user-bubble {
    background-color: #2B44D9;
    color: #FFFFFF;
    padding: 11px 16px;
    border-radius: 16px 4px 16px 16px;
    max-width: 82%;
    font-size: 0.95rem;
    line-height: 1.5;
    box-shadow: 0 4px 12px rgba(43, 68, 217, 0.22);
    word-wrap: break-word;
}
.dq-answer-card {
    background-color: #FFFFFF;
    border: 1px solid #E3E5EC;
    border-radius: 4px 16px 16px 16px;
    padding: 16px 18px;
    margin: 6px 0 8px 0;
    box-shadow: 0 4px 14px rgba(16, 19, 31, 0.05);
}
.dq-answer-text {
    color: #10131F;
    font-size: 0.96rem;
    line-height: 1.6;
    word-wrap: break-word;
}
.dq-time-text {
    font-size: 0.78rem;
    color: #4A5065;
    margin-top: 8px;
}

/* Yellow citation buttons */
div[data-testid="stButton"] button.dq-cite-btn,
.dq-cite-btn-wrap .stButton > button {
    background-color: #FFE98F !important;
    color: #10131F !important;
    border: 1px solid #F5D042 !important;
    border-radius: 999px !important;
    font-size: 0.80rem !important;
    font-weight: 700 !important;
    padding: 4px 12px !important;
}
.dq-cite-btn-wrap .stButton > button:hover {
    background-color: #FDE047 !important;
    border-color: #EAB308 !important;
}

/* Fixed reply amber box */
.dq-amber-box {
    background-color: #FEF3C7;
    border: 1px solid #FDE68A;
    border-left: 4px solid #D97706;
    color: #78350F;
    padding: 12px 14px;
    border-radius: 12px;
    font-weight: 500;
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 6px 0 12px 0;
}

/* Screen 2 Right Column: Proof Panel */
.dq-proof-panel {
    background-color: #FFFFFF;
    border: 1px solid #E3E5EC;
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 6px 20px rgba(16, 19, 31, 0.05);
}
.dq-proof-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding-bottom: 10px;
    margin-bottom: 12px;
    border-bottom: 1px solid #E3E5EC;
}
.dq-proof-badge {
    background-color: #EEF1FF;
    color: #2B44D9;
    border: 1px solid #D9DEFA;
    border-radius: 999px;
    padding: 4px 10px;
    font-size: 0.78rem;
    font-weight: 700;
}
.dq-proof-passage {
    font-size: 0.93rem;
    color: #10131F;
    line-height: 1.65;
    word-wrap: break-word;
}
mark.dq-highlight {
    background-color: #FFE98F;
    color: #10131F;
    padding: 2px 4px;
    border-radius: 4px;
}
.dq-proof-empty {
    background-color: #FFFFFF;
    border: 1px dashed #D9DEFA;
    border-radius: 16px;
    padding: 24px 18px;
    text-align: center;
    color: #4A5065;
    font-size: 0.90rem;
}

@media (max-width: 768px) {
    .dq-hero-heading { font-size: 1.9rem; }
    .dq-user-bubble { max-width: 94%; }
}
</style>
"""

HIDE_SIDEBAR_CSS = """
<style>
section[data-testid="stSidebar"] { display: none; }
[data-testid="collapsedControl"] { display: none; }
</style>
"""


def _clean_html(raw: str) -> str:
    """Strip line indentation so Streamlit Markdown never treats HTML as a code block."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def _preserve_linebreaks(escaped_html: str) -> str:
    """Convert newlines to <br> so indented text never triggers Markdown code blocks."""
    return escaped_html.replace("\r\n", "\n").replace("\n", "<br>")


def _init_session_state() -> None:
    """Initialize session state keys on first run."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "doc_indexes" not in st.session_state:
        st.session_state.doc_indexes = {}
    if "active_file_hash" not in st.session_state:
        st.session_state.active_file_hash = None
    if "doc_error" not in st.session_state:
        st.session_state.doc_error = None
    if "selected_proof" not in st.session_state:
        st.session_state.selected_proof = None


def _highlight_best_sentence(passage: str, answer: str) -> str:
    """
    Find the sentence in `passage` that best matches `answer` by word overlap,
    escape all text, and wrap the best-matching sentence in <mark class="dq-highlight">.
    """
    sentences = re.split(r"(?<=[.!?])\s+", passage.strip())
    if not sentences:
        return html.escape(passage)

    answer_words = {w for w in re.findall(r"\b\w+\b", answer.lower()) if len(w) >= 3}
    best_idx = 0
    best_score = -1

    for idx, sent in enumerate(sentences):
        sent_words = {w for w in re.findall(r"\b\w+\b", sent.lower()) if len(w) >= 3}
        overlap = len(answer_words & sent_words)
        if overlap > best_score:
            best_score = overlap
            best_idx = idx

    rendered_parts: list[str] = []
    for idx, sent in enumerate(sentences):
        escaped_sent = html.escape(sent)
        if idx == best_idx and best_score > 0:
            rendered_parts.append(f'<mark class="dq-highlight">{escaped_sent}</mark>')
        else:
            rendered_parts.append(escaped_sent)

    return " ".join(rendered_parts)


def _render_copy_button(text: str, key: str) -> None:
    """Render an offline copy-to-clipboard button."""
    safe_json = json.dumps(text)
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", key)
    components.html(
        f"""
        <div style="margin:0;padding:0;font-family:'Segoe UI',system-ui,sans-serif;">
          <button id="btn_{safe_id}" onclick="copyText_{safe_id}()"
            style="background:#EEF1FF;border:1px solid #D9DEFA;color:#2B44D9;
                   border-radius:8px;padding:4px 10px;font-size:12px;font-weight:600;
                   cursor:pointer;">
            Copy
          </button>
        </div>
        <script>
          function copyText_{safe_id}() {{
            const text = {safe_json};
            const btn = document.getElementById("btn_{safe_id}");
            if (navigator.clipboard && navigator.clipboard.writeText) {{
              navigator.clipboard.writeText(text).then(() => {{
                btn.innerText = "Copied!";
                setTimeout(() => btn.innerText = "Copy", 1500);
              }});
            }}
          }}
        </script>
        """,
        height=32,
    )


def _process_uploaded_file(uploaded_file) -> None:
    """Process and cache a newly uploaded file by SHA-256 hash."""
    file_bytes = uploaded_file.getvalue()
    file_hash = compute_file_hash(file_bytes)
    if st.session_state.active_file_hash != file_hash:
        st.session_state.active_file_hash = file_hash
        st.session_state.doc_error = None
        st.session_state.messages = []
        st.session_state.selected_proof = None

    if file_hash not in st.session_state.doc_indexes and st.session_state.doc_error is None:
        with st.spinner("Processing and embedding document..."):
            try:
                st.session_state.doc_indexes[file_hash] = build_document_index(
                    file_bytes, uploaded_file.name, file_hash=file_hash
                )
            except (ValueError, ConnectionError, RuntimeError) as exc:
                st.session_state.doc_error = str(exc)
            except Exception as exc:
                st.session_state.doc_error = f"Could not read file: {exc}"


def _render_screen_1(ollama_ok: bool, ollama_msg: str | None) -> None:
    """Screen 1 (no document uploaded): white top bar + two-column landing page."""
    st.markdown(HIDE_SIDEBAR_CSS, unsafe_allow_html=True)

    # White top bar
    st.markdown(
        _clean_html(f"""
        <div class="dq-topbar">
            {LOGO_HTML}
            <div class="dq-device-status">
                <span class="dq-green-dot"></span>
                <span>On this device · {html.escape(LLM_MODEL)}</span>
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    if not ollama_ok and ollama_msg:
        st.error(ollama_msg)

    if st.session_state.doc_error:
        st.error(st.session_state.doc_error)

    left_col, right_col = st.columns([1.05, 0.95], gap="large")

    with left_col:
        st.markdown(
            _clean_html("""
            <h1 class="dq-hero-heading">
                Ask your document.<br>
                <span class="dq-hl-yellow">See the proof.</span>
            </h1>
            <p class="dq-hero-desc">
                Upload a PDF, DOCX, or TXT file and get grounded answers with exact
                page and paragraph citations—all running locally on your laptop.
            </p>
            """),
            unsafe_allow_html=True,
        )

        uploaded = st.file_uploader(
            "Upload your document (PDF, DOCX, TXT)",
            type=["pdf", "docx", "txt"],
            key="landing_uploader",
        )
        if uploaded is not None:
            _process_uploaded_file(uploaded)
            if st.session_state.doc_error is None:
                st.rerun()

        st.markdown(
            _clean_html("""
            <div class="dq-trust-row">
                <span class="dq-trust-pill">No cloud</span>
                <span class="dq-trust-pill">No paid API</span>
                <span class="dq-trust-pill">Works offline</span>
            </div>
            """),
            unsafe_allow_html=True,
        )

    with right_col:
        st.markdown(
            _clean_html("""
            <div class="dq-sample-card">
                <div class="dq-sample-label">Sample page</div>
                <div class="dq-sample-passage">
                    A database view is a virtual table defined by a stored SQL query.
                    <span class="dq-hl-yellow">Unlike base tables, a standard view does not store rows on disk; instead, the database runs the underlying query each time the view is accessed.</span>
                    Views simplify complex joins and restrict user access to sensitive columns.
                </div>
                <div class="dq-sample-answer-box">
                    <div class="dq-sample-answer-title">Answer</div>
                    <div class="dq-sample-answer-text">
                        A standard database view does not store rows on disk—it runs its underlying SQL query whenever accessed.
                    </div>
                    <div class="dq-sample-proof">Proof: Page 12 · Paragraph 2</div>
                </div>
            </div>
            """),
            unsafe_allow_html=True,
        )


def _render_proof_panel() -> None:
    """Render the right-hand Proof panel with a close (✕) button."""
    proof = st.session_state.selected_proof
    if not proof:
        return

    header_col, close_col = st.columns([4, 1])
    with header_col:
        st.markdown('<div class="dq-panel-title">Proof</div>', unsafe_allow_html=True)
    with close_col:
        if st.button("✕", key="close_proof_btn", help="Close proof panel"):
            st.session_state.selected_proof = None
            st.rerun()

    chunk = proof["chunk"]
    answer_text = proof["answer"]

    page_badge = f"Page {chunk.page}" if chunk.page is not None else "Document"
    para_badge = (
        f"Paragraph {chunk.para_start}"
        if chunk.para_start == chunk.para_end
        else f"Paragraphs {chunk.para_start}–{chunk.para_end}"
    )
    highlighted_passage = _preserve_linebreaks(_highlight_best_sentence(chunk.text, answer_text))

    st.markdown(
        _clean_html(f"""
        <div class="dq-proof-panel">
            <div class="dq-proof-header">
                <span class="dq-proof-badge">{html.escape(page_badge)}</span>
                <span style="font-size:0.82rem;font-weight:600;color:#4A5065;">{html.escape(para_badge)}</span>
            </div>
            <div class="dq-proof-passage">{highlighted_passage}</div>
        </div>
        """),
        unsafe_allow_html=True,
    )


def _render_screen_2(active_index, ollama_ok: bool, ollama_msg: str | None) -> None:
    """Screen 2 (document uploaded): light blue sidebar + middle chat + right proof panel."""
    with st.sidebar:
        st.markdown(_clean_html(LOGO_HTML), unsafe_allow_html=True)

        pages_display = str(active_index.page_count) if active_index.page_count is not None else "N/A"
        st.markdown(
            _clean_html(f"""
            <div class="dq-sidebar-doc-card">
                <div class="dq-doc-filename">{html.escape(active_index.filename)}</div>
                <div class="dq-doc-stats">
                    <div class="dq-doc-stat">
                        <div class="dq-doc-stat-label">Pages</div>
                        <div class="dq-doc-stat-val">{html.escape(pages_display)}</div>
                    </div>
                    <div class="dq-doc-stat">
                        <div class="dq-doc-stat-label">Chunks</div>
                        <div class="dq-doc-stat-val">{len(active_index.chunks)}</div>
                    </div>
                </div>
            </div>
            """),
            unsafe_allow_html=True,
        )

        st.markdown("**Retrieval method**")
        if hasattr(st, "segmented_control"):
            retrieval_label = st.segmented_control(
                "Retrieval method",
                options=["BM25", "Embeddings"],
                default="BM25",
                label_visibility="collapsed",
            )
            if not retrieval_label:
                retrieval_label = "BM25"
        else:
            retrieval_label = st.radio(
                "Retrieval method",
                options=["BM25", "Embeddings"],
                index=0,
                horizontal=True,
                label_visibility="collapsed",
            )
        retrieval_method = retrieval_label.lower()

        st.write("")
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.selected_proof = None
            st.rerun()

        new_upload = st.file_uploader(
            "Switch document",
            type=["pdf", "docx", "txt"],
            key="sidebar_uploader",
        )
        if new_upload is not None:
            new_hash = compute_file_hash(new_upload.getvalue())
            if new_hash != st.session_state.active_file_hash:
                _process_uploaded_file(new_upload)
                st.rerun()

        st.markdown(
            _clean_html("""
            <div class="dq-sidebar-footer">
                <span class="dq-green-dot"></span>
                <span>Runs on this device</span>
            </div>
            """),
            unsafe_allow_html=True,
        )

    if not ollama_ok and ollama_msg:
        st.error(ollama_msg)

    if st.session_state.selected_proof is not None:
        chat_col, proof_col = st.columns([1.35, 1.0], gap="large")
    else:
        chat_col = st.container()
        proof_col = None

    with chat_col:
        st.markdown('<div class="dq-panel-title">Chat</div>', unsafe_allow_html=True)

        for msg_idx, msg in enumerate(st.session_state.messages):
            if msg["role"] == "user":
                escaped_q = _preserve_linebreaks(html.escape(msg["content"]))
                st.markdown(
                    _clean_html(f"""
                    <div class="dq-user-row">
                        <div class="dq-user-bubble">{escaped_q}</div>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )
            elif msg.get("is_fixed_reply"):
                st.markdown(
                    _clean_html(f"""
                    <div class="dq-amber-box">
                        {AMBER_ICON_SVG}
                        <span>{html.escape(FIXED_REPLY)}</span>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )
            else:
                answer_html = _preserve_linebreaks(html.escape(msg["content"]))
                ret_t = msg.get("retrieval_time", 0.0)
                gen_t = msg.get("generation_time", 0.0)
                st.markdown(
                    _clean_html(f"""
                    <div class="dq-answer-card">
                        <div class="dq-answer-text">{answer_html}</div>
                        <div class="dq-time-text">Retrieval {ret_t:.2f}s · Answer {gen_t:.2f}s</div>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )

                citations = msg.get("citations", [])
                if msg.get("used_retrieved_fallback") and citations:
                    st.caption("Retrieved passages")

                # Yellow citation buttons (toggle proof panel) + Copy button
                btn_cols = st.columns(len(citations) + 1)
                for c_idx, chunk in enumerate(citations):
                    proof_id = f"{msg_idx}_{c_idx}"
                    with btn_cols[c_idx]:
                        st.markdown('<div class="dq-cite-btn-wrap">', unsafe_allow_html=True)
                        if st.button(
                            chunk.citation_label,
                            key=f"cite_{proof_id}",
                        ):
                            current = st.session_state.selected_proof
                            if current is not None and current.get("id") == proof_id:
                                st.session_state.selected_proof = None
                            else:
                                st.session_state.selected_proof = {
                                    "id": proof_id,
                                    "chunk": chunk,
                                    "answer": msg["content"],
                                }
                            st.rerun()
                        st.markdown("</div>", unsafe_allow_html=True)
                with btn_cols[-1]:
                    _render_copy_button(msg["content"], key=f"copy_{msg_idx}")

    if proof_col is not None:
        with proof_col:
            _render_proof_panel()

    # Question input at the bottom
    prompt = st.chat_input("Ask a question about your document...")
    if prompt is not None:
        st.session_state.messages.append({"role": "user", "content": prompt})
        if not ollama_ok:
            st.error(ollama_msg or "Ollama is not ready.")
            return

        with st.spinner("Searching document and generating answer..."):
            try:
                result = answer_question(
                    question=prompt,
                    index=active_index,
                    method=retrieval_method,
                )
            except (ConnectionError, RuntimeError) as exc:
                st.error(str(exc))
                return

        if result.is_fixed_reply:
            st.session_state.selected_proof = None

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "citations": result.citations,
                "is_fixed_reply": result.is_fixed_reply,
                "retrieval_time": result.retrieval_time,
                "generation_time": result.generation_time,
                "used_retrieved_fallback": result.used_retrieved_fallback,
            }
        )
        st.rerun()


def main() -> None:
    _init_session_state()
    st.markdown(BASE_CSS, unsafe_allow_html=True)

    ollama_ok, ollama_msg = check_ollama_status(require_embeddings=True)
    active_hash = st.session_state.active_file_hash
    active_index = st.session_state.doc_indexes.get(active_hash) if active_hash else None

    if active_index is None:
        _render_screen_1(ollama_ok, ollama_msg)
    else:
        _render_screen_2(active_index, ollama_ok, ollama_msg)


if __name__ == "__main__":
    main()
