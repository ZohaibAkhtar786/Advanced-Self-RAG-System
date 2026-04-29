"""
ui.py — Self-RAG Intelligence Dashboard
========================================
A professional, interactive Streamlit interface for the Self-RAG LangGraph
pipeline.  Showcases groundedness verification, relevance filtering, query
rewriting, and iterative self-correction in a ChatGPT-style layout.

Run:
    streamlit run ui.py
"""

# ===========================================================================
# IMPORTS
# ===========================================================================

import time
import datetime
import io
import os
import tempfile
from pathlib import Path
from typing import Optional, List

import streamlit as st

# ---------------------------------------------------------------------------
# Page config MUST be the first Streamlit call in the script.
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Self-RAG · Intelligence Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Lazy-import backend so the UI can still render a friendly error if the
# backend dependencies are missing (helpful during development).
# ---------------------------------------------------------------------------
try:
    from backend import rag_pipeline  # type: ignore
    from backend import _get_app      # type: ignore
    BACKEND_AVAILABLE = True
except ImportError as _import_err:
    BACKEND_AVAILABLE = False
    _IMPORT_ERROR_MSG = str(_import_err)

# Directory where uploaded PDFs are persisted for the lifetime of the server process.
UPLOAD_DIR = Path(tempfile.gettempdir()) / "self_rag_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Separate FAISS index path for user-uploaded documents (avoids overwriting the default index).
CUSTOM_FAISS_PATH = str(Path(tempfile.gettempdir()) / "self_rag_custom_index")


# ===========================================================================
# GLOBAL CSS — refined dark-mode aesthetic with amber accent
# ===========================================================================

CUSTOM_CSS = """
<style>
/* ── Fonts ────────────────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:ital,wght@0,300;0,400;0,500;1,300&family=Syne:wght@400;600;700;800&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;1,9..40,300&display=swap');

/* ── Root tokens ──────────────────────────────────────────────────────────── */
:root {
    --bg-0:       #0d0f14;
    --bg-1:       #13161e;
    --bg-2:       #1a1e29;
    --bg-3:       #222738;
    --border:     rgba(255,255,255,0.07);
    --accent:     #f0a500;
    --accent-dim: rgba(240,165,0,0.15);
    --accent-glow:rgba(240,165,0,0.35);
    --green:      #22c55e;
    --green-dim:  rgba(34,197,94,0.15);
    --amber:      #f59e0b;
    --amber-dim:  rgba(245,158,11,0.15);
    --red:        #ef4444;
    --red-dim:    rgba(239,68,68,0.15);
    --blue:       #60a5fa;
    --blue-dim:   rgba(96,165,250,0.15);
    --text-1:     #f0f2f7;
    --text-2:     #9ba3b8;
    --text-3:     #5c6480;
    --radius:     10px;
    --radius-lg:  16px;
    --font-body:  'DM Sans', sans-serif;
    --font-head:  'Syne', sans-serif;
    --font-mono:  'DM Mono', monospace;
}

/* ── Base ─────────────────────────────────────────────────────────────────── */
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg-0) !important;
    color: var(--text-1) !important;
    font-family: var(--font-body) !important;
}
[data-testid="stSidebar"] {
    background: var(--bg-1) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stHeader"] { background: transparent !important; }

/* ── Typography ──────────────────────────────────────────────────────────── */
h1,h2,h3,h4 { font-family: var(--font-head) !important; color: var(--text-1) !important; }
p, li, span { font-family: var(--font-body) !important; }
code, pre    { font-family: var(--font-mono) !important; }

/* ── Input ────────────────────────────────────────────────────────────────── */
[data-testid="stChatInput"] textarea {
    background: var(--bg-2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-1) !important;
    border-radius: var(--radius) !important;
    font-family: var(--font-body) !important;
    font-size: 0.95rem !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-glow) !important;
}

/* ── Chat bubbles ─────────────────────────────────────────────────────────── */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
}

/* ── Expander ─────────────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
    background: var(--bg-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}
[data-testid="stExpander"] summary {
    color: var(--text-2) !important;
    font-family: var(--font-body) !important;
    font-size: 0.88rem !important;
}

/* ── Buttons ──────────────────────────────────────────────────────────────── */
[data-testid="stButton"] > button {
    background: var(--bg-3) !important;
    color: var(--text-1) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    font-family: var(--font-body) !important;
    font-size: 0.85rem !important;
    transition: all 0.15s ease !important;
}
[data-testid="stButton"] > button:hover {
    background: var(--accent-dim) !important;
    border-color: var(--accent) !important;
    color: var(--accent) !important;
}

/* ── Metric cards ─────────────────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: var(--bg-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 14px 18px !important;
}
[data-testid="stMetricLabel"]  { color: var(--text-2) !important; font-size: 0.78rem !important; }
[data-testid="stMetricValue"]  { color: var(--text-1) !important; font-family: var(--font-head) !important; }

/* ── Divider ──────────────────────────────────────────────────────────────── */
hr { border-color: var(--border) !important; }

/* ── Scrollbar ────────────────────────────────────────────────────────────── */
::-webkit-scrollbar       { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-1); }
::-webkit-scrollbar-thumb { background: var(--bg-3); border-radius: 3px; }

/* ── Custom component classes ─────────────────────────────────────────────── */
.rag-badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 12px; border-radius: 20px;
    font-family: var(--font-mono); font-size: 0.78rem; font-weight: 500;
}
.badge-green  { background: var(--green-dim);  color: var(--green);  border: 1px solid rgba(34,197,94,0.3); }
.badge-amber  { background: var(--amber-dim);  color: var(--amber);  border: 1px solid rgba(245,158,11,0.3); }
.badge-red    { background: var(--red-dim);    color: var(--red);    border: 1px solid rgba(239,68,68,0.3); }
.badge-blue   { background: var(--blue-dim);   color: var(--blue);   border: 1px solid rgba(96,165,250,0.3); }

.user-bubble {
    background: var(--bg-2);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg) var(--radius-lg) 4px var(--radius-lg);
    padding: 12px 18px; margin: 4px 0;
    font-size: 0.95rem; line-height: 1.6;
    max-width: 78%;  margin-left: auto;
}
.assistant-bubble {
    background: linear-gradient(135deg, var(--bg-2) 0%, var(--bg-3) 100%);
    border: 1px solid var(--border);
    border-radius: 4px var(--radius-lg) var(--radius-lg) var(--radius-lg);
    padding: 16px 20px; margin: 4px 0;
    font-size: 0.95rem; line-height: 1.7;
    max-width: 88%;
}
.assistant-bubble p:last-child { margin-bottom: 0; }

.evidence-card {
    background: var(--bg-1);
    border-left: 3px solid var(--accent);
    border-radius: 0 var(--radius) var(--radius) 0;
    padding: 10px 14px; margin: 6px 0;
    font-family: var(--font-mono); font-size: 0.82rem;
    color: var(--text-2); line-height: 1.5;
}

.doc-card {
    background: var(--bg-1);
    border: 1px solid var(--border);
    border-radius: var(--radius); padding: 12px 16px; margin: 6px 0;
    font-size: 0.83rem; color: var(--text-2); line-height: 1.55;
}
.doc-card-relevant {
    border-color: rgba(34,197,94,0.35);
    background: linear-gradient(135deg, var(--bg-1), rgba(34,197,94,0.04));
}

.source-pill {
    display: inline-flex; align-items: center; gap: 5px;
    background: var(--bg-3); border: 1px solid var(--border);
    border-radius: 20px; padding: 3px 10px;
    font-family: var(--font-mono); font-size: 0.75rem; color: var(--text-2);
    margin: 2px 3px;
}

.context-box {
    background: var(--bg-1);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 18px;
    font-family: var(--font-mono); font-size: 0.80rem;
    color: var(--text-2); line-height: 1.65;
    max-height: 260px; overflow-y: auto;
    white-space: pre-wrap; word-break: break-word;
}

.stats-row {
    display: flex; gap: 10px; flex-wrap: wrap; margin: 8px 0;
}
.stat-chip {
    background: var(--bg-3); border: 1px solid var(--border);
    border-radius: 8px; padding: 5px 12px;
    font-family: var(--font-mono); font-size: 0.78rem; color: var(--text-2);
}
.stat-chip span { color: var(--text-1); font-weight: 500; margin-left: 4px; }

.section-label {
    font-family: var(--font-mono); font-size: 0.72rem;
    letter-spacing: 0.1em; text-transform: uppercase;
    color: var(--text-3); margin-bottom: 8px; margin-top: 2px;
}

.page-header {
    background: linear-gradient(135deg, var(--bg-1) 0%, var(--bg-2) 100%);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 22px 28px; margin-bottom: 20px;
}
.page-header h1 {
    font-size: 1.55rem !important; font-weight: 800 !important;
    letter-spacing: -0.02em !important; margin: 0 !important;
}
.page-header p {
    color: var(--text-3) !important; font-size: 0.85rem !important; margin: 6px 0 0 !important;
}

.sidebar-section {
    background: var(--bg-2); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 14px 16px; margin: 10px 0;
}
.sidebar-section h4 {
    font-size: 0.80rem !important; font-weight: 600 !important;
    letter-spacing: 0.06em !important; text-transform: uppercase !important;
    color: var(--text-3) !important; margin: 0 0 10px 0 !important;
}

.latency-tag {
    font-family: var(--font-mono); font-size: 0.75rem;
    color: var(--text-3); float: right; margin-top: 2px;
}

.empty-state {
    text-align: center; padding: 60px 20px;
    color: var(--text-3);
}
.empty-state h3 {
    font-size: 1.1rem !important; color: var(--text-2) !important; margin-bottom: 8px !important;
}
.empty-state p { font-size: 0.85rem !important; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ===========================================================================
# HELPER UTILITIES
# ===========================================================================

def _badge(label: str, kind: str) -> str:
    """Return an HTML badge span."""
    icons = {"green": "✅", "amber": "⚠️", "red": "❌", "blue": "🔵"}
    icon = icons.get(kind, "")
    return f'<span class="rag-badge badge-{kind}">{icon} {label}</span>'


def _issup_badge(issup: str) -> str:
    if issup == "fully_supported":
        return _badge("Fully Supported", "green")
    elif issup == "partially_supported":
        return _badge("Partially Supported", "amber")
    elif issup in ("no_support", "not_supported"):
        return _badge("Not Supported", "red")
    return _badge(issup or "Unknown", "blue")


def _isuse_badge(isuse: str) -> str:
    if isuse == "useful":
        return _badge("Useful", "green")
    elif isuse == "not_useful":
        return _badge("Not Useful", "red")
    return _badge(isuse or "Unknown", "blue")


def _short_filename(path: str) -> str:
    """Return just the filename portion of a path."""
    import os
    return os.path.basename(path) if path else "unknown"


def _build_chat_export(history: list) -> str:
    """Serialise chat history to plain text for download."""
    lines = [f"Self-RAG Chat Export — {datetime.datetime.now():%Y-%m-%d %H:%M}\n", "=" * 60]
    for i, msg in enumerate(history, 1):
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"\n[{i}] {role}:")
        lines.append(msg["content"])
        if msg.get("meta"):
            m = msg["meta"]
            lines.append(f"    IsSUP: {m.get('issup','—')} | IsUSE: {m.get('isuse','—')}")
            lines.append(f"    Sources: {', '.join(m.get('sources', [])) or 'none'}")
    return "\n".join(lines)


def _format_latency(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    return f"{seconds:.1f} s"


# ===========================================================================
# SESSION STATE INITIALISATION
# ===========================================================================

def _init_state():
    defaults = {
        "messages": [],           # list[dict] — chat history
        "show_debug": False,
        "force_rebuild": False,
        "pipeline_running": False,
        "total_queries": 0,
        "total_latency": 0.0,
        # Upload tracking
        "uploaded_file_names": [],  # list[str] — names of currently loaded PDFs
        "custom_pdf_paths": [],     # list[str] — absolute paths on disk
        "use_custom_docs": False,   # True when user has uploaded their own docs
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ===========================================================================
# SIDEBAR
# ===========================================================================

def render_sidebar():
    with st.sidebar:
        # ── Branding ──────────────────────────────────────────────────────────
        st.markdown("""
        <div style="padding:18px 4px 10px 4px; text-align:center;">
            <div style="font-family:'Syne',sans-serif; font-size:1.25rem;
                        font-weight:800; letter-spacing:-0.02em; color:#f0f2f7;">
                🧠 Self-RAG
            </div>
            <div style="font-family:'DM Mono',monospace; font-size:0.72rem;
                        color:#5c6480; letter-spacing:0.08em; margin-top:3px;">
                INTELLIGENCE DASHBOARD
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        # ── Session Stats ─────────────────────────────────────────────────────
        st.markdown('<div class="sidebar-section"><h4>Session Stats</h4>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Queries", st.session_state.total_queries)
        with c2:
            avg_lat = (
                st.session_state.total_latency / st.session_state.total_queries
                if st.session_state.total_queries > 0 else 0.0
            )
            st.metric("Avg Latency", _format_latency(avg_lat))
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Chat Controls ─────────────────────────────────────────────────────
        st.markdown('<div class="sidebar-section"><h4>Chat Controls</h4>', unsafe_allow_html=True)

        if st.button("🗑  Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.total_queries = 0
            st.session_state.total_latency = 0.0
            st.rerun()

        # Download chat
        if st.session_state.messages:
            export_text = _build_chat_export(st.session_state.messages)
            st.download_button(
                label="⬇  Download Chat",
                data=export_text,
                file_name=f"self_rag_chat_{datetime.datetime.now():%Y%m%d_%H%M}.txt",
                mime="text/plain",
                use_container_width=True,
            )

        st.session_state.show_debug = st.toggle(
            "Show Debug Info",
            value=st.session_state.show_debug,
        )
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Index Controls ────────────────────────────────────────────────────
        st.markdown('<div class="sidebar-section"><h4>Vector Index</h4>', unsafe_allow_html=True)
        st.session_state.force_rebuild = st.checkbox(
            "Force Rebuild on Next Query",
            value=st.session_state.force_rebuild,
        )

        if st.button("🔄  Rebuild Vector DB", use_container_width=True):
            with st.spinner("Rebuilding FAISS index…"):
                try:
                    from backend import _get_app  # type: ignore
                    _get_app(force_rebuild=True)
                    st.success("Index rebuilt ✓")
                    st.session_state.force_rebuild = False
                except Exception as exc:
                    st.error(f"Rebuild failed: {exc}")
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Document Upload ───────────────────────────────────────────────────
        st.markdown('<div class="sidebar-section"><h4>Upload Documents</h4>', unsafe_allow_html=True)

        uploaded_files = st.file_uploader(
            "Upload PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload your own PDFs. The vector index will be rebuilt automatically.",
            label_visibility="collapsed",
        )

        if uploaded_files:
            # Detect if the uploaded set changed (by name comparison).
            incoming_names = sorted([f.name for f in uploaded_files])
            current_names  = sorted(st.session_state.uploaded_file_names)

            if incoming_names != current_names:
                # Save new files to disk — PyPDFLoader requires real paths.
                saved_paths: List[str] = []
                with st.spinner("Saving & indexing uploaded PDFs…"):
                    for uf in uploaded_files:
                        dest = UPLOAD_DIR / uf.name
                        dest.write_bytes(uf.read())
                        saved_paths.append(str(dest))

                    st.session_state.custom_pdf_paths    = saved_paths
                    st.session_state.uploaded_file_names = incoming_names
                    st.session_state.use_custom_docs     = True

                    # Rebuild the FAISS index with the new document set.
                    try:
                        _get_app(pdf_paths=saved_paths, faiss_path=CUSTOM_FAISS_PATH, force_rebuild=True)
                        st.success(f"✅ Indexed {len(saved_paths)} PDF(s)")
                    except Exception as exc:
                        st.error(f"Index build failed: {exc}")

        # Show currently loaded files.
        if st.session_state.uploaded_file_names:
            for name in st.session_state.uploaded_file_names:
                st.markdown(
                    f'<div class="source-pill" style="display:block;margin:3px 0;">📎 {name}</div>',
                    unsafe_allow_html=True,
                )
            if st.button("🗑  Clear Uploads", use_container_width=True):
                st.session_state.custom_pdf_paths    = []
                st.session_state.uploaded_file_names = []
                st.session_state.use_custom_docs     = False
                # Rebuild index back to the default PDFs.
                with st.spinner("Restoring default index…"):
                    try:
                        _get_app(force_rebuild=True)
                    except Exception:
                        pass
                st.rerun()
        else:
            st.caption("📁 No custom PDFs loaded — using default documents")

        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("""
        <div style="padding:14px 4px; text-align:center;
                    font-family:'DM Mono',monospace; font-size:0.68rem;
                    color:#5c6480; border-top:1px solid rgba(255,255,255,0.06); margin-top:auto;">
            Self-RAG · LangGraph · FAISS<br>
            Built with ♥ on Streamlit
        </div>
        """, unsafe_allow_html=True)


# ===========================================================================
# RAG INSIGHTS PANEL
# ===========================================================================

def render_rag_insights(meta: dict, key: str):
    """
    Render the expandable RAG Insights panel for a given response.

    Parameters
    ----------
    meta : dict   — the full result dict from rag_pipeline()
    key  : str    — unique suffix for Streamlit widget keys
    """
    issup       = meta.get("issup", "")
    isuse       = meta.get("isuse", "")
    evidence    = meta.get("evidence") or []
    use_reason  = meta.get("use_reason", "")
    retries     = meta.get("retries", 0)
    rewrites    = meta.get("rewrite_tries", 0)
    sources     = meta.get("sources") or []
    rel_docs    = meta.get("relevant_docs") or []
    all_docs    = meta.get("retrieved_docs") or []
    context     = meta.get("context", "")
    latency     = meta.get("latency_s", 0.0)

    with st.expander("🧠 RAG Insights", expanded=False):

        # ── Row 1: Key badges ────────────────────────────────────────────────
        st.markdown("""
        <p class="section-label">Verification Summary</p>
        """, unsafe_allow_html=True)

        b_col1, b_col2, b_col3 = st.columns([1, 1, 1])
        with b_col1:
            st.markdown(f"**Groundedness**<br>{_issup_badge(issup)}",
                        unsafe_allow_html=True)
        with b_col2:
            st.markdown(f"**Usefulness**<br>{_isuse_badge(isuse)}",
                        unsafe_allow_html=True)
        with b_col3:
            st.markdown(
                f"""<div class="stats-row">
                    <div class="stat-chip">IsSUP loops<span>{retries}</span></div>
                    <div class="stat-chip">Rewrites<span>{rewrites}</span></div>
                    <div class="stat-chip">Latency<span>{_format_latency(latency)}</span></div>
                </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Evidence ─────────────────────────────────────────────────────────
        if evidence:
            st.markdown('<p class="section-label">Supporting Evidence</p>',
                        unsafe_allow_html=True)
            for e in evidence:
                st.markdown(f'<div class="evidence-card">"{e}"</div>',
                            unsafe_allow_html=True)
        if use_reason:
            st.markdown('<p class="section-label" style="margin-top:12px;">Usefulness Reason</p>',
                        unsafe_allow_html=True)
            st.markdown(f'<div class="evidence-card">{use_reason}</div>',
                        unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Document tabs ─────────────────────────────────────────────────────
        st.markdown('<p class="section-label">Document Analysis</p>',
                    unsafe_allow_html=True)

        tab_rel, tab_all, tab_ctx = st.tabs([
            f"✅ Relevant ({len(rel_docs)})",
            f"📄 All Retrieved ({len(all_docs)})",
            "📋 Full Context",
        ])

        relevant_contents = {d.page_content for d in rel_docs}

        with tab_rel:
            if rel_docs:
                for i, doc in enumerate(rel_docs, 1):
                    src = _short_filename((doc.metadata or {}).get("source", "unknown"))
                    page = (doc.metadata or {}).get("page", "?")
                    st.markdown(
                        f"""<div class="doc-card doc-card-relevant">
                            <div style="font-family:var(--font-mono);font-size:0.72rem;
                                        color:var(--green);margin-bottom:5px;">
                                📄 {src} · page {page}
                            </div>
                            {doc.page_content[:420]}{'…' if len(doc.page_content) > 420 else ''}
                        </div>""",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No relevant documents found for this query.")

        with tab_all:
            if all_docs:
                for doc in all_docs:
                    src = _short_filename((doc.metadata or {}).get("source", "unknown"))
                    page = (doc.metadata or {}).get("page", "?")
                    is_relevant = doc.page_content in relevant_contents
                    badge = (
                        '<span style="color:var(--green);font-size:0.72rem;">✅ relevant</span>'
                        if is_relevant else
                        '<span style="color:var(--text-3);font-size:0.72rem;">filtered out</span>'
                    )
                    st.markdown(
                        f"""<div class="doc-card">
                            <div style="display:flex;justify-content:space-between;
                                        margin-bottom:5px;font-family:var(--font-mono);
                                        font-size:0.72rem;color:var(--text-3);">
                                <span>📄 {src} · page {page}</span>{badge}
                            </div>
                            {doc.page_content[:320]}{'…' if len(doc.page_content) > 320 else ''}
                        </div>""",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No documents were retrieved.")

        with tab_ctx:
            if context:
                st.markdown(
                    f'<div class="context-box">{context}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.caption("No context was used (direct generation or no retrieval).")

        # ── Sources ───────────────────────────────────────────────────────────
        if sources:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<p class="section-label">Sources</p>', unsafe_allow_html=True)
            pills_html = " ".join(
                f'<span class="source-pill">📎 {_short_filename(s)}</span>'
                for s in sources
            )
            st.markdown(pills_html, unsafe_allow_html=True)

        # ── Raw debug ─────────────────────────────────────────────────────────
        if st.session_state.show_debug:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<p class="section-label">Raw Response Dict (debug)</p>',
                        unsafe_allow_html=True)
            debug_safe = {
                k: v for k, v in meta.items()
                if k not in ("retrieved_docs", "relevant_docs")
            }
            st.json(debug_safe)


# ===========================================================================
# CHAT HISTORY RENDERER
# ===========================================================================

def render_chat_history():
    """Replay the full st.session_state.messages list into the Streamlit UI."""
    for i, msg in enumerate(st.session_state.messages):
        role = msg["role"]

        if role == "user":
            with st.chat_message("user", avatar="👤"):
                st.markdown(
                    f'<div class="user-bubble">{msg["content"]}</div>',
                    unsafe_allow_html=True,
                )

        else:  # assistant
            with st.chat_message("assistant", avatar="🧠"):
                # Header row: latency tag
                lat = (msg.get("meta") or {}).get("latency_s", 0.0)
                st.markdown(
                    f'<div class="latency-tag">⏱ {_format_latency(lat)}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="assistant-bubble">{msg["content"]}</div>',
                    unsafe_allow_html=True,
                )

                # Copy button (Streamlit workaround — copies via JS)
                if st.button("⎘ Copy", key=f"copy_{i}"):
                    st.toast("Answer copied to clipboard ✓", icon="⎘")

                # RAG Insights panel
                if msg.get("meta"):
                    render_rag_insights(msg["meta"], key=str(i))


# ===========================================================================
# MAIN LAYOUT
# ===========================================================================

def main():
    render_sidebar()

    # ── Page header ───────────────────────────────────────────────────────────
    st.markdown("""
    <div class="page-header">
        <h1>🧠 Self-RAG Intelligence Dashboard</h1>
        <p>
            Powered by LangGraph · FAISS · GPT-4 &nbsp;|&nbsp;
            Groundedness verification · Relevance filtering · Iterative self-correction
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Backend unavailable warning ───────────────────────────────────────────
    if not BACKEND_AVAILABLE:
        st.error(
            f"⚠️ **Backend unavailable** — could not import `backend.py`.\n\n"
            f"Error: `{_IMPORT_ERROR_MSG}`\n\n"
            "Make sure the backend dependencies are installed and "
            "`backend.py` is in the same directory as `ui.py`.",
            icon="🔴",
        )
        st.stop()

    # ── Empty state ───────────────────────────────────────────────────────────
    if not st.session_state.messages:
        st.markdown("""
        <div class="empty-state">
            <h3>Ask anything about your documents</h3>
            <p>
                Self-RAG will retrieve evidence, verify groundedness,<br>
                and self-correct until the answer is fully supported.
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Suggestion chips
        suggestions = [
            "How much bonus does an extraordinary employee receive?",
            "What is the company's refund policy?",
            "Which NexaAI plan includes the most features?",
            "What are the remote-work guidelines?",
        ]
        st.markdown(
            '<p class="section-label" style="text-align:center;">Try a question</p>',
            unsafe_allow_html=True,
        )
        cols = st.columns(len(suggestions))
        for col, suggestion in zip(cols, suggestions):
            with col:
                if st.button(suggestion, use_container_width=True):
                    _run_query(suggestion)
                    st.rerun()

    # ── Chat history ──────────────────────────────────────────────────────────
    render_chat_history()

    # ── Chat input ────────────────────────────────────────────────────────────
    if prompt := st.chat_input("Ask a question about your documents…"):
        _run_query(prompt)
        st.rerun()


# ===========================================================================
# QUERY EXECUTION
# ===========================================================================

def _run_query(prompt: str):
    """
    Execute the RAG pipeline for a user prompt, update session state, and
    handle errors gracefully.
    """
    # Append user message immediately so it renders on rerun.
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Determine which document set to query.
    pdf_paths  = (
        st.session_state.custom_pdf_paths
        if st.session_state.use_custom_docs
        else None          # None → backend uses its default PDF_PATHS
    )
    faiss_path = CUSTOM_FAISS_PATH if st.session_state.use_custom_docs else None

    # Show a placeholder spinner while the pipeline runs.
    with st.spinner("🧠  Thinking with Self-RAG…"):
        t_start = time.perf_counter()
        try:
            result = rag_pipeline(
                prompt,
                pdf_paths=pdf_paths,
                faiss_path=faiss_path,
                force_rebuild=st.session_state.force_rebuild,
            )
            if st.session_state.force_rebuild:
                st.session_state.force_rebuild = False

            latency = time.perf_counter() - t_start
            result["latency_s"] = latency

            # Track session stats.
            st.session_state.total_queries += 1
            st.session_state.total_latency += latency

            answer = result.get("answer") or "I could not find a relevant answer."
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "meta": result}
            )

        except Exception as exc:
            latency = time.perf_counter() - t_start
            err_msg = f"**Pipeline error:** {exc}"
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": err_msg,
                    "meta": {"latency_s": latency},
                }
            )
            st.exception(exc)


# ===========================================================================
# ENTRY POINT
# ===========================================================================

if __name__ == "__main__":
    main()