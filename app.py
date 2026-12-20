"""Streamlit chat app over the papers in data/. Run with: streamlit run app.py"""
import html
import os
import time

import streamlit as st

import rag

st.set_page_config(
    page_title="Research Paper RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Theme: Black & Subtle Purple, Sleek ---
st.markdown("""
<style>
    :root {
        --bg: #0e0d12;
        --bg-elevated: #15131a;
        --panel: #1b1822;
        --panel-user: #2a2338;
        --border: #2a2732;
        --accent: #8a6fb0;
        --accent-dim: #5c4f78;
        --text: #ece9f2;
        --text-dim: #928da3;
    }

    .stApp { background-color: var(--bg); color: var(--text); }
    section[data-testid="stSidebar"] { background-color: var(--bg-elevated); border-right: 1px solid var(--border); }

    /* Kill default Streamlit top padding for a tighter header */
    .block-container { padding-top: 2rem; max-width: 900px; }

    /* Header */
    .app-header { display: flex; align-items: center; gap: 12px; margin-bottom: 2px; }
    .app-header .badge {
        width: 38px; height: 38px; border-radius: 10px;
        background: linear-gradient(135deg, var(--accent-dim), var(--accent));
        display: flex; align-items: center; justify-content: center;
        font-size: 18px; flex-shrink: 0;
    }
    .app-header h1 { font-size: 1.5rem; font-weight: 600; margin: 0; color: var(--text); letter-spacing: -0.01em; }
    .app-sub { color: var(--text-dim); font-size: 0.85rem; margin: 2px 0 24px 50px; }

    /* Chat message bubbles - custom, replaces st.chat_message visuals */
    .msg-row { display: flex; margin-bottom: 14px; }
    .msg-row.user { justify-content: flex-end; }
    .msg-row.assistant { justify-content: flex-start; }

    .bubble {
        max-width: 78%;
        padding: 12px 16px;
        border-radius: 14px;
        font-size: 0.94rem;
        line-height: 1.5;
        white-space: pre-wrap;
    }
    .bubble.user {
        background: var(--panel-user);
        border: 1px solid var(--accent-dim);
        color: var(--text);
        border-bottom-right-radius: 4px;
    }
    .bubble.assistant {
        background: var(--panel);
        border: 1px solid var(--border);
        color: var(--text);
        border-bottom-left-radius: 4px;
    }

    .meta-row { display: flex; align-items: center; gap: 6px; margin: 4px 2px 12px 2px; }
    .meta-row.user { justify-content: flex-end; }
    .timer-pill {
        display: inline-flex; align-items: center; gap: 4px;
        background: var(--panel);
        border: 1px solid var(--border);
        color: var(--text-dim);
        font-size: 0.72rem;
        padding: 2px 9px;
        border-radius: 100px;
    }

    /* Expander (sources) styling */
    div[data-testid="stExpander"] {
        background-color: var(--panel);
        border: 1px solid var(--border) !important;
        border-radius: 10px;
        margin-bottom: 18px;
    }
    div[data-testid="stExpander"] summary { color: var(--text-dim) !important; font-size: 0.8rem; }

    /* Chat input */
    div[data-testid="stChatInput"] {
        border: none !important;
    }
    div[data-testid="stChatInput"] textarea {
        background-color: var(--panel) !important;
        border: 1px solid var(--border) !important;
        color: var(--text) !important;
        border-radius: 12px !important;
    }
    div[data-testid="stChatInput"] textarea:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 1px var(--accent) !important;
    }
    div[data-testid="stChatInput"] button {
        background-color: var(--accent-dim) !important;
        border-radius: 10px !important;
    }

    /* Buttons */
    .stButton button, .stDownloadButton button {
        background-color: var(--accent-dim) !important;
        color: var(--text) !important;
        border: 1px solid var(--accent) !important;
        border-radius: 8px !important;
        transition: background-color 0.15s ease;
    }
    .stButton button:hover, .stDownloadButton button:hover { background-color: var(--accent) !important; }

    /* File uploader */
    div[data-testid="stFileUploaderDropzone"] {
        background-color: var(--panel) !important;
        border: 1px dashed var(--border) !important;
        border-radius: 10px !important;
    }

    /* Sidebar section headers */
    section[data-testid="stSidebar"] h3 {
        font-size: 0.8rem !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-dim) !important;
        margin-top: 18px;
    }

    .file-pill {
        background-color: var(--panel);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 5px 10px;
        margin-bottom: 5px;
        font-size: 0.82rem;
        color: var(--text-dim);
    }

    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: var(--bg); }
    ::-webkit-scrollbar-thumb { background: var(--accent-dim); border-radius: 4px; }
</style>
""", unsafe_allow_html=True)


def set_index(index):
    st.session_state.index = index
    st.session_state.chat_engine = rag.make_chat_engine(index)


def add_uploads(uploads) -> int:
    """Save, parse and index uploaded PDFs. Returns how many were added."""
    index, done, added = st.session_state.index, rag.load_manifest(), 0
    for upload in uploads:
        name = os.path.basename(upload.name)
        if name in done:
            continue
        path = os.path.join(rag.DATA_DIR, name)
        with open(path, "wb") as f:
            f.write(upload.getbuffer())
        try:
            nodes = rag.parse_pdf(name)
            if not nodes:
                raise ValueError("no readable text found")
            index.insert_nodes(nodes)
        except Exception as e:
            os.remove(path)  # otherwise the next start would fail on the same file
            st.error(f"Could not index {name}: {e}")
            continue
        done.add(name)
        rag.save(index, done)
        added += 1
    if added:
        set_index(index)  # the keyword index must include the new chunks
    return added


if "index" not in st.session_state:
    with st.spinner("Loading index (new papers take about a minute each)..."):
        set_index(rag.load_index())
st.session_state.setdefault("messages", [])

st.markdown(f"""
<div class="app-header">
    <div class="badge">📚</div>
    <h1>Research Paper Assistant</h1>
</div>
<div class="app-sub">Local RAG · Docling + LlamaIndex + Ollama ({rag.LLM_MODEL})</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### System")
    st.markdown(f"**LLM** &nbsp;`{rag.LLM_MODEL}`")
    st.markdown(f"**Embeddings** &nbsp;`{rag.EMBED_MODEL}`")

    st.markdown("### Add a Paper")
    uploads = st.file_uploader(
        "Upload PDF(s)", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed"
    )
    if uploads and st.button("Index uploaded file(s)"):
        with st.spinner("Parsing and embedding..."):
            count = add_uploads(uploads)
        st.success(f"Added {count} file(s).") if count else st.info("Nothing new was added.")

    files = sorted(rag.load_manifest())
    st.markdown(f"### Indexed Papers ({len(files)})")
    for name in files:
        st.markdown(f'<div class="file-pill">{html.escape(name)}</div>', unsafe_allow_html=True)


def render_message(message):
    role = message["role"]
    st.markdown(
        f'<div class="msg-row {role}"><div class="bubble {role}">{html.escape(message["content"])}</div></div>',
        unsafe_allow_html=True,
    )
    if message.get("elapsed") is not None:
        st.markdown(
            f'<div class="meta-row {role}"><span class="timer-pill">⏱ {message["elapsed"]:.1f}s</span></div>',
            unsafe_allow_html=True,
        )
    if message.get("sources"):
        with st.expander("View retrieved sources"):
            for source in message["sources"]:
                st.markdown(source)


for message in st.session_state.messages:
    render_message(message)

if query := st.chat_input("Ask a question about your research papers..."):
    st.session_state.messages.append({"role": "user", "content": query})
    render_message(st.session_state.messages[-1])
    with st.spinner("Thinking..."):
        start = time.perf_counter()
        response = st.session_state.chat_engine.chat(query)
        elapsed = time.perf_counter() - start
    st.session_state.messages.append({
        "role": "assistant",
        "content": str(response),
        "elapsed": elapsed,
        "sources": rag.format_sources(response.source_nodes),
    })
    render_message(st.session_state.messages[-1])
