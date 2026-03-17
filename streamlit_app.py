# streamlit_app.py
# Knowledge Base Bot — Streamlit Web UI
# Upload PDF/CSV/TXT/DOCX → stored in ChromaDB → ask questions with metadata filtering

import os
import streamlit as st
from dotenv import load_dotenv

from core.loader import load_file
from core.embeddings import get_embeddings
from core.ingestor import ingest_documents, chunk_documents, get_ingestion_stats
from core.vector_store import load_vector_store, vector_store_exists
from core.retrieval_chain import create_retrieval_chain, ask_question

# ── Load API key ──────────────────────────────────────────────
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY") or st.secrets.get("OPENAI_API_KEY", "")

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "knowledge_base"

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Knowledge Base Bot",
    page_icon="🧠",
    layout="centered"
)

# ── Header ────────────────────────────────────────────────────
st.title("🧠 Knowledge Base Bot")
st.caption("Upload PDF, CSV, TXT, or DOCX — stored in ChromaDB — query with metadata filters")
st.divider()

# ── Session state init ────────────────────────────────────────
if "chain_tuple" not in st.session_state:
    st.session_state.chain_tuple = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "active_filter" not in st.session_state:
    st.session_state.active_filter = None


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    # Category filter
    st.subheader("🔍 Filter by Category")
    filter_option = st.selectbox(
        "Search in:",
        ["All categories", "HR", "Tech", "Finance", "General"],
    )

    if filter_option == "All categories":
        st.session_state.active_filter = None
    else:
        st.session_state.active_filter = {"category": filter_option}

    if st.session_state.active_filter:
        st.info(f"Filtering: {st.session_state.active_filter}")

    st.divider()

    # Load chain button
    if vector_store_exists(CHROMA_PATH):
        st.success("✅ Knowledge base found on disk")
        if st.button("🔄 Load Knowledge Base", use_container_width=True):
            with st.spinner("Loading ChromaDB..."):
                embeddings = get_embeddings(api_key)
                vector_store = load_vector_store(embeddings, CHROMA_PATH, COLLECTION_NAME)
                st.session_state.chain_tuple = create_retrieval_chain(
                    vector_store, api_key,
                    filter_dict=st.session_state.active_filter
                )
                st.session_state.chat_history = []
            st.success("✅ Knowledge base loaded!")
    else:
        st.warning("⚠️ No knowledge base yet. Upload documents first.")

    st.divider()

    # Clear chat
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    # Clear knowledge base
    if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
        import shutil
        if os.path.exists(CHROMA_PATH):
            shutil.rmtree(CHROMA_PATH)
        st.session_state.chain_tuple = None
        st.session_state.chat_history = []
        st.rerun()

    st.divider()
    st.metric("Tokens", "gpt-3.5-turbo")
    st.caption("ChromaDB persists to disk — upload once, query forever.")


# ── Main: Two tabs ────────────────────────────────────────────
tab1, tab2 = st.tabs(["📂 Upload Documents", "💬 Ask Questions"])

# ── Tab 1: Upload Documents ───────────────────────────────────
with tab1:
    st.subheader("📂 Add Documents to Knowledge Base")
    st.caption("Uploaded documents are stored in ChromaDB on disk. Upload once, query forever.")

    uploaded_files = st.file_uploader(
        "Choose files (PDF, CSV, TXT, DOCX)",
        type=["pdf", "csv", "txt", "docx"],
        accept_multiple_files=True,
        help="Supports PDF, CSV (with question/answer columns), TXT, and DOCX"
    )

    if uploaded_files:
        if st.button("⚡ Ingest Documents", type="primary", use_container_width=True):
            if not api_key:
                st.error("❌ API key not found. Check your .env file.")
                st.stop()

            progress = st.progress(0, text="⏳ Starting ingestion...")
            status_box = st.empty()
            all_documents = []

            for i, uploaded_file in enumerate(uploaded_files):
                status_box.info(f"📄 Loading: {uploaded_file.name}")
                file_bytes = uploaded_file.read()
                try:
                    documents = load_file(file_bytes, uploaded_file.name)
                    all_documents.extend(documents)
                    pct = int(((i + 1) / len(uploaded_files)) * 40)
                    progress.progress(pct, text=f"✅ Loaded {uploaded_file.name}")
                except ValueError as e:
                    st.error(f"❌ {e}")
                    continue

            if all_documents:
                status_box.info("✂️ Chunking documents...")
                progress.progress(50, text="✂️ Chunking...")
                chunks = chunk_documents(all_documents)
                stats = get_ingestion_stats(all_documents, chunks)

                status_box.info("🔢 Embedding and storing in ChromaDB...")
                progress.progress(70, text="🔢 Embedding...")
                embeddings = get_embeddings(api_key)
                vector_store = ingest_documents(
                    all_documents, embeddings, CHROMA_PATH, COLLECTION_NAME
                )

                status_box.info("🔗 Building retrieval chain...")
                progress.progress(90, text="🔗 Building chain...")
                st.session_state.chain_tuple = create_retrieval_chain(
                    vector_store, api_key,
                    filter_dict=st.session_state.active_filter
                )

                progress.progress(100, text="✅ Done!")
                status_box.success(f"✅ Ingestion complete!")

                # Show stats
                col1, col2, col3 = st.columns(3)
                col1.metric("Documents", stats["total_documents"])
                col2.metric("Chunks", stats["total_chunks"])
                col3.metric("Avg Chunk", f"{stats['avg_chunk_size']} chars")

                if stats["categories_found"]:
                    st.info(f"📁 Categories found: {', '.join(stats['categories_found'])}")
                st.info(f"📄 File types: {', '.join(stats['file_types'])}")


# ── Tab 2: Ask Questions ──────────────────────────────────────
with tab2:
    st.subheader("💬 Ask Questions")

    if not st.session_state.chain_tuple:
        if vector_store_exists(CHROMA_PATH):
            st.info("💡 Knowledge base found! Click **Load Knowledge Base** in the sidebar to start chatting.")
        else:
            st.info("👆 Upload documents first in the **Upload Documents** tab.")
    else:
        if st.session_state.active_filter:
            st.caption(f"🔍 Searching in: **{st.session_state.active_filter}**")
        else:
            st.caption("🔍 Searching across all documents")

        # Display chat history
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg["role"] == "assistant" and "sources" in msg:
                    with st.expander("📚 Source chunks used"):
                        for src in msg["sources"]:
                            filename = src.metadata.get("filename", "unknown")
                            category = src.metadata.get("category", "unknown")
                            file_type = src.metadata.get("file_type", "unknown")
                            st.write(f"📄 **{filename}** [{category}] [{file_type}]")
                            st.caption(src.page_content[:200] + "...")

        # Chat input
        question = st.chat_input("Ask anything about your documents...")

        if question:
            with st.chat_message("user"):
                st.write(question)
            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("assistant"):
                with st.spinner("🤔 Thinking..."):
                    try:
                        # Rebuild chain with current filter if changed
                        chain, retriever = st.session_state.chain_tuple
                        result = ask_question(st.session_state.chain_tuple, question)
                        answer = result["answer"]
                        sources = result["source_chunks"]

                        st.write(answer)

                        with st.expander("📚 Source chunks used"):
                            for src in sources:
                                filename = src.metadata.get("filename", "unknown")
                                category = src.metadata.get("category", "unknown")
                                file_type = src.metadata.get("file_type", "unknown")
                                st.write(f"📄 **{filename}** [{category}] [{file_type}]")
                                st.caption(src.page_content[:200] + "...")

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources
                        })

                    except Exception as e:
                        st.error(f"❌ Error: {e}")