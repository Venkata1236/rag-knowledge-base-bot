# 🧠 Knowledge Base Bot

> Upload PDF, CSV, TXT, or DOCX — stored in ChromaDB — query with metadata filters

![Python](https://img.shields.io/badge/Python-3.11-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.3.7-green)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--3.5--turbo-orange)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5.3-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-1.41.1-red)

---

## 📌 What Is This?

A persistent knowledge base bot that stores company documents in ChromaDB on disk. Upload once, query forever. Supports PDF, CSV, TXT, and DOCX with metadata filtering by category.

---

## 🗺️ Simple Flow

```
Upload documents (PDF/CSV/TXT/DOCX)
              ↓
loader.py     → detect file type → extract text
              ↓
ingestor.py   → chunk → embed → store in ChromaDB on disk
              ↓
chroma_db/    → saved permanently (survives restarts)
              ↓
You ask a question
              ↓
Filter by category (HR/Tech/Finance/General)
              ↓
ChromaDB finds most relevant chunks
              ↓
OpenAI generates answer from context only
```

---

## 🏗️ Detailed Architecture

```
User
 ├── streamlit_app.py   → Web UI (upload + filter + chat)
 └── app.py             → Terminal interface (menu-driven)
          │
          ▼
      core/
      ├── loader.py          → PDF/CSV/TXT/DOCX → Documents with metadata
      ├── ingestor.py        → Chunk + embed + store in ChromaDB
      ├── embeddings.py      → OpenAI ada-002 embeddings
      ├── vector_store.py    → ChromaDB persistent storage + metadata filter
      └── retrieval_chain.py → LCEL chain → retrieve + generate answer
          │
          ▼
      chroma_db/             → Saved to disk (persistent!)
          │
          ▼
      OpenAI API → gpt-3.5-turbo

.env              → API key
requirements.txt  → all libraries
```

---

## 📁 Project Structure

```
knowledge_base_bot/
├── app.py                   ← Terminal version (menu-driven)
├── streamlit_app.py         ← Web UI (deploy this)
├── core/
│   ├── __init__.py
│   ├── loader.py            ← Load PDF/CSV/TXT/DOCX
│   ├── embeddings.py        ← OpenAI embeddings model
│   ├── vector_store.py      ← ChromaDB setup + metadata filter
│   ├── ingestor.py          ← Chunk + embed + store
│   └── retrieval_chain.py   ← Query + answer with filter
├── chroma_db/               ← Auto-created (never push to GitHub!)
├── .env                     ← API key (never push!)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🧠 Key Concepts

| Concept | What It Does |
|---|---|
| **ChromaDB** | Vector database with persistent disk storage + metadata filtering |
| **PersistentClient** | Saves ChromaDB to disk — survives app restarts |
| **Metadata Filtering** | Search only in HR / Tech / Finance documents |
| **Multi-format Loader** | Auto-detects PDF/CSV/TXT/DOCX and loads accordingly |
| **Ingest Once** | Documents embedded and stored once — no re-embedding needed |
| **add_documents()** | Append new documents to existing ChromaDB without losing old data |

---

## 🔑 ChromaDB vs FAISS

| Feature | FAISS (Project 3) | ChromaDB (Project 4) |
|---|---|---|
| Storage | RAM only | Disk (persistent) |
| Survives restart | ❌ No | ✅ Yes |
| Metadata filtering | ❌ No | ✅ Yes |
| Add new documents | ❌ No | ✅ Yes |
| Best for | Quick prototypes | Production apps |

---

## ⚙️ Local Setup

**Step 1 — Clone the repo:**
```bash
git clone https://github.com/YOUR_USERNAME/knowledge-base-bot.git
cd knowledge_base_bot
```

**Step 2 — Install dependencies:**
```bash
pip install -r requirements.txt
```

**Step 3 — Add your OpenAI API key in `.env`:**
```
OPENAI_API_KEY=sk-your-actual-key-here
```

**Step 4 — Run:**

Streamlit UI:
```bash
python -m streamlit run streamlit_app.py
```

Terminal version:
```bash
python app.py
```

---

## 💬 How To Use

**Streamlit UI:**
1. Go to **Upload Documents** tab
2. Upload PDF/CSV/TXT/DOCX files
3. Click **Ingest Documents**
4. Go to **Ask Questions** tab
5. Select category filter in sidebar (optional)
6. Start chatting!

**Terminal:**
1. Choose `[1]` to add documents
2. Choose `[2]` to ask questions
3. Choose `[3]` to ask with category filter

---

## 📦 Tech Stack

- **ChromaDB** — Persistent vector database with metadata filtering
- **LangChain** — LCEL chain, document loaders, text splitters
- **OpenAI** — GPT-3.5-turbo + text-embedding-ada-002
- **Streamlit** — Web UI with two tabs
- **pypdf** — PDF text extraction
- **pandas** — CSV processing
- **python-docx** — DOCX processing
- **python-dotenv** — API key management

---

## 👤 Author

**Venkata Reddy Bommavaram**
- 📧 bommavaramvenkat2003@gmail.com
- 💼 [LinkedIn](https://linkedin.com/in/venkatareddy1203)
- 🐙 [GitHub](https://github.com/venkata1236)