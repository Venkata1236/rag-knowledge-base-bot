# app.py
# Main entry point — Knowledge Base Bot
# Concepts: ChromaDB, Persistent Storage, Metadata Filtering

import os
from dotenv import load_dotenv

from core.loader import load_file
from core.embeddings import get_embeddings
from core.ingestor import ingest_documents, chunk_documents, get_ingestion_stats
from core.vector_store import load_vector_store, vector_store_exists
from core.retrieval_chain import create_retrieval_chain, ask_question

# ── Load API key ──────────────────────────────────────────────
load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    print("❌ ERROR: Please set your OPENAI_API_KEY in the .env file.")
    exit(1)

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "knowledge_base"


def show_menu():
    print("\n" + "=" * 60)
    print("         🧠 KNOWLEDGE BASE BOT")
    print("    ChromaDB + LangChain + OpenAI RAG")
    print("=" * 60)
    print("\nWhat do you want to do?")
    print("  [1] Add documents to knowledge base")
    print("  [2] Ask questions")
    print("  [3] Ask with category filter")
    print("  [4] Exit")


def add_documents():
    """Load documents into ChromaDB."""
    file_path = input("\n📂 Enter file path (PDF/CSV/TXT/DOCX): ").strip()
    file_path = file_path.strip('"').strip("'")

    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return

    filename = os.path.basename(file_path)

    with open(file_path, "rb") as f:
        file_bytes = f.read()

    print(f"\n⏳ Loading {filename}...")
    documents = load_file(file_bytes, filename)

    print("⏳ Ingesting into ChromaDB...")
    embeddings = get_embeddings(API_KEY)
    chunks = chunk_documents(documents)
    stats = get_ingestion_stats(documents, chunks)

    ingest_documents(documents, embeddings, CHROMA_PATH, COLLECTION_NAME)

    print(f"\n✅ Ingestion complete!")
    print(f"   Documents : {stats['total_documents']}")
    print(f"   Chunks    : {stats['total_chunks']}")
    print(f"   Avg size  : {stats['avg_chunk_size']} chars")
    print(f"   Categories: {stats['categories_found']}")
    print(f"   File types: {stats['file_types']}")


def chat_mode(filter_dict=None):
    """Chat with the knowledge base."""
    if not vector_store_exists(CHROMA_PATH):
        print("❌ No knowledge base found. Add documents first (option 1).")
        return

    embeddings = get_embeddings(API_KEY)
    vector_store = load_vector_store(embeddings, CHROMA_PATH, COLLECTION_NAME)
    chain_tuple = create_retrieval_chain(
        vector_store, API_KEY, filter_dict=filter_dict
    )

    if filter_dict:
        print(f"\n🔍 Filtering by: {filter_dict}")

    print("\n💬 Ask questions! Type 'quit' to go back.\n")
    print("-" * 60)

    while True:
        question = input("You: ").strip()

        if not question:
            continue
        if question.lower() == "quit":
            break

        print("\n🤔 Thinking...")
        result = ask_question(chain_tuple, question)

        print(f"\n🤖 Answer:\n{result['answer']}")
        print(f"\n📚 Sources: {len(result['source_chunks'])} chunks used")
        for i, chunk in enumerate(result['source_chunks'], 1):
            filename = chunk.metadata.get("filename", "unknown")
            category = chunk.metadata.get("category", "unknown")
            print(f"   Chunk {i} → {filename} [{category}]")
        print()


def filter_chat():
    """Chat with a category filter."""
    print("\nAvailable categories: HR, Tech, Finance, General")
    category = input("Enter category to filter by: ").strip()
    if category:
        chat_mode(filter_dict={"category": category})
    else:
        print("❌ No category entered.")


def main():
    while True:
        show_menu()
        choice = input("\nEnter choice (1-4): ").strip()

        if choice == "1":
            add_documents()
        elif choice == "2":
            chat_mode()
        elif choice == "3":
            filter_chat()
        elif choice == "4":
            print("\n👋 Bye!")
            break
        else:
            print("❌ Invalid choice.")


if __name__ == "__main__":
    main()