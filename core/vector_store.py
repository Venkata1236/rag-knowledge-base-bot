# core/vector_store.py
# ChromaDB setup — persistent vector storage with metadata filtering
# Concept: ChromaDB replaces FAISS — adds persistence + metadata

import chromadb
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from typing import List, Optional


# Default path where ChromaDB saves data on disk
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "knowledge_base"


def get_chroma_client(path: str = CHROMA_PATH) -> chromadb.PersistentClient:
    """
    Creates a persistent ChromaDB client.
    Data is saved to disk at the given path.
    Survives app restarts — data is always there.

    Args:
        path: folder path to store ChromaDB data

    Returns:
        ChromaDB PersistentClient
    """
    client = chromadb.PersistentClient(path=path)
    return client


def create_vector_store(
    chunks: List[Document],
    embeddings: OpenAIEmbeddings,
    path: str = CHROMA_PATH,
    collection_name: str = COLLECTION_NAME
) -> Chroma:
    """
    Creates a ChromaDB vector store from document chunks.
    Saves to disk automatically — persistent.

    Args:
        chunks         : list of Document chunks with metadata
        embeddings     : OpenAI embeddings model
        path           : ChromaDB storage path
        collection_name: name of the collection

    Returns:
        Chroma vector store
    """
    print(f"⏳ Creating ChromaDB vector store with {len(chunks)} chunks...")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=path,
        collection_name=collection_name
    )

    print(f"✅ ChromaDB vector store created and saved to '{path}/'")
    return vector_store


def load_vector_store(
    embeddings: OpenAIEmbeddings,
    path: str = CHROMA_PATH,
    collection_name: str = COLLECTION_NAME
) -> Chroma:
    """
    Loads an existing ChromaDB vector store from disk.
    Use this to load previously ingested documents.

    Args:
        embeddings     : same embeddings model used to create it
        path           : ChromaDB storage path
        collection_name: name of the collection

    Returns:
        Chroma vector store
    """
    vector_store = Chroma(
        persist_directory=path,
        embedding_function=embeddings,
        collection_name=collection_name
    )

    print(f"✅ ChromaDB vector store loaded from '{path}/'")
    return vector_store


def vector_store_exists(path: str = CHROMA_PATH) -> bool:
    """
    Checks if a ChromaDB vector store already exists on disk.
    Used to avoid re-ingesting documents on every run.

    Args:
        path: ChromaDB storage path

    Returns:
        True if exists, False if not
    """
    import os
    return os.path.exists(path) and len(os.listdir(path)) > 0


def search_with_filter(
    vector_store: Chroma,
    query: str,
    k: int = 4,
    filter_dict: Optional[dict] = None
) -> List[Document]:
    """
    Searches ChromaDB with optional metadata filtering.
    This is the KEY advantage of ChromaDB over FAISS.

    Args:
        vector_store: Chroma vector store
        query       : user's question
        k           : number of results to return
        filter_dict : metadata filter e.g. {"category": "HR"}

    Returns:
        List of most relevant Document chunks
    """
    if filter_dict:
        results = vector_store.similarity_search(
            query,
            k=k,
            filter=filter_dict   # ← metadata filter!
        )
        print(f"✅ Found {len(results)} chunks with filter: {filter_dict}")
    else:
        results = vector_store.similarity_search(query, k=k)
        print(f"✅ Found {len(results)} chunks (no filter)")

    return results