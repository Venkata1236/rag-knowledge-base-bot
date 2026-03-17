# core/ingestor.py
# Loads documents into ChromaDB with metadata
# Concept: Ingestion pipeline — chunk + embed + store

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from typing import List
from core.vector_store import create_vector_store, load_vector_store, vector_store_exists


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Document]:
    """
    Splits documents into smaller chunks.
    Preserves metadata from original documents.

    Args:
        documents    : list of Document objects
        chunk_size   : max characters per chunk
        chunk_overlap: shared characters between chunks

    Returns:
        List of smaller Document chunks with metadata preserved
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    print(f"✅ Split {len(documents)} documents into {len(chunks)} chunks")
    return chunks


def ingest_documents(
    documents: List[Document],
    embeddings: OpenAIEmbeddings,
    path: str = "./chroma_db",
    collection_name: str = "knowledge_base"
):
    """
    Full ingestion pipeline:
    1. Chunk documents
    2. Embed chunks
    3. Store in ChromaDB

    If ChromaDB already exists, loads existing store
    and adds new documents to it.

    Args:
        documents      : list of Document objects with metadata
        embeddings     : OpenAI embeddings model
        path           : ChromaDB storage path
        collection_name: ChromaDB collection name

    Returns:
        Chroma vector store
    """
    chunks = chunk_documents(documents)

    if vector_store_exists(path):
        print(f"📂 ChromaDB exists at '{path}/' — adding new documents...")
        vector_store = load_vector_store(embeddings, path, collection_name)
        vector_store.add_documents(chunks)
        print(f"✅ Added {len(chunks)} new chunks to existing ChromaDB")
    else:
        print(f"🆕 Creating new ChromaDB at '{path}/'...")
        vector_store = create_vector_store(chunks, embeddings, path, collection_name)

    return vector_store


def get_ingestion_stats(
    documents: List[Document],
    chunks: List[Document]
) -> dict:
    """
    Returns stats about the ingestion for display.

    Args:
        documents: original documents before chunking
        chunks   : chunks after splitting

    Returns:
        dict with stats
    """
    sizes = [len(c.page_content) for c in chunks]
    categories = list(set([
        c.metadata.get("category", "Unknown")
        for c in chunks
    ]))
    file_types = list(set([
        c.metadata.get("file_type", "unknown")
        for c in chunks
    ]))

    return {
        "total_documents": len(documents),
        "total_chunks": len(chunks),
        "avg_chunk_size": int(sum(sizes) / len(sizes)) if sizes else 0,
        "categories_found": categories,
        "file_types": file_types
    }