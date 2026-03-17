# core/loader.py
# Loads PDF, CSV, TXT, and DOCX files into LangChain Documents
# Concept: Multi-format document loading with metadata

import os
import csv
import io
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tempfile


def load_pdf(file_bytes: bytes, filename: str) -> List[Document]:
    """
    Loads a PDF file from bytes.
    Returns one Document per page with metadata.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()
        # Add filename to metadata
        for doc in documents:
            doc.metadata["filename"] = filename
            doc.metadata["file_type"] = "pdf"
            doc.metadata["category"] = "General"
        return documents
    finally:
        os.unlink(tmp_path)


def load_csv(file_bytes: bytes, filename: str) -> List[Document]:
    """
    Loads a CSV file from bytes.
    Each row becomes one Document.
    Expected columns: question, answer, category, department, topic
    Falls back to combining all columns if structure is different.
    """
    documents = []
    content = file_bytes.decode("utf-8")
    reader = csv.DictReader(io.StringIO(content))

    for i, row in enumerate(reader):
        # If CSV has question/answer columns
        if "question" in row and "answer" in row:
            text = f"Q: {row['question']}\nA: {row['answer']}"
            metadata = {
                "filename": filename,
                "file_type": "csv",
                "category": row.get("category", "General"),
                "department": row.get("department", "All"),
                "topic": row.get("topic", "general"),
                "row": i
            }
        else:
            # Generic CSV — combine all columns
            text = " | ".join([f"{k}: {v}" for k, v in row.items()])
            metadata = {
                "filename": filename,
                "file_type": "csv",
                "category": "General",
                "row": i
            }

        documents.append(Document(page_content=text, metadata=metadata))

    return documents


def load_txt(file_bytes: bytes, filename: str) -> List[Document]:
    """
    Loads a plain text file from bytes.
    Returns as a single Document with metadata.
    """
    content = file_bytes.decode("utf-8")
    document = Document(
        page_content=content,
        metadata={
            "filename": filename,
            "file_type": "txt",
            "category": "General"
        }
    )
    return [document]


def load_docx(file_bytes: bytes, filename: str) -> List[Document]:
    """
    Loads a DOCX file from bytes.
    Returns one Document per paragraph with metadata.
    """
    from docx import Document as DocxDocument

    with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        doc = DocxDocument(tmp_path)
        full_text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
        document = Document(
            page_content=full_text,
            metadata={
                "filename": filename,
                "file_type": "docx",
                "category": "General"
            }
        )
        return [document]
    finally:
        os.unlink(tmp_path)


def load_file(file_bytes: bytes, filename: str) -> List[Document]:
    """
    Auto-detects file type and loads accordingly.
    Supports: PDF, CSV, TXT, DOCX

    Args:
        file_bytes: raw bytes of the file
        filename  : name of the file (used to detect type)

    Returns:
        List of Document objects with metadata
    """
    ext = filename.lower().split(".")[-1]

    if ext == "pdf":
        docs = load_pdf(file_bytes, filename)
    elif ext == "csv":
        docs = load_csv(file_bytes, filename)
    elif ext == "txt":
        docs = load_txt(file_bytes, filename)
    elif ext == "docx":
        docs = load_docx(file_bytes, filename)
    else:
        raise ValueError(f"Unsupported file type: .{ext}. Supported: PDF, CSV, TXT, DOCX")

    print(f"✅ Loaded {len(docs)} documents from {filename}")
    return docs