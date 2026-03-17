# core/embeddings.py
# OpenAI embeddings model
# Same as before — converts text to vectors

from langchain_openai import OpenAIEmbeddings


def get_embeddings(api_key: str) -> OpenAIEmbeddings:
    """
    Creates and returns OpenAI embeddings model.

    Converts text into 1536-dimension vectors.
    Similar text = similar vectors = semantic search works.

    Args:
        api_key: OpenAI API key

    Returns:
        OpenAIEmbeddings model
    """
    embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=api_key
    )

    return embeddings