# core/retrieval_chain.py
# Queries ChromaDB and generates answers using OpenAI
# Uses modern LCEL syntax — no deprecated chains

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import Chroma
from typing import Optional


def create_retrieval_chain(
    vector_store: Chroma,
    api_key: str,
    temperature: float = 0.3,
    k: int = 12,
    filter_dict: Optional[dict] = None
):
    """
    Creates a retrieval chain that:
    1. Converts question to vector
    2. Finds k most relevant chunks from ChromaDB
    3. Optionally filters by metadata
    4. Sends chunks + question to OpenAI
    5. Returns the answer

    Args:
        vector_store: Chroma vector store
        api_key     : OpenAI API key
        temperature : response creativity (default 0.3)
        k           : number of chunks to retrieve (default 4)
        filter_dict : optional metadata filter e.g. {"category": "HR"}

    Returns:
        Tuple of (chain, retriever)
    """

    prompt_template = PromptTemplate.from_template("""
You are a helpful knowledge base assistant.

Use the provided context to answer the user's question.

If the question asks about multiple documents, compare and summarize information from all relevant sources.

Always reference the information found in the context.

Context:
{context}

Question:
{question}

Answer:
""")

    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=temperature,
        openai_api_key=api_key,
        max_tokens=800
    )

    # Retriever with optional metadata filter
    search_kwargs = {"k": k}
    if filter_dict:
        search_kwargs["filter"] = filter_dict

    retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 10,
        "fetch_k": 30,
        "lambda_mult": 0.5
    }
)


    def format_docs(docs):
        formatted = []
        for doc in docs:
            source = doc.metadata.get("filename", "unknown")
            formatted.append(f"[Source: {source}]\n{doc.page_content}")
        return "\n\n".join(formatted)

    # LCEL chain
    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return chain, retriever


def ask_question(chain_tuple, question: str) -> dict:
    """
    Asks a question using the retrieval chain.

    Args:
        chain_tuple: (chain, retriever) tuple
        question   : user's question

    Returns:
        dict with 'answer' and 'source_chunks'
    """
    chain, retriever = chain_tuple

    answer = chain.invoke(question)
    source_chunks = retriever.invoke(question)

    print("QUESTION:", question)
    print("RETRIEVED CHUNKS:", len(source_chunks))
    for d in source_chunks:
        print(d.page_content[:200])
    
    return {
        "answer": answer,
        "source_chunks": source_chunks
    }