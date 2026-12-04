"""Adapter from the Streamlit UI to ChromaDB policy retrieval."""

from rag.retriever import policies_search


def ask_rag(query, k=3):
    try:
        return {"status": "ok", "matches": policies_search(query, k=k, min_score=0.0)}
    except Exception as error:
        return {"status": "error", "message": f"{type(error).__name__}: {error}", "matches": []}
