"""AI Job Market Assistant (planned, Phase 6)."""

from frontend.components import ui

ui.planned(
    "AI Job Market Assistant", "Phase 6 (RAG)",
    "Ask questions about the job market in plain English and get answers grounded in the actual postings.",
    ["Hybrid retrieval: semantic (FAISS) + keyword (BM25) search, fused, with optional cross-encoder reranking",
     "Query rewriting and multi-query retrieval; conversational follow-ups",
     "Numbers come only from SQL; the LLM explains them and never calculates or invents statistics",
     "Every answer shows citations, the supporting postings, a chart where useful, and a confidence indicator",
     "Says so explicitly when the data cannot answer a question"],
    "the retrieval indexes (Phase 5, already built and usable on the Research & Evidence page) and the "
    "analytics API. Needs an LLM API key, or runs in a local template mode without one.")
