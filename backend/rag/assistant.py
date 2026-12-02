"""The job-market assistant: question -> facts + evidence -> grounded answer.

Pipeline
  1. parse          entities, dataset and intent (rule-based, see query_processor)
  2. analyse        SQL facts for the intent (see analysis)
  3. retrieve       multi-query hybrid retrieval (FAISS + BM25, RRF) + cross-encoder rerank
  4. answer         LLM answer verified against the facts, or the template answer
  5. assess         confidence level with its reasons; insufficient-evidence detection
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict
from typing import Any

from backend.config import get_settings
from backend.rag import analysis as an
from backend.rag import answer_generator as ag
from backend.rag.citations import verify
from backend.rag.hybrid_search import Candidate, retrieve
from backend.rag.llm import LLMUnavailable, clean, get_provider, provider_info
from backend.rag.query_processor import ParsedQuery, parse, retrieval_queries
from backend.vector_store import service

logger = logging.getLogger(__name__)

# Bracketed tags that are not fact/passage citations, e.g. "[limitations]".
STRAY_TAG = re.compile(r"\s?\[(?![FP]\d+\])[A-Za-z][A-Za-z ]{2,30}\]")
RELEVANCE_STRONG = 0.5  # cross-encoder probability
SEMANTIC_STRONG = 0.45  # cosine, used when the reranker is off


def _relevance(c: Candidate) -> float | None:
    return c.rerank if c.rerank is not None else c.semantic


def assess(pq: ParsedQuery, a: an.Analysis, evidence: list[Candidate]) -> tuple[str, list[str]]:
    reasons: list[str] = []
    top = max((_relevance(c) or 0.0 for c in evidence), default=0.0)
    strong = RELEVANCE_STRONG if any(c.rerank is not None for c in evidence) else SEMANTIC_STRONG
    if pq.role_unresolved:
        return "insufficient", ["The role asked about is not in the data."]
    if not pq.in_scope:
        return "insufficient", ["The question does not mention any role, skill or job-market topic covered by "
                                "the job-posting data."]
    if not a.found_data and top < strong:
        return "insufficient", ["No statistics matched the question and no strongly relevant postings were found."]
    if not a.found_data:
        return "low", ["No statistics matched the question; the answer relies on retrieved postings only."]
    level = "high"
    if pq.source != an.REAL:
        level = "medium"
        reasons.append("Based on the synthetic original dataset.")
    if a.base_postings is not None and a.base_postings < an.MIN_RELIABLE_POSTINGS:
        level = "medium"
        reasons.append(f"Small sample ({a.base_postings:,} postings).")
    if pq.unmatched_role:
        level = "medium"
        reasons.append(f"'{pq.unmatched_role}' was answered with the closest available role.")
    if evidence and top < strong:
        reasons.append("Retrieved example postings are only weakly related to the question.")
    if level == "high":
        reasons.append(f"Statistics computed from {a.base_postings:,} real postings." if a.base_postings
                       else "Statistics computed from the full real dataset.")
    return level, reasons


def chat(message: str, history: list[dict] | None = None, k: int = 6) -> dict[str, Any]:
    t0 = time.monotonic()
    history = history or []
    settings = get_settings()
    provider = get_provider()
    pq = parse(message, history)
    warnings: list[str] = []

    try:
        a = an.run(pq)
    except Exception:
        logger.exception("Analysis failed")
        a = an.Analysis(limitations=["Statistics could not be computed for this question."])

    queries = retrieval_queries(pq)
    if provider:
        queries += [q for q in ag.rewrite_queries(provider, message) if q not in queries]
    evidence: list[Candidate] = []
    if not pq.role_unresolved:
        try:
            flt = service.PassageFilter(source=pq.source, role=pq.roles[0] if len(pq.roles) == 1 else None)
            evidence = retrieve(queries, flt, k=k, rerank_query=message, use_reranker=settings.rag_reranker)
        except service.IndexNotBuilt as exc:
            warnings.append(str(exc))

    confidence, reasons = assess(pq, a, evidence)
    passage_texts = {f"P{i}": c.row["text"] for i, c in enumerate(evidence, 1)}
    answer_mode = "template"
    verification = None
    if confidence == "insufficient":
        a.facts, a.chart = [], None  # nothing computed should be presented as an answer
        answer = ag.template_answer(pq, a, evidence) if pq.role_unresolved else (
            "The data cannot answer this question: " + " ".join(reasons) +
            " Try asking about a role (e.g. Data Engineer) or a skill (e.g. Python) that appears in job postings.")
    elif provider:
        try:
            text, texts = ag.llm_answer(provider, message, pq, a, evidence, history)
            text = STRAY_TAG.sub("", clean(text)).strip()
            verification = verify(text, a.facts, list(texts), message, texts, pq.notes + a.limitations)
            if verification.ok:
                answer, answer_mode = text, "llm"
            else:
                answer = ag.template_answer(pq, a, evidence)
                warnings.append("The LLM answer was rejected by verification ("
                                + ", ".join(filter(None, [
                                    f"numbers not in the facts: {', '.join(verification.unverified_numbers)}"
                                    if verification.unverified_numbers else "",
                                    f"unknown citations: {', '.join(verification.invalid_citations)}"
                                    if verification.invalid_citations else "",
                                    "no facts cited" if verification.uncited else ""]))
                                + "); showing the template answer built from the same facts.")
        except LLMUnavailable as exc:
            answer = ag.template_answer(pq, a, evidence)
            warnings.append(f"LLM unavailable ({exc}); showing the template answer.")
    else:
        answer = ag.template_answer(pq, a, evidence)

    if answer_mode == "template":
        verification = verify(answer, a.facts, list(passage_texts), message, passage_texts,
                              pq.notes + a.limitations)

    return {
        "answer": answer,
        "answer_mode": answer_mode,
        "provider": provider_info(),
        "confidence": {"level": confidence, "reasons": reasons},
        "query": {"intent": pq.intent, **pq.entities(), "direction": pq.direction,
                  "inherited_from_history": pq.inherited, "retrieval_queries": queries},
        "notes": pq.notes,
        "analysis": a.to_dict(),
        "evidence": [{"id": f"P{i}", "passage_id": c.passage_id, "document_id": c.row["document_id"],
                      "source": c.row["source"], "text": c.row["text"], "metadata": c.row["metadata"],
                      "scores": {"rrf": round(c.rrf, 5), "semantic": c.semantic, "keyword": c.keyword,
                                 "rerank": c.rerank, "found_by": sorted(c.found_by)}}
                     for i, c in enumerate(evidence, 1)],
        "citations": asdict(verification) if verification else None,
        "warnings": warnings,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


def search_only(message: str, source: str | None = None, role: str | None = None, k: int = 10) -> dict[str, Any]:
    """Hybrid retrieval without answer generation (POST /api/assistant/query)."""
    pq = parse(message)
    flt = service.PassageFilter(source=source or pq.source,
                                role=role or (pq.roles[0] if len(pq.roles) == 1 else None))
    evidence = retrieve(retrieval_queries(pq), flt, k=k, rerank_query=message,
                        use_reranker=get_settings().rag_reranker)
    return {"query": {"intent": pq.intent, **pq.entities()},
            "results": [{"rank": i, "passage_id": c.passage_id, "document_id": c.row["document_id"],
                         "source": c.row["source"], "text": c.row["text"], "metadata": c.row["metadata"],
                         "scores": {"rrf": round(c.rrf, 5), "semantic": c.semantic, "keyword": c.keyword,
                                    "rerank": c.rerank, "found_by": sorted(c.found_by)}}
                        for i, c in enumerate(evidence, 1)]}
