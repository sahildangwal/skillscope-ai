"""Answer writing: a deterministic template answer (always available) and an
LLM answer grounded in the same facts and passages.

The LLM sees numbered FACTS (computed with SQL) and PASSAGES (retrieved
postings) and must cite them. Its output is verified (see citations.py); if
it uses a number that is not in the facts, or cites something it was not
given, the template answer is used instead and the reason is reported.
"""

from __future__ import annotations

import json

from backend.rag.analysis import SOURCE_LABEL, Analysis
from backend.rag.hybrid_search import Candidate
from backend.rag.llm import LLMProvider, LLMUnavailable
from backend.rag.query_processor import ParsedQuery

SYSTEM_PROMPT = """You are SkillScope AI, an assistant that answers questions about technology job postings.
You answer ONLY from the FACTS and PASSAGES in the user's message. They come from a database of job postings.

Rules:
1. Every number you write must be copied exactly as it appears in a FACT: same digits, same decimals, same %.
   Never calculate, round, add, subtract or estimate numbers, and never use numbers from your own knowledge.
2. Cite the source of each claim right after it: [F3] for a fact, [P2] for a passage, one ID per bracket
   ([F2][F3], never [F2-F3] or [F2, F3]). Only cite IDs you were given. Never cite limitations or the method.
3. If the facts and passages do not answer the question, say plainly what the data can and cannot tell.
4. Mention every LIMITATION that affects the answer, in plain words.
5. Write 3-6 sentences of plain prose for a student or job seeker; a short bullet list is fine for rankings.
   No headings, no preamble, no closing offers."""

REWRITE_PROMPT = """Rewrite the user's question as 2 short search queries for finding relevant job postings
(role names, skills, job titles). Output exactly 2 lines, one query per line, nothing else."""


def _label(i: int) -> str:
    return f"P{i}"


def passages_block(evidence: list[Candidate]) -> tuple[str, dict[str, str]]:
    lines, texts = [], {}
    for i, c in enumerate(evidence, 1):
        md = c.row.get("metadata") or {}
        roles = ", ".join(list((md.get("roles") or {}).keys())[:3])
        meta = f"source={SOURCE_LABEL.get(c.row['source'], c.row['source'])}; roles={roles}; postings sharing this text={md.get('posting_count')}"
        lines.append(f"[{_label(i)}] {c.row['text']} ({meta})")
        texts[_label(i)] = c.row["text"]
    return "\n".join(lines), texts


def build_user_message(question: str, pq: ParsedQuery, analysis: Analysis, evidence: list[Candidate]) -> tuple[str, dict[str, str]]:
    ptext, texts = passages_block(evidence)
    facts = "\n".join(f"[{f.id}] {f.text}" for f in analysis.facts) or "(none)"
    limits = "\n".join(f"- {x}" for x in pq.notes + analysis.limitations) or "- none"
    msg = (f"QUESTION: {question}\n\nDATASET: {SOURCE_LABEL[pq.source]}\n"
           f"METHOD: {analysis.method}\n\nFACTS (computed with SQL; the only numbers you may use):\n{facts}\n\n"
           f"PASSAGES (retrieved job-posting evidence):\n{ptext or '(none)'}\n\nLIMITATIONS:\n{limits}")
    return msg, texts


def llm_answer(provider: LLMProvider, question: str, pq: ParsedQuery, analysis: Analysis,
               evidence: list[Candidate], history: list[dict]) -> tuple[str, dict[str, str]]:
    msg, texts = build_user_message(question, pq, analysis, evidence)
    convo = []
    for h in history[-4:]:  # short conversational context for follow-ups
        if h.get("role") in ("user", "assistant") and h.get("content"):
            convo.append({"role": h["role"], "content": str(h["content"])[:800]})
    convo.append({"role": "user", "content": msg})
    return provider.complete(SYSTEM_PROMPT, convo, max_tokens=900).text, texts


def rewrite_queries(provider: LLMProvider, question: str) -> list[str]:
    try:
        out = provider.complete(REWRITE_PROMPT, [{"role": "user", "content": question}], max_tokens=200).text
    except LLMUnavailable:
        return []
    lines = [ln.strip(" -•*\t\"'0123456789.") for ln in out.splitlines()]
    return [ln for ln in lines if 3 <= len(ln) <= 160][:2]


INTENT_LEAD = {
    "top_skills": "These are the most requested {what} in {scope}:",
    "skill_demand": "Here is how often {skills} is requested in {scope}:",
    "compare_skills": "Share of postings naming {skills} in {scope}:",
    "associated": "Skills that most often appear together with {skills} in {scope}:",
    "skill_trend": "How demand for {skills} changed in {scope}:",
    "trend_overview": "Skills whose share of postings changed significantly in {scope}:",
    "compare_roles": "How the skill requirements of {roles} differ in {scope}:",
}


def template_answer(pq: ParsedQuery, analysis: Analysis, evidence: list[Candidate]) -> str:
    if pq.role_unresolved:
        return (f"{pq.notes[-1]} Ask about one of those roles instead, or ask what skills a role requires "
                "using its name as it appears in the data.")
    scope = SOURCE_LABEL[pq.source] + (f", {pq.roles[0]} postings" if pq.roles and pq.intent != "compare_roles" else "")
    lead = INTENT_LEAD[pq.intent].format(
        what=(pq.categories[0].lower() if pq.categories else "skills"), scope=scope,
        skills=" and ".join(pq.skills) or "the skills", roles=" and ".join(pq.roles))
    parts = [lead]
    parts += [f"- {f.text} [{f.id}]" for f in analysis.facts[:12]]
    if evidence:
        parts.append("Example postings: " + ", ".join(f"[P{i}]" for i in range(1, min(len(evidence), 3) + 1)) + ".")
    return "\n".join(parts)


def facts_json(analysis: Analysis) -> str:
    return json.dumps([{"id": f.id, "text": f.text} for f in analysis.facts])
