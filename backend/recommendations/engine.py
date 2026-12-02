"""Career recommendations: which roles fit a set of skills, and what to learn next.

Compatibility score (0-100) = weighted sum of five components in [0, 1]. Every
component is returned so the score is fully explainable:

  coverage   0.50  importance-weighted coverage of the role's core skills:
                   sum(share of core skills you have) / sum(share of all core skills)
  essential  0.20  fraction of the role's essential skills (named in >= 30% of its postings) you have
  semantic   0.15  cosine similarity between your skill list and the role's skill profile (embeddings),
                   so related but non-identical skills still count a little
  demand     0.10  log(role postings) / log(largest role's postings): how many postings exist
  momentum   0.05  0.5 + change in the role's share of all postings, first vs last quarter, clipped to [0, 1]

Core skills: the role's skills named in >= 10% of its postings (at least the top 5, at most 15).

The score measures how closely your skills match what postings ask for. It is
NOT a probability of being hired, and it ignores experience, location and seniority.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from sqlalchemy import text

from backend.analytics import queries as q
from backend.database.connection import get_engine
from backend.knowledge_graph.builder import DATASETS, get_graph, role_id, skill_id
from backend.nlp.skill_taxonomy import get_taxonomy

WEIGHTS = {"coverage": 0.50, "essential": 0.20, "semantic": 0.15, "demand": 0.10, "momentum": 0.05}
CORE_SHARE = 0.10
ESSENTIAL_SHARE = 0.30
PRIORITY_TIERS = ((0.30, 1), (0.15, 2), (0.0, 3))
SEMANTIC_MATCH_MIN = 0.75

PROJECT_IDEAS = {  # curated suggestions (not derived from data), keyed by skill category
    "Data Engineering": "Build a batch pipeline that ingests a public dataset, transforms it and loads a warehouse "
                        "table on a schedule, with data-quality checks.",
    "Cloud Platforms": "Deploy a small data or web service on a cloud free tier using managed storage and a "
                       "serverless function, with infrastructure written as code.",
    "AI & Machine Learning": "Train, evaluate and serve a model on a public dataset; report metrics on a held-out "
                             "test set and expose predictions through an API.",
    "Business Intelligence & Analyst Tools": "Build an interactive dashboard on a public dataset that answers three "
                                             "concrete business questions.",
    "Databases": "Design a normalised schema for a realistic domain, load sample data and write and optimise "
                 "analytical queries.",
    "Programming Languages": "Write a small, tested command-line tool or library and publish it with documentation.",
    "DevOps & Infrastructure": "Containerise an application and add a CI pipeline that tests, builds and deploys it.",
    "Data Science & Analytics": "Do an end-to-end analysis of a public dataset: cleaning, exploration, a statistical "
                                "test and a written conclusion.",
    "Web Development": "Build a full-stack web app with authentication, a database and a REST API.",
}


@dataclass
class NormalisedSkill:
    input: str
    skill: str | None
    method: str  # exact | extracted | semantic | unmatched
    score: float | None = None


def normalise_skills(terms: list[str]) -> list[NormalisedSkill]:
    """Map free-form terms ('ML', 'postgres', 'amazon web services', 'apache spark streaming')
    to canonical skills: exact alias -> rule extraction -> semantic similarity."""
    from backend.nlp.skill_extractor import HybridSkillExtractor

    tax = get_taxonomy()
    extractor = HybridSkillExtractor(tax)
    out: list[NormalisedSkill] = []
    pending: list[tuple[int, str]] = []
    for t in terms:
        t = t.strip()
        if not t:
            continue
        exact = tax.normalize_token(t)
        if exact:
            out.append(NormalisedSkill(t, exact, "exact", 1.0))
            continue
        found = sorted(extractor.skills(t))
        if found:
            out.extend(NormalisedSkill(t, s, "extracted", 1.0) for s in found)
            continue
        pending.append((len(out), t))
        out.append(NormalisedSkill(t, None, "unmatched"))
    if pending:
        from backend.nlp.semantic_matcher import SemanticSkillMatcher

        matches = SemanticSkillMatcher(tax).match_terms([t for _, t in pending], threshold=SEMANTIC_MATCH_MIN)
        for (i, t), m in zip(pending, matches):
            if m:
                out[i] = NormalisedSkill(t, m[0][0], "semantic", round(m[0][1], 3))
    return out


@lru_cache(maxsize=2)
def _role_momentum(dataset: str) -> dict[str, float]:
    """Change in each role's share of all postings: first vs last three months."""
    with get_engine().connect() as conn:
        rows = conn.execute(text(
            """SELECT r.name, d.month, d.t FROM (SELECT DISTINCT m.role_id, m.month, m.total_postings AS t
                   FROM monthly_skill_stats m JOIN data_sources s ON s.id = m.source_id
                   WHERE s.key = :src AND m.role_id IS NOT NULL) d JOIN job_roles r ON r.id = d.role_id"""),
            {"src": DATASETS[dataset]}).all()
    by_month: dict[Any, dict[str, int]] = {}
    for role, month, t in rows:
        by_month.setdefault(month, {})[role] = int(t)
    months = sorted(by_month)
    if len(months) < 6:
        return {}
    first, last = months[:3], months[-3:]

    def share(ms, role):
        tot = sum(sum(by_month[m].values()) for m in ms)
        return sum(by_month[m].get(role, 0) for m in ms) / tot if tot else 0.0

    roles = {r for m in months for r in by_month[m]}
    return {r: (share(last, r) - share(first, r)) / share(first, r) if share(first, r) else 0.0 for r in roles}


@lru_cache(maxsize=32)
def _role_trends(dataset: str, role: str) -> dict[str, str]:
    src = DATASETS[dataset]
    f = q.Filters(source=src, role=role, skills_listed_only=True) if dataset == "real" else \
        q.Filters(source=src, role=role, it_only=True)
    try:
        return {r["skill"]: r["status"] for r in q.trend_tests(f)["skills"]}
    except Exception:
        return {}


def _encode(texts: list[str]) -> np.ndarray:
    from backend.vector_store.service import encode_query

    return np.vstack([encode_query(t) for t in texts])


@lru_cache(maxsize=8)
def _encode_profiles(texts: tuple[str, ...]) -> np.ndarray:
    """Role-profile embeddings, cached: they change only when the graph is rebuilt (the texts then differ)."""
    from backend.config import get_settings
    from backend.nlp.semantic_matcher import load_model

    model = load_model(get_settings().embedding_model)
    return np.asarray(model.encode(list(texts), normalize_embeddings=True, batch_size=32, show_progress_bar=False),
                      dtype=np.float32)


def score_roles(have: set[str], dataset: str = "real", weights: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """Every role with its compatibility score and components, best first (private keys _req/_core)."""
    G = get_graph(dataset)
    weights = weights or WEIGHTS
    roles = [(n, d) for n, d in G.nodes(data=True) if d["kind"] == "role"]
    max_postings = max(d["postings"] for _, d in roles)
    momentum = _role_momentum(dataset)
    profiles = {rd["name"]: (rd, *role_requirements(G, rd["name"])) for rn, rd in roles}

    names = list(profiles)
    user_text = "Skills: " + ", ".join(sorted(have)) if have else "Skills: none"
    role_vecs = _encode_profiles(tuple(f"Role: {r}. Skills: " + ", ".join(s for s, _ in profiles[r][2])
                                       for r in names))
    sims = (role_vecs @ _encode([user_text])[0]).tolist()

    results = []
    for r, sim in zip(names, sims):
        rd, req, core = profiles[r]
        core_total = sum(s for _, s in core)
        covered = [(s, sh) for s, sh in core if s in have]
        essential = [s for s, sh in core if sh >= ESSENTIAL_SHARE]
        comp = {
            "coverage": sum(sh for _, sh in covered) / core_total if core_total else 0.0,
            "essential": (sum(1 for s in essential if s in have) / len(essential)) if essential else
            (sum(sh for _, sh in covered) / core_total if core_total else 0.0),
            "semantic": float(min(max(sim, 0.0), 1.0)),
            "demand": math.log(rd["postings"]) / math.log(max_postings) if max_postings > 1 else 1.0,
            "momentum": float(min(max(0.5 + momentum.get(r, 0.0), 0.0), 1.0)),
        }
        score = 100 * sum(weights.get(k, 0.0) * v for k, v in comp.items())
        results.append({"role": r, "score": round(score, 1), "components": {k: round(v, 3) for k, v in comp.items()},
                        "role_postings": rd["postings"], "_req": req, "_core": core})
    results.sort(key=lambda x: -x["score"])
    return results


def recommend(skills: list[str], dataset: str = "real", top_k: int = 5) -> dict[str, Any]:
    G = get_graph(dataset)
    norm = normalise_skills(skills)
    have = {n.skill for n in norm if n.skill}
    results = score_roles(have, dataset)
    out = []
    for res in results[:top_k]:
        r, req, core = res["role"], res.pop("_req"), res.pop("_core")
        share_of = dict(req)
        matching = [{"skill": s, "share_of_role_postings": share_of[s]} for s, _ in req if s in have]
        missing = build_roadmap(G, dataset, r, core, have)
        evidence = _evidence(dataset, r, missing[0]["skill"], sorted(have)) if missing else []
        out.append({**res, "matching_skills": matching, "missing_skills": missing,
                    "core_skills": [{"skill": s, "share_of_role_postings": round(sh, 4), "have": s in have}
                                    for s, sh in core],
                    "evidence_postings": evidence})
    return {
        "dataset": dataset, "input": [n.__dict__ for n in norm],
        "recognised_skills": sorted(have), "unrecognised": [n.input for n in norm if not n.skill],
        "weights": WEIGHTS,
        "method": __doc__.split("Compatibility score", 1)[1].split("The score measures", 1)[0].strip(),
        "disclaimer": "Scores measure how closely your skills match what job postings ask for. They are not "
                      "probabilities of being hired and ignore experience, seniority and location.",
        "recommendations": out,
    }


def role_requirements(G, role: str) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """(all skills the role names in >= 5% of postings, core skills), each [(skill, share)] by share."""
    rn = role_id(role)
    if rn not in G:
        raise KeyError(role)
    req = sorted(((G.nodes[o]["name"], e["share"]) for _, o, e in G.edges(rn, data=True)
                  if e["relation"] == "requires"), key=lambda t: -t[1])
    core = [t for t in req if t[1] >= CORE_SHARE][:15]
    if len(core) < 5:
        core = req[:5]
    return req, core


def build_roadmap(G, dataset: str, role: str, core: list[tuple[str, float]], have: set[str]) -> list[dict[str, Any]]:
    """Missing core skills with priority, reasons, associations to known skills and learning order."""
    tax = get_taxonomy()
    trends = _role_trends(dataset, role)
    have_nodes = {skill_id(s) for s in have if skill_id(s) in G}
    missing = []
    for s, sh in core:
        if s in have:
            continue
        node = skill_id(s)
        bridges = []
        for h in have_nodes:
            if G.has_edge(node, h) and G.edges[node, h]["relation"] == "co_occurs":
                e = G.edges[node, h]
                bridges.append({"known_skill": G.nodes[h]["name"], "lift": round(e["lift"], 2),
                                "share_of_known_skill_postings": round(e["p_other_given"][h], 3)})
        bridges.sort(key=lambda b: -b["share_of_known_skill_postings"])
        # Mean P(this skill | a known skill) over all known skills (0 where the graph has no positive association).
        affinity = sum(b["share_of_known_skill_postings"] for b in bridges) / len(have_nodes) if have_nodes else 0.0
        tier = next(t for thr, t in PRIORITY_TIERS if sh >= thr)
        cat = tax.category_of(s) or ""
        reasons = [f"named in {sh * 100:.1f}% of {role} postings"]
        if trends.get(s) in ("emerging", "declining"):
            reasons.append(f"{trends[s]} within {role} postings over the period")
        if bridges:
            b = bridges[0]
            reasons.append(f"appears in {b['share_of_known_skill_postings'] * 100:.0f}% of postings that "
                           f"name {b['known_skill']} (lift {b['lift']})")
        missing.append({"skill": s, "category": cat, "share_of_role_postings": round(sh, 4), "priority": tier,
                        "trend": trends.get(s), "related_known_skills": bridges[:2], "reasons": reasons,
                        "affinity_to_known_skills": round(affinity, 4), "project_idea": PROJECT_IDEAS.get(cat)})
    # Learning sequence: by priority tier (how much the role demands the skill), then by share of the role's
    # postings plus affinity: how often the skill appears in postings alongside the ones you already have (an
    # association, not a prerequisite). Adding affinity recovered held-out skills of real postings better than
    # share alone, while a skill nearly every posting names still comes first (docs/evaluation/recommendations.md).
    missing.sort(key=lambda m: (m["priority"], -(m["share_of_role_postings"] + m["affinity_to_known_skills"])))
    for i, m in enumerate(missing, 1):
        m["step"] = i
    return missing


def _evidence(dataset: str, role: str, skill: str, have: list[str], limit: int = 3) -> list[dict[str, Any]]:
    """Postings of the role that ask for ``skill`` and share the most skills with the user's."""
    sql = """
        WITH cand AS (
            SELECT p.id, p.source_record_id, p.job_title, p.company, p.country, p.posted_date, p.document_id
            FROM job_postings p
            JOIN data_sources s ON s.id = p.source_id
            JOIN job_roles r ON r.id = p.role_id
            WHERE s.key = :src AND r.name = :role
              AND p.document_id IN (SELECT ds.document_id FROM document_skill_set ds
                                    JOIN skills k ON k.id = ds.skill_id WHERE k.canonical_name = :skill)
              AND (:it = false OR p.is_it_original)
            ORDER BY p.posted_date DESC, p.id LIMIT 3000)
        SELECT c.source_record_id, c.job_title, c.company, c.country, c.posted_date,
               string_agg(k.canonical_name, ', ' ORDER BY k.canonical_name) AS skills,
               count(*) FILTER (WHERE k.canonical_name = ANY(:have)) AS overlap
        FROM cand c JOIN document_skill_set ds ON ds.document_id = c.document_id
        JOIN skills k ON k.id = ds.skill_id
        GROUP BY c.id, c.source_record_id, c.job_title, c.company, c.country, c.posted_date
        ORDER BY overlap DESC, c.posted_date DESC LIMIT :limit"""
    with get_engine().connect() as conn:
        rows = conn.execute(text(sql), {"src": DATASETS[dataset], "role": role, "skill": skill, "have": have,
                                        "it": dataset == "original_synthetic", "limit": limit}).mappings().all()
    return [{**{k: v for k, v in r.items() if k != "posted_date"}, "posted_date": str(r["posted_date"])}
            for r in rows]


def save(result: dict[str, Any], skills: list[str]) -> int | None:
    """Store the result (input skills and recommendations only; no personal data)."""
    from backend.database.connection import session_scope
    from backend.database.models import RecommendationResult

    with session_scope() as s:
        row = RecommendationResult(input_skills=skills, results={
            "dataset": result["dataset"],
            "recommendations": [{"role": r["role"], "score": r["score"], "components": r["components"]}
                                for r in result["recommendations"]]})
        s.add(row)
        s.flush()
        return row.id
