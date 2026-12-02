"""Resume analysis against a target role.

Readiness score (0-100) = weighted sum of four components in [0, 1]:

  essential  0.35  share of the role's essential skills (named in >= 30% of its postings) on the resume
  coverage   0.35  importance-weighted coverage of the role's core skills (named in >= 10% of postings):
                   sum(share of core skills you have) / sum(share of all core skills)
  breadth    0.10  share of the role's other recurring skills (named in 5-10% of postings) on the resume
  semantic   0.20  cosine similarity between the resume's skill profile and the role's skill profile

Bands are descriptive labels for score ranges, not predictions: >= 75 strong match, 55-75 good match,
35-55 partial match, < 35 early stage. Experience, education and certifications are reported but not
scored: the real dataset has no experience requirements to compare against.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from backend.knowledge_graph.builder import get_graph, skill_id
from backend.nlp.skill_extractor import HybridSkillExtractor
from backend.nlp.skill_taxonomy import get_taxonomy
from backend.recommendations import engine
from backend.resume_analyzer.parser import ParsedResume, redact

WEIGHTS = {"essential": 0.35, "coverage": 0.35, "breadth": 0.10, "semantic": 0.20}
BANDS = ((75, "strong match"), (55, "good match"), (35, "partial match"), (0, "early stage"))

# Target roles offered in the UI. Roles from the brief that the data lacks are mapped to the closest role
# that exists, with a note: the substitution is always shown.
ROLE_ALIASES = {
    "AI Engineer": ("real", "Machine Learning Engineer",
                    "There is no 'AI Engineer' role in the data; Machine Learning Engineer postings are used."),
    "Backend Developer": ("original_synthetic", "Backend Developer",
                          "Backend Developer exists only in the synthetic original dataset. For real postings, "
                          "choose Software Engineer."),
}


def target_roles() -> list[dict[str, str]]:
    out = []
    for ds in ("real", "original_synthetic"):
        G = get_graph(ds)
        for _, d in sorted(G.nodes(data=True), key=lambda nd: -nd[1].get("postings", 0)):
            if d["kind"] == "role":
                out.append({"label": d["name"] + ("" if ds == "real" else " (synthetic data)"), "role": d["name"],
                            "dataset": ds, "postings": d["postings"], "note": ""})
    for label, (ds, role, note) in ROLE_ALIASES.items():
        out.append({"label": f"{label} → {role}" + ("" if ds == "real" else " (synthetic data)"), "role": role,
                    "dataset": ds, "postings": get_graph(ds).nodes.get(f"role:{role}", {}).get("postings", 0),
                    "note": note})
    return out


# ---------------------------------------------------------------------------- skill inventory

_SPLIT = re.compile(r"[,;|•·▪●/]|\s{2,}|\t|:\s")


def skill_inventory(parsed: ParsedResume) -> list[dict[str, Any]]:
    tax = get_taxonomy()
    ex = HybridSkillExtractor(tax)
    found: dict[str, dict[str, Any]] = {}

    def add(skill: str, section: str, method: str, evidence: str) -> None:
        rec = found.setdefault(skill, {"skill": skill, "category": tax.category_of(skill), "sections": [],
                                       "mentions": 0, "method": method, "evidence": redact(evidence)[:160]})
        rec["mentions"] += 1
        if section not in rec["sections"]:
            rec["sections"].append(section)

    for section, lines in parsed.sections.items():
        for line in lines:
            for m in ex.extract(line):
                add(m.skill, section, m.method, line)
    # Skills sections are lists of terms in free wording: map leftovers semantically ("deep neural networks").
    leftovers = []
    for line in parsed.sections.get("skills", []):
        for term in _SPLIT.split(line):
            term = term.strip(" .-()")
            if 2 <= len(term) <= 40 and not ex.skills(term):
                leftovers.append(term)
    if leftovers:
        for n in engine.normalise_skills(leftovers):
            if n.skill and n.method == "semantic":
                add(n.skill, "skills", "semantic", n.input)
    for cert in parsed.certifications:
        if cert["implies_skill"] and cert["implies_skill"] in tax:
            add(cert["implies_skill"], "certifications", "certification", cert["name"])
    return sorted(found.values(), key=lambda r: (-r["mentions"], r["skill"]))


# ---------------------------------------------------------------------------- analysis


def _band(score: float) -> str:
    return next(label for threshold, label in BANDS if score >= threshold)


def _stepping_stones(dataset: str, targets: list[str], have: set[str]) -> dict[str, list[str]]:
    """For each target: intermediate skills on the shortest association path from ANY skill you have
    (one multi-source Dijkstra per target, over established skills only)."""
    import networkx as nx

    from backend.knowledge_graph.analysis import ESTABLISHED_SHARE, skill_graph

    G = get_graph(dataset)
    full = skill_graph(G)
    sources = {skill_id(h) for h in have} & set(full)
    out: dict[str, list[str]] = {}
    for t in targets:
        tn = skill_id(t)
        if not sources or tn not in full:
            out[t] = []
            continue
        H = full.subgraph([n for n, d in full.nodes(data=True)
                           if n in sources or n == tn or d["share"] >= ESTABLISHED_SHARE])
        try:
            _, path = nx.multi_source_dijkstra(H, sources, target=tn, weight="distance")
        except nx.NetworkXNoPath:
            out[t] = []
            continue
        out[t] = [H.nodes[n]["name"] for n in path[1:-1] if H.nodes[n]["name"] not in have]
    return out


def analyse(parsed: ParsedResume, role: str, dataset: str = "real") -> dict[str, Any]:
    G = get_graph(dataset)
    req, core = engine.role_requirements(G, role)
    inventory = skill_inventory(parsed)
    have = {r["skill"] for r in inventory}

    share = dict(req)
    essential = [s for s, sh in core if sh >= 0.30]
    nice = [s for s, sh in req if sh < engine.CORE_SHARE and s not in dict(core)]
    core_total = sum(sh for _, sh in core)
    cov = sum(sh for s, sh in core if s in have) / core_total if core_total else 0.0
    vecs = engine._encode(["Skills: " + (", ".join(sorted(have)) or "none"),
                           f"Role: {role}. Skills: " + ", ".join(s for s, _ in core)])
    comp = {
        "essential": sum(1 for s in essential if s in have) / len(essential) if essential else cov,
        "coverage": cov,
        "breadth": sum(1 for s in nice if s in have) / len(nice) if nice else cov,
        "semantic": float(min(max(float(vecs[0] @ vecs[1]), 0.0), 1.0)),
    }
    score = round(100 * sum(WEIGHTS[k] * v for k, v in comp.items()), 1)

    strengths = [{"skill": s, "share_of_role_postings": round(sh, 4), "essential": sh >= 0.30}
                 for s, sh in req if s in have]
    gaps = engine.build_roadmap(G, dataset, role, core, have)
    stones = _stepping_stones(dataset, [g["skill"] for g in gaps], have)
    for g in gaps:
        g["stepping_stones"] = stones.get(g["skill"], [])
    other_relevant = sorted((r for r in inventory if r["skill"] not in share), key=lambda r: -r["mentions"])[:10]

    words = {w.lower() for w in re.findall(r"[A-Za-z]+", role)} - {"senior", "junior"}
    core_names = {s.lower() for s, _ in core}
    experience = [{"header": r.header, "start": r.start.isoformat(), "end": r.end.isoformat(), "months": r.months,
                   "relevant": any(w in r.header.lower() for w in words) or any(c in r.header.lower() for c in core_names)}
                  for r in parsed.roles]

    by_cat = Counter(r["category"] or "Other" for r in inventory)
    evidence = engine._evidence(dataset, role, gaps[0]["skill"], sorted(have)) if gaps else []
    return {
        "target": {"role": role, "dataset": dataset, "role_postings": G.nodes[f"role:{role}"]["postings"]},
        "profile": {
            "file": parsed.meta, "sections_found": [s for s in parsed.sections if s != "header"],
            "years_experience": parsed.years_experience, "experience": experience,
            "education": parsed.education, "certifications": parsed.certifications, "projects": parsed.projects,
        },
        "skills": inventory,
        "category_breakdown": [{"category": c, "skills": n} for c, n in by_cat.most_common()],
        "readiness": {"score": score, "band": _band(score), "components": {k: round(v, 3) for k, v in comp.items()},
                      "weights": WEIGHTS,
                      "method": __doc__.split("Readiness score", 1)[1].split("Bands are", 1)[0].strip()},
        "strengths": strengths,
        "gaps": gaps,
        "other_skills_on_resume": [{"skill": r["skill"], "category": r["category"]} for r in other_relevant],
        "core_skills": [{"skill": s, "share_of_role_postings": round(sh, 4), "have": s in have,
                         "essential": sh >= 0.30} for s, sh in core],
        "evidence_postings": evidence,
        "privacy": "The resume was processed in memory and not stored. Contact details were not extracted.",
        "disclaimer": "Readiness measures how well the skills on the resume match what postings for this role ask "
                      "for. It is not a hiring prediction and does not judge experience or seniority.",
    }


def save_session(result: dict[str, Any]) -> str:
    """Optional: store derived results only (skills and scores), never the resume or its text."""
    from backend.database.connection import session_scope
    from backend.database.models import ResumeSession

    with session_scope() as s:
        row = ResumeSession(target_role=result["target"]["role"],
                            extracted_skills=[r["skill"] for r in result["skills"]],
                            readiness=result["readiness"])
        s.add(row)
        s.flush()
        return str(row.id)
