"""Recommendation evaluation on held-out real postings.

There are no labelled career outcomes, so two checkable proxy tasks are used, on a fixed pseudo-random
sample of real postings that list at least 3 skills (sampled by a hash of the posting id):

1. Role ranking. Given a posting's skills, where does score_roles() rank the posting's actual role?
   Top-1 / top-3 accuracy and MRR, also with seniority collapsed ("Senior Data Engineer" counts as
   "Data Engineer"), because the senior and non-senior roles ask for nearly the same skills.
   Baselines: always the largest role; coverage-only scoring (weight 1 on the coverage component).

2. Next skill. One of the posting's skills is hidden; the rest are the input. Does the method rank the
   hidden skill among its first k suggestions for the posting's actual role? Hit@1/3/5.
     roadmap        the product's roadmap (build_roadmap): missing core skills by tier, then share + affinity
     roadmap_share_order  the earlier roadmap order: missing core skills by tier, then share
     role_popular   the role's skills (named in >= 5% of its postings) by share: the obvious baseline
     global_popular the same candidates ordered by overall popularity, ignoring the role
     cooccurrence   the same candidates ordered by mean P(skill | known skill) from the graph: personalised

The role statistics include the sampled postings (a few thousand of 785,640, so the leak is negligible).

    python -m backend.evaluation.recommendation_eval [--sample 2000]
writes backend/evaluation/results/recommendations.json and docs/evaluation/recommendations.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import text

from backend.config import PROJECT_ROOT
from backend.database.connection import get_engine
from backend.knowledge_graph.builder import get_graph, skill_id
from backend.recommendations import engine

logger = logging.getLogger(__name__)
RESULTS = Path(__file__).parent / "results" / "recommendations.json"
KS = (1, 3, 5)


def sample_postings(n: int, offset: int = 0) -> list[dict[str, Any]]:
    """n postings with >= 3 skills, in a fixed hash order. offset skips the first postings of that order, so
    different offsets give disjoint samples (the dev sample is offset 0, the reported test sample offset 2000)."""
    sql = """
        WITH pool AS MATERIALIZED (
            SELECT p.id, p.role_id, p.document_id FROM job_postings p
            WHERE p.source_id = (SELECT id FROM data_sources WHERE key = 'lukebarousse_data_jobs')
            ORDER BY md5(p.id::text) LIMIT :pool)
        SELECT pool.id, r.name AS role, array_agg(k.canonical_name ORDER BY k.canonical_name) AS skills
        FROM pool JOIN job_roles r ON r.id = pool.role_id
        JOIN document_skill_set ds ON ds.document_id = pool.document_id
        JOIN skills k ON k.id = ds.skill_id
        GROUP BY pool.id, r.name HAVING count(*) >= 3
        ORDER BY md5(pool.id::text) OFFSET :offset LIMIT :n"""
    with get_engine().connect() as conn:
        return [dict(r._mapping) for r in conn.execute(text(sql), {"n": n, "offset": offset,
                                                                    "pool": (n + offset) * 3})]


def family(role: str) -> str:
    return re.sub(r"^Senior ", "", role)


def _rank_metrics(ranks: list[int | None]) -> dict[str, float]:
    return {"top1": float(np.mean([r == 1 for r in ranks])), "top3": float(np.mean([r is not None and r <= 3
                                                                                      for r in ranks])),
            "mrr": float(np.mean([1 / r if r else 0.0 for r in ranks]))}


def role_ranking(postings: list[dict]) -> dict[str, Any]:
    G = get_graph("real")
    largest = max((d for _, d in G.nodes(data=True) if d["kind"] == "role"), key=lambda d: d["postings"])["name"]
    ranks: dict[str, list] = defaultdict(list)
    fam_ranks: dict[str, list] = defaultdict(list)
    confusion: Counter = Counter()
    for p in postings:
        have = set(p["skills"])
        for name, weights in (("compatibility_score", None), ("coverage_only", {"coverage": 1.0})):
            order = [r["role"] for r in engine.score_roles(have, "real", weights)]
            ranks[name].append(order.index(p["role"]) + 1 if p["role"] in order else None)
            fams = list(dict.fromkeys(family(r) for r in order))
            fam_ranks[name].append(fams.index(family(p["role"])) + 1)
            if name == "compatibility_score" and order[0] != p["role"]:
                confusion[(p["role"], order[0])] += 1
        ranks["largest_role"].append(1 if p["role"] == largest else None)
        fam_ranks["largest_role"].append(1 if family(p["role"]) == family(largest) else None)
    return {"methods": {m: {"exact": _rank_metrics(ranks[m]), "seniority_collapsed": _rank_metrics(fam_ranks[m])}
                        for m in ranks},
            "largest_role": largest,
            "top_confusions": [{"actual": a, "ranked_first": b, "count": c} for (a, b), c in confusion.most_common(8)]}


def next_skill(postings: list[dict], seed: int = 7) -> dict[str, Any]:
    G = get_graph("real")
    rng = random.Random(seed)
    hits: dict[str, list[int | None]] = defaultdict(list)
    in_pool = 0
    evaluated = 0
    for p in postings:
        known = [s for s in p["skills"] if skill_id(s) in G]
        if len(known) < 3:
            continue
        hidden = rng.choice(known)
        have = set(known) - {hidden}
        try:
            req, core = engine.role_requirements(G, p["role"])
        except KeyError:
            continue
        evaluated += 1
        cands = [s for s, _ in req if s not in have]
        in_pool += hidden in cands
        roadmap = [m["skill"] for m in engine.build_roadmap(G, "real", p["role"], core, have)]
        have_nodes = [skill_id(h) for h in have]

        def cooc(s: str) -> float:
            n = skill_id(s)
            return float(np.mean([G.edges[n, h]["p_other_given"][h] if G.has_edge(n, h)
                                  and G.edges[n, h]["relation"] == "co_occurs" else 0.0 for h in have_nodes]))

        tier = {s: next(t for thr, t in engine.PRIORITY_TIERS if sh >= thr) for s, sh in core}
        share_order = [s for s, sh in sorted(((s, sh) for s, sh in core if s not in have),
                                             key=lambda t: (tier[t[0]], -round(t[1], 2)))]
        rankings = {"roadmap": roadmap, "roadmap_share_order": share_order, "role_popular": cands,
                    "global_popular": sorted(cands, key=lambda s: -G.nodes[skill_id(s)]["postings"]),
                    "cooccurrence": sorted(cands, key=lambda s: -cooc(s))}
        for name, order in rankings.items():
            hits[name].append(order.index(hidden) + 1 if hidden in order else None)
    methods = {m: {f"hit@{k}": float(np.mean([r is not None and r <= k for r in v])) for k in KS} | {
        "mrr": float(np.mean([1 / r if r else 0.0 for r in v]))} for m, v in hits.items()}
    return {"evaluated": evaluated, "hidden_skill_in_candidates": in_pool / evaluated if evaluated else 0.0,
            "methods": methods}


def write_report(r: dict[str, Any]) -> None:
    rr, ns = r["role_ranking"], r["next_skill"]
    out = ["# Recommendation evaluation", "",
           f"_Generated {r['generated_at']} by `python -m backend.evaluation.recommendation_eval` on "
           f"{r['postings']:,} real postings with at least 3 skills (fixed hash sample, offset "
           f"{r.get('sample_offset', 0):,})._", "",
           "The roadmap order was chosen on a separate development sample (offset 0); the numbers below come "
           "from a disjoint test sample that was not used for any design decision.", "",
           "## 1. Ranking the posting's actual role from its skills", "",
           "| Method | Top-1 | Top-3 | MRR | Top-1 (seniority collapsed) | Top-3 (collapsed) |", "|---|---|---|---|---|---|"]
    for m, v in rr["methods"].items():
        e, c = v["exact"], v["seniority_collapsed"]
        out.append(f"| {m} | {e['top1']:.1%} | {e['top3']:.1%} | {e['mrr']:.3f} | {c['top1']:.1%} | {c['top3']:.1%} |")
    out += ["", f"`largest_role` always answers {rr['largest_role']}. Ten roles, so a random guess has top-1 10%.",
            "", "Most frequent mistakes (actual role → ranked first):", ""]
    out += [f"* {c['actual']} → {c['ranked_first']}: {c['count']}" for c in rr["top_confusions"]]
    out += ["", "## 2. Recovering a hidden skill", "",
            f"{ns['evaluated']:,} postings; one known skill hidden at random. The hidden skill is among the role's "
            f"candidate skills (named in ≥ 5% of the role's postings) in {ns['hidden_skill_in_candidates']:.0%} of "
            "cases; the rest are niche skills no method here can suggest.", "",
            "`roadmap` is the product's order (priority tier, then share + affinity to your skills); "
            "`roadmap_share_order` is the earlier order (priority tier, then share) on the same core skills.", "",
            "| Method | Hit@1 | Hit@3 | Hit@5 | MRR |", "|---|---|---|---|---|"]
    for m, v in ns["methods"].items():
        out.append(f"| {m} | {v['hit@1']:.1%} | {v['hit@3']:.1%} | {v['hit@5']:.1%} | {v['mrr']:.3f} |")
    out.append("")
    (PROJECT_ROOT / "docs" / "evaluation" / "recommendations.md").write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=int, default=2000)
    p.add_argument("--offset", type=int, default=2000, help="0 = the dev sample used while designing; "
                                                          "2000 (default) = the disjoint test sample reported")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    t0 = time.monotonic()
    postings = sample_postings(args.sample, args.offset)
    logger.info("%d postings sampled", len(postings))
    r = {"generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "postings": len(postings),
         "sample_offset": args.offset,
         "role_distribution": dict(Counter(p["role"] for p in postings).most_common()),
         "role_ranking": role_ranking(postings), "next_skill": next_skill(postings)}
    r["seconds"] = round(time.monotonic() - t0, 1)
    RESULTS.write_text(json.dumps(r, indent=1), encoding="utf-8")
    write_report(r)
    print(json.dumps({"role_ranking": r["role_ranking"]["methods"], "next_skill": r["next_skill"]}, indent=1))


if __name__ == "__main__":
    main()
