"""Retrieval evaluation: keyword (BM25) vs semantic (FAISS) vs hybrid (RRF) vs hybrid + cross-encoder reranker.

Relevance comes from rules in data/retrieval_gold.yaml (see that file). Metrics at K = 10, binary relevance:

  P@5, P@10     share of the top 5 / 10 that are relevant
  MRR           1 / rank of the first relevant passage (0 if none in the top 10)
  nDCG@10       rank-discounted gain, normalised by the best possible ranking for that query
  Recall@10     relevant found / all relevant (synthetic only: real queries have thousands of relevant passages)

Paired bootstrap (2,000 resamples of queries) gives a 95% interval for the nDCG@10 difference between systems.

    python -m backend.evaluation.retrieval_eval
writes backend/evaluation/results/retrieval.json and docs/evaluation/retrieval.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml
from sqlalchemy import text

from backend.config import PROJECT_ROOT
from backend.database.connection import get_engine
from backend.vector_store import service

logger = logging.getLogger(__name__)
GOLD = Path(__file__).parent / "data" / "retrieval_gold.yaml"
RESULTS = Path(__file__).parent / "results" / "retrieval.json"
K = 10
SOURCES = {"real": "lukebarousse_data_jobs", "synthetic": "kaggle_job_descriptions"}
SYSTEMS = ["keyword", "semantic", "hybrid", "hybrid_rerank"]


def load_gold() -> dict[str, list[dict]]:
    return yaml.safe_load(GOLD.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------- relevance


def is_relevant(meta: dict, item: dict, dataset: str) -> bool:
    roles = set((meta.get("roles") or {}).keys())
    if dataset == "synthetic":
        return bool(roles & set(item["roles"]))
    if item.get("role") and item["role"] not in roles:
        return False
    return set(item["skills"]) <= set(meta.get("skills") or [])


def relevant_count(item: dict, dataset: str) -> int:
    """Size of the relevant set, counted with SQL over the same metadata."""
    with get_engine().connect() as conn:
        if dataset == "synthetic":
            return conn.execute(text(
                "SELECT count(*) FROM rag_passages p JOIN data_sources s ON s.id = p.source_id "
                "WHERE s.key = :src AND EXISTS (SELECT 1 FROM jsonb_object_keys(p.metadata->'roles') r "
                "WHERE r = ANY(:roles))"), {"src": SOURCES[dataset], "roles": item["roles"]}).scalar()
        sql = ("SELECT count(*) FROM rag_passages p JOIN data_sources s ON s.id = p.source_id "
               "WHERE s.key = :src AND p.metadata->'skills' @> CAST(:skills AS jsonb)")
        params: dict[str, Any] = {"src": SOURCES[dataset], "skills": json.dumps(item["skills"])}
        if item.get("role"):
            sql += " AND p.metadata->'roles' ? :role"
            params["role"] = item["role"]
        return conn.execute(text(sql), params).scalar()


def _metadata(ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    with get_engine().connect() as conn:
        return {r.id: r.metadata for r in conn.execute(
            text("SELECT id, metadata FROM rag_passages WHERE id = ANY(:ids)"), {"ids": ids})}


# ---------------------------------------------------------------------------- metrics


def metrics(rels: list[bool], n_relevant: int | None) -> dict[str, float | None]:
    rels = rels[:K]
    first = next((i for i, r in enumerate(rels, 1) if r), None)
    dcg = sum(1 / math.log2(i + 1) for i, r in enumerate(rels, 1) if r)
    ideal_hits = min(n_relevant, K) if n_relevant is not None else K
    idcg = sum(1 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return {"p@5": sum(rels[:5]) / 5, "p@10": sum(rels) / K, "mrr": 1 / first if first else 0.0,
            "ndcg@10": dcg / idcg if idcg else 0.0,
            "recall@10": sum(rels) / n_relevant if n_relevant else None}


def paired_bootstrap(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> dict[str, float]:
    """Mean difference a - b with a 95% percentile interval, resampling queries."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return {"mean_diff": float(d.mean()), "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]}


# ---------------------------------------------------------------------------- systems


def _systems(flt: service.PassageFilter) -> dict[str, Callable[[str], list[int]]]:
    from backend.rag.hybrid_search import retrieve

    return {
        "keyword": lambda q: [h.passage_id for h in service.keyword_search(q, K, flt)],
        "semantic": lambda q: [h.passage_id for h in service.semantic_search(q, K, flt)],
        "hybrid": lambda q: [c.passage_id for c in retrieve([q], flt, k=K, use_reranker=False)],
        "hybrid_rerank": lambda q: [c.passage_id for c in retrieve([q], flt, k=K, rerank_query=q, use_reranker=True)],
    }


def run() -> dict[str, Any]:
    gold = load_gold()
    per_query: list[dict] = []
    for dataset, items in gold.items():
        # Synthetic texts of non-IT roles list no tech skills, so search the whole synthetic corpus.
        flt = service.PassageFilter(source=SOURCES[dataset], require_skills=dataset == "real")
        systems = _systems(flt)
        for name in SYSTEMS:  # warm up models and indexes so timings are comparable
            systems[name](items[0]["query"])
        for item in items:
            n_rel = relevant_count(item, dataset)
            row: dict[str, Any] = {"id": item["id"], "dataset": dataset, "style": item["style"],
                                   "query": item["query"], "relevant_in_corpus": n_rel, "systems": {}}
            for name in SYSTEMS:
                t0 = time.perf_counter()
                ids = systems[name](item["query"])
                ms = 1000 * (time.perf_counter() - t0)
                meta = _metadata(ids)
                rels = [is_relevant(meta[i], item, dataset) for i in ids if i in meta]
                row["systems"][name] = {**metrics(rels, n_rel if dataset == "synthetic" else None),
                                        "ms": round(ms, 1), "relevant": rels}
            per_query.append(row)
            logger.info("%s %s", item["id"], {k: round(v["ndcg@10"], 2) for k, v in row["systems"].items()})
    return summarise(per_query)


def summarise(per_query: list[dict]) -> dict[str, Any]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in per_query:
        groups["all"].append(r)
        groups[r["dataset"]].append(r)
        groups[f"style:{r['style']}"].append(r)
    summary: dict[str, Any] = {}
    for g, rows in groups.items():
        summary[g] = {"queries": len(rows), "systems": {}}
        for s in SYSTEMS:
            vals = [r["systems"][s] for r in rows]
            m = {k: float(np.mean([v[k] for v in vals])) for k in ("p@5", "p@10", "mrr", "ndcg@10")}
            rec = [v["recall@10"] for v in vals if v["recall@10"] is not None]
            m["recall@10"] = float(np.mean(rec)) if rec else None
            m["median_ms"] = float(np.median([v["ms"] for v in vals]))
            summary[g]["systems"][s] = m
    nd = {s: [r["systems"][s]["ndcg@10"] for r in per_query] for s in SYSTEMS}
    comparisons = {f"{a} vs {b}": paired_bootstrap(nd[a], nd[b])
                   for a, b in [("hybrid_rerank", "hybrid"), ("hybrid", "keyword"), ("hybrid", "semantic"),
                                ("hybrid_rerank", "keyword"), ("hybrid_rerank", "semantic")]}
    return {"generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "k": K,
            "queries": len(per_query), "summary": summary, "ndcg_comparisons": comparisons,
            "per_query": per_query}


def write_report(r: dict[str, Any]) -> None:
    labels = {"all": "All queries", "real": "Real data (skill + role rules)",
              "synthetic": "Original data (role-family rules)"}
    out = ["# Retrieval evaluation", "",
           f"_Generated {r['generated_at']} by `python -m backend.evaluation.retrieval_eval`. "
           f"{r['queries']} queries, binary relevance from rules written before the systems were run "
           "([gold set](../../backend/evaluation/data/retrieval_gold.yaml))._", ""]
    for g in ["all", "real", "synthetic", "style:keyword", "style:natural", "style:alias"]:
        if g not in r["summary"]:
            continue
        s = r["summary"][g]
        out += [f"## {labels[g] if g in labels else 'Query style: ' + g.split(':')[-1]} ({s['queries']} queries)", "",
                "| System | P@5 | P@10 | MRR | nDCG@10 | Recall@10 | Median ms |", "|---|---|---|---|---|---|---|"]
        for name, m in s["systems"].items():
            rec = f"{m['recall@10']:.3f}" if m["recall@10"] is not None else "–"
            out.append(f"| {name} | {m['p@5']:.3f} | {m['p@10']:.3f} | {m['mrr']:.3f} | {m['ndcg@10']:.3f} | {rec} "
                       f"| {m['median_ms']:.0f} |")
        out.append("")
    out += ["## Paired comparison (nDCG@10, all queries)", "",
            "Mean difference with a 95% bootstrap interval over queries. An interval that includes 0 means the "
            "difference is not established on this benchmark.", "",
            "| Comparison | Mean difference | 95% interval |", "|---|---|---|"]
    for k, v in r["ndcg_comparisons"].items():
        out.append(f"| {k} | {v['mean_diff']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] |")
    out += ["", "<details><summary>Per query (nDCG@10)</summary>", "",
            "| Id | Style | Query | Relevant in corpus | " + " | ".join(SYSTEMS) + " |",
            "|---|---|---|---|" + "---|" * len(SYSTEMS)]
    for q in r["per_query"]:
        out.append(f"| {q['id']} | {q['style']} | {q['query']} | {q['relevant_in_corpus']:,} | "
                   + " | ".join(f"{q['systems'][s]['ndcg@10']:.2f}" for s in SYSTEMS) + " |")
    out += ["", "</details>", ""]
    path = PROJECT_ROOT / "docs" / "evaluation" / "retrieval.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    r = run()
    RESULTS.write_text(json.dumps(r, indent=1), encoding="utf-8")
    write_report(r)
    for g in ("real", "synthetic", "all"):
        print(g, {s: round(m["ndcg@10"], 3) for s, m in r["summary"][g]["systems"].items()})


if __name__ == "__main__":
    main()
