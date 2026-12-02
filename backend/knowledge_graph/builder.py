"""Build the technology knowledge graph from the database.

Nodes
  skill:<name>      attrs: kind="skill", name, category, postings, share
  role:<name>       attrs: kind="role", name, postings
  category:<name>   attrs: kind="category", name

Edges (attribute ``origin`` says where an edge comes from)
  skill - skill     origin="observed": co-occurrence in postings. postings (both skills), lift
                    (P(a,b) / P(a)P(b)), jaccard, p_other_given {node: P(other | node)},
                    distance = 0.05 + (1 - jaccard).
                    Kept when postings >= min_pair_postings and lift > 1 (positive association).
  role - skill      origin="observed": share of the role's postings that name the skill (>= min_role_share).
  skill - category  origin="taxonomy": curated membership from the skill taxonomy, not observed in data.

All counts come from the precomputed monthly statistics and co-occurrence tables, per dataset, with
postings that list at least one skill as the denominator (see analytics/aggregations.py).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from decimal import Decimal

import networkx as nx
from sqlalchemy import text

from backend.database.connection import get_engine

logger = logging.getLogger(__name__)

MIN_DISTANCE = 0.05  # zero-length edges (skills that always co-occur) break shortest-path counting
DATASETS = {"real": "lukebarousse_data_jobs", "original_synthetic": "kaggle_job_descriptions"}


@dataclass(frozen=True)
class GraphConfig:
    dataset: str = "real"
    min_pair_postings: int = 200
    min_role_share: float = 0.05
    min_skill_postings: int = 100


def skill_id(name: str) -> str:
    return f"skill:{name}"


def role_id(name: str) -> str:
    return f"role:{name}"


def _plain(v):
    return float(v) if isinstance(v, Decimal) else v


def _rows(sql: str, **params):
    with get_engine().connect() as conn:
        return [tuple(_plain(x) for x in r) for r in conn.execute(text(sql), params).all()]


def build_graph(cfg: GraphConfig = GraphConfig()) -> nx.Graph:
    t0 = time.monotonic()
    source = DATASETS[cfg.dataset]
    # Denominator: postings listing at least one skill (role_id NULL rows = whole dataset).
    total = _rows("""SELECT coalesce(sum(t), 0) FROM (SELECT DISTINCT m.month, m.total_postings_with_skills AS t
                     FROM monthly_skill_stats m JOIN data_sources s ON s.id = m.source_id
                     WHERE s.key = :src AND m.role_id IS NULL) d""", src=source)[0][0]
    skills = _rows("""SELECT sk.canonical_name, c.name, sum(m.posting_count)
                      FROM monthly_skill_stats m JOIN data_sources s ON s.id = m.source_id
                      JOIN skills sk ON sk.id = m.skill_id LEFT JOIN skill_categories c ON c.id = sk.category_id
                      WHERE s.key = :src AND m.role_id IS NULL GROUP BY 1, 2""", src=source)
    G = nx.Graph(dataset=cfg.dataset, total_postings=int(total), config=cfg.__dict__)
    n_skill: dict[str, int] = {}
    for name, cat, n in skills:
        if n < cfg.min_skill_postings:
            continue
        n_skill[name] = int(n)
        G.add_node(skill_id(name), kind="skill", name=name, category=cat or "Uncategorised",
                   postings=int(n), share=n / total if total else 0.0)
        cnode = f"category:{cat or 'Uncategorised'}"
        G.add_node(cnode, kind="category", name=cat or "Uncategorised")
        G.add_edge(skill_id(name), cnode, origin="taxonomy", relation="in_category")

    pairs = _rows("""SELECT a.canonical_name, b.canonical_name, c.posting_count
                     FROM skill_cooccurrences c JOIN data_sources s ON s.id = c.source_id
                     JOIN skills a ON a.id = c.skill_a_id JOIN skills b ON b.id = c.skill_b_id
                     WHERE s.key = :src AND c.posting_count >= :m""", src=source, m=cfg.min_pair_postings)
    for a, b, nab in pairs:
        if a not in n_skill or b not in n_skill:
            continue
        na, nb = n_skill[a], n_skill[b]
        lift = nab * total / (na * nb)
        if lift <= 1.0:
            continue
        jac = nab / (na + nb - nab)
        # p_other_given[x] = P(the other skill | x): keyed by node so direction is explicit.
        G.add_edge(skill_id(a), skill_id(b), origin="observed", relation="co_occurs", postings=int(nab),
                   lift=lift, jaccard=jac, p_other_given={skill_id(a): nab / na, skill_id(b): nab / nb},
                   distance=MIN_DISTANCE + (1.0 - jac), log_lift=math.log(lift))

    role_tot = dict(_rows("""SELECT r.name, sum(t) FROM (SELECT DISTINCT m.role_id, m.month,
                                 m.total_postings_with_skills AS t FROM monthly_skill_stats m
                                 JOIN data_sources s ON s.id = m.source_id
                                 WHERE s.key = :src AND m.role_id IS NOT NULL) d
                             JOIN job_roles r ON r.id = d.role_id GROUP BY 1""", src=source))
    role_skill = _rows("""SELECT r.name, sk.canonical_name, sum(m.posting_count)
                          FROM monthly_skill_stats m JOIN data_sources s ON s.id = m.source_id
                          JOIN job_roles r ON r.id = m.role_id JOIN skills sk ON sk.id = m.skill_id
                          WHERE s.key = :src GROUP BY 1, 2""", src=source)
    if cfg.dataset == "original_synthetic":
        it_roles = {r for (r,) in _rows("""SELECT DISTINCT r.name FROM job_postings p JOIN job_roles r
                                           ON r.id = p.role_id JOIN data_sources s ON s.id = p.source_id
                                           WHERE s.key = :src AND p.is_it_original""", src=source)}
    else:
        it_roles = set(role_tot)
    for role, n in role_tot.items():
        if role in it_roles and n:
            G.add_node(role_id(role), kind="role", name=role, postings=int(n))
    for role, sk, n in role_skill:
        rt = role_tot.get(role) or 0
        if role not in it_roles or not rt or sk not in n_skill:
            continue
        share = n / rt
        if share >= cfg.min_role_share:
            G.add_edge(role_id(role), skill_id(sk), origin="observed", relation="requires", share=share,
                       postings=int(n))
    logger.info("Knowledge graph (%s): %d nodes, %d edges in %.1fs", cfg.dataset, G.number_of_nodes(),
                G.number_of_edges(), time.monotonic() - t0)
    return G


_cache: dict[GraphConfig, nx.Graph] = {}
_lock = threading.Lock()


def get_graph(dataset: str = "real") -> nx.Graph:
    cfg = GraphConfig(dataset=dataset)
    with _lock:
        if cfg not in _cache:
            _cache[cfg] = build_graph(cfg)
        return _cache[cfg]


def clear_cache() -> None:
    with _lock:
        _cache.clear()
