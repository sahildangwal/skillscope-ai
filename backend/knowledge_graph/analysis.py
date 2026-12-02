"""Graph analytics over the knowledge graph.

Centrality and communities are computed on the skill co-occurrence subgraph
(observed edges only):
* degree centrality: how many distinct skills a skill is positively associated with;
* weighted degree: the sum of log-lift over those associations;
* betweenness centrality (distance = 1 - Jaccard): skills that bridge otherwise
  separate groups of skills;
* communities: Louvain modularity maximisation (weight = Jaccard, fixed seed so
  results are reproducible).
"""

from __future__ import annotations

import threading
from functools import lru_cache
from typing import Any

import networkx as nx

from backend.knowledge_graph.builder import get_graph, role_id, skill_id

_lock = threading.Lock()


class UnknownNode(KeyError):
    pass


def skill_graph(G: nx.Graph) -> nx.Graph:
    """Skills only, observed co-occurrence edges only."""
    H = nx.Graph()
    H.add_nodes_from((n, d) for n, d in G.nodes(data=True) if d["kind"] == "skill")
    H.add_edges_from((u, v, d) for u, v, d in G.edges(data=True)
                     if d["relation"] == "co_occurs")
    return H


@lru_cache(maxsize=4)
def metrics(dataset: str = "real") -> dict[str, Any]:
    with _lock:
        G = get_graph(dataset)
        H = skill_graph(G)
        degree = nx.degree_centrality(H)
        wdeg = {n: sum(d["log_lift"] for _, _, d in H.edges(n, data=True)) for n in H}
        k = min(len(H), 300)  # exact up to 300 nodes; sampled (seeded) beyond
        between = nx.betweenness_centrality(H, weight="distance", k=k if k < len(H) else None, seed=7)
        # Communities over connected skills only; isolated skills (no positive association) are counted apart.
        connected = H.subgraph([n for n in H if H.degree(n) > 0])
        comms = nx.community.louvain_communities(connected, weight="jaccard", seed=7, resolution=1.0)
        modularity = nx.community.modularity(connected, comms, weight="jaccard") if comms else 0.0
        isolated = sorted((H.nodes[n]["name"] for n in H if H.degree(n) == 0))
    community_of: dict[str, int] = {}
    communities = []
    for i, members in enumerate(sorted(comms, key=lambda c: -sum(H.nodes[n]["postings"] for n in c))):
        names = sorted(members, key=lambda n: -H.nodes[n]["postings"])
        for n in names:
            community_of[n] = i
        cats: dict[str, int] = {}
        for n in names:
            cats[H.nodes[n]["category"]] = cats.get(H.nodes[n]["category"], 0) + 1
        communities.append({"id": i, "size": len(names), "top_skills": [H.nodes[n]["name"] for n in names[:8]],
                            "main_categories": sorted(cats, key=lambda c: -cats[c])[:3]})
    nodes = {H.nodes[n]["name"]: {"degree_centrality": degree[n], "weighted_degree": wdeg[n],
                                  "betweenness": between[n], "community": community_of.get(n),
                                  "postings": H.nodes[n]["postings"], "category": H.nodes[n]["category"]}
             for n in H}
    return {"dataset": dataset, "skills": len(H), "associations": H.number_of_edges(),
            "roles": sum(1 for _, d in G.nodes(data=True) if d["kind"] == "role"),
            "total_postings": G.graph["total_postings"], "modularity": modularity,
            "isolated_skills": isolated,
            "communities": communities, "nodes": nodes, "config": G.graph["config"]}


def _require(G: nx.Graph, node: str) -> None:
    if node not in G:
        raise UnknownNode(node)


def skill_profile(name: str, dataset: str = "real", k: int = 12) -> dict[str, Any]:
    G = get_graph(dataset)
    n = skill_id(name)
    _require(G, n)
    m = metrics(dataset)
    neigh = []
    roles = []
    for _, other, d in G.edges(n, data=True):
        od = G.nodes[other]
        if d["relation"] == "co_occurs":
            p_other = d["p_other_given"][n]  # P(other | this skill)
            neigh.append({"skill": od["name"], "category": od["category"], "postings_together": d["postings"],
                          "share_of_this_skills_postings": p_other, "lift": d["lift"], "jaccard": d["jaccard"]})
        elif d["relation"] == "requires":
            roles.append({"role": od["name"], "share_of_role_postings": d["share"], "postings": d["postings"]})
    neigh.sort(key=lambda r: -r["postings_together"])
    roles.sort(key=lambda r: -r["share_of_role_postings"])
    node = G.nodes[n]
    return {"skill": name, "category": node["category"], "postings": node["postings"], "share": node["share"],
            "centrality": m["nodes"].get(name), "community": m["communities"][m["nodes"][name]["community"]]
            if m["nodes"].get(name, {}).get("community") is not None else None,
            "associated": neigh[:k], "strongest_lift": sorted(neigh, key=lambda r: -r["lift"])[:k],
            "roles": roles, "taxonomy": {"category": node["category"], "origin": "taxonomy (curated)"}}


ESTABLISHED_SHARE = 0.01  # intermediate steps must be in >= 1% of postings


def learning_path(from_skill: str, to_skill: str, dataset: str = "real") -> dict[str, Any]:
    """Chain of strongly co-occurring skills from one skill to another (min total 0.05 + 1 - Jaccard).
    A step a -> b means b is frequently required together with a, a plausible next thing to learn.
    Intermediate steps are restricted to established skills, so paths do not route through niche tools."""
    G = get_graph(dataset)
    a, b = skill_id(from_skill), skill_id(to_skill)
    _require(G, a)
    _require(G, b)
    full = skill_graph(G)
    H = full.subgraph([n for n, d in full.nodes(data=True)
                       if n in (a, b) or d["share"] >= ESTABLISHED_SHARE])
    try:
        path = nx.shortest_path(H, a, b, weight="distance")
    except nx.NetworkXNoPath:
        return {"from": from_skill, "to": to_skill, "path": [], "steps": [], "found": False}
    steps = []
    for u, v in zip(path, path[1:]):
        d = H.edges[u, v]
        steps.append({"from": H.nodes[u]["name"], "to": H.nodes[v]["name"], "postings_together": d["postings"],
                      "lift": d["lift"], "jaccard": d["jaccard"]})
    return {"from": from_skill, "to": to_skill, "path": [H.nodes[n]["name"] for n in path], "steps": steps,
            "found": True}


def subgraph(center: str, dataset: str = "real", k: int = 12, with_roles: bool = True) -> dict[str, Any]:
    """Ego network for visualisation: the skill, its k strongest associations (by postings together),
    roles requiring it, and edges among those nodes. Positions from a seeded spring layout."""
    G = get_graph(dataset)
    c = skill_id(center) if not center.startswith(("skill:", "role:")) else center
    if c not in G:
        c = role_id(center)
    _require(G, c)
    nbrs = [(o, d) for _, o, d in G.edges(c, data=True) if G.nodes[o]["kind"] != "category"]
    skills_n = sorted((o for o, d in nbrs if G.nodes[o]["kind"] == "skill"),
                      key=lambda o: -G.edges[c, o].get("postings", 0))[:k]
    roles_n = [o for o, d in nbrs if G.nodes[o]["kind"] == "role"] if with_roles else []
    keep = [c, *skills_n, *roles_n]
    # A readable star: only edges that touch the centre (all other edges would form a hairball).
    S = nx.Graph()
    S.add_nodes_from((n, G.nodes[n]) for n in keep)
    S.add_edges_from((c, o, G.edges[c, o]) for o in keep if o != c)
    pos = nx.spring_layout(S, seed=7, weight=None, k=1.2 / max(len(S) ** 0.5, 1))
    nodes = [{"id": n, "label": S.nodes[n]["name"], "kind": S.nodes[n]["kind"],
              "category": S.nodes[n].get("category"), "postings": S.nodes[n].get("postings"),
              "x": float(pos[n][0]), "y": float(pos[n][1]), "center": n == c} for n in S]
    edges = [{"source": u, "target": v, "relation": d["relation"], "origin": d["origin"],
              "lift": d.get("lift"), "share": d.get("share"), "postings": d.get("postings")}
             for u, v, d in S.edges(data=True)]
    return {"center": c, "nodes": nodes, "edges": edges}


def search_skills(q: str, dataset: str = "real", limit: int = 20) -> list[dict[str, Any]]:
    G = get_graph(dataset)
    ql = q.lower().strip()
    out = [{"skill": d["name"], "category": d["category"], "postings": d["postings"]}
           for _, d in G.nodes(data=True) if d["kind"] == "skill" and ql in d["name"].lower()]
    return sorted(out, key=lambda r: -r["postings"])[:limit]
