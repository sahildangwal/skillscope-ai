"""Knowledge Graph (planned, Phase 10)."""

from frontend.components import ui

ui.planned(
    "Technology Knowledge Graph", "Phase 10",
    "Explore how roles and technologies connect, based on observed co-occurrence in postings.",
    ["Nodes for roles and skills; edges from observed co-occurrence (lift) and role requirements",
     "Centrality (degree, betweenness) and community detection with NetworkX",
     "Search a technology, see its neighbours, the roles using it and common combinations",
     "Observed relationships are kept visibly separate from curated taxonomy relationships"],
    "the skill co-occurrence tables (already computed; pairs and lift are on the Role Intelligence page).")
