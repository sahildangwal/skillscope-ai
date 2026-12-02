"""Career Recommendations (planned, Phase 11)."""

from frontend.components import ui

ui.planned(
    "Career Recommendations", "Phase 11",
    "Suggest roles that fit your current skills and show what to learn next.",
    ["Hybrid scoring: skill overlap, skill importance in real postings, and semantic similarity",
     "For each role: matching skills, missing skills, supporting postings and a learning sequence",
     "Scores are compatibility measures with every component shown, not probabilities of getting hired"],
    "role skill statistics, the taxonomy, and the Resume Analyser (Phase 8) for importing skills.")
