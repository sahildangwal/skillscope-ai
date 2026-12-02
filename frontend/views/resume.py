"""Resume Analyser (planned, Phase 8)."""

from frontend.components import ui

ui.planned(
    "Resume Analyser", "Phase 8",
    "Upload a PDF or DOCX resume and compare it with what real postings for a target role ask for.",
    ["Parse the resume and extract skills, experience, education, projects and certifications",
     "Map free-form resume wording to canonical skills (semantic matching)",
     "Skill-gap analysis against the frequency of skills in real postings for the target role",
     "A transparent readiness score with every component shown, and a prioritised learning roadmap",
     "Resumes are processed in memory and never stored"],
    "the skill taxonomy and extractor (Phase 3) and role skill statistics (Role Intelligence page).")
