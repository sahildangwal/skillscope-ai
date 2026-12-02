"""Skill extraction evaluation: original method vs. hybrid extractor.

Usage:
    python -m backend.evaluation.nlp_evaluation \
        --csv data/raw/kaggle_job_descriptions/job_descriptions.csv

Writes measured results to backend/evaluation/results/skill_extraction.json and a
human-readable report to docs/evaluation/skill_extraction.md.

Metrics are micro-averaged over (document, skill) pairs. The semantic threshold
is chosen on the dev split only; test-split numbers are reported once, with the
chosen threshold, and never used for tuning.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from backend.config import PROJECT_ROOT
from backend.nlp import baseline
from backend.nlp.skill_extractor import HybridSkillExtractor
from backend.nlp.skill_taxonomy import get_taxonomy

logger = logging.getLogger(__name__)

GOLD_PATH = PROJECT_ROOT / "backend" / "evaluation" / "data" / "skill_extraction_gold.yaml"
RESULTS_PATH = PROJECT_ROOT / "backend" / "evaluation" / "results" / "skill_extraction.json"
REPORT_PATH = PROJECT_ROOT / "docs" / "evaluation" / "skill_extraction.md"
ORIGINAL_IT_TITLES = [
    "Web Developer", "Network Engineer", "Software Tester", "UX/UI Designer", "QA Analyst",
    "Network Administrator", "Software Engineer", "Network Security Specialist", "UI Developer",
    "Data Analyst", "Technical Writer", "Systems Administrator", "Database Administrator",
    "IT Support Specialist", "Software Developer", "Data Engineer", "Database Developer",
    "Systems Analyst", "Java Developer", "Front-End Engineer", "Back-End Developer",
    "Software Architect", "IT Manager", "Quality Assurance Analyst", "Front-End Developer",
    "Data Scientist", "QA Engineer", "Network Analyst", "Web Designer", "IT Administrator",
    "Business Analyst", "UX Researcher",
]
THRESHOLD_GRID = [round(x, 3) for x in np.arange(0.50, 0.951, 0.025)]


@dataclass
class GoldDoc:
    role: str
    split: str
    skills_field: set[str]
    full: set[str]
    skills_text: str = ""
    full_text: str = ""


def load_gold(path: Path = GOLD_PATH) -> tuple[list[GoldDoc], dict]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    docs = [
        GoldDoc(
            role=r["role"],
            split=r["split"],
            skills_field=set(r["skills_field"]),
            full=set(r["skills_field"]) | set(r["other_fields"]),
        )
        for r in data["roles"]
    ]
    return docs, data


def attach_texts(docs: list[GoldDoc], csv_path: Path) -> None:
    cols = ["Job Title", "Role", "Job Description", "skills", "Responsibilities"]
    df = pd.read_csv(csv_path, usecols=cols)
    df = df[df["Job Title"].isin(ORIGINAL_IT_TITLES)]
    by_role = df.drop_duplicates(["Role", "skills", "Job Description", "Responsibilities"])
    for d in docs:
        rows = by_role[by_role["Role"] == d.role]
        if rows.empty:
            raise ValueError(f"role not found in dataset: {d.role}")
        r = rows.iloc[0]
        d.skills_text = str(r["skills"])
        d.full_text = " \n".join(str(r[c]) for c in ("skills", "Job Description", "Responsibilities"))


def score(preds: list[set], golds: list[set]) -> dict:
    tp = sum(len(p & g) for p, g in zip(preds, golds))
    fp = sum(len(p - g) for p, g in zip(preds, golds))
    fn = sum(len(g - p) for p, g in zip(preds, golds))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4)}


def _baseline_preds(raw: list[list[str]]) -> list[set]:
    out = []
    for items in raw:
        mapped, unmapped = baseline.to_canonical(items)
        out.append(mapped | {f"__unmapped__:{u}" for u in set(unmapped)})
    return out


def run(csv_path: Path) -> dict:
    docs, gold_meta = load_gold()
    attach_texts(docs, csv_path)
    tax = get_taxonomy()
    splits = {"dev": [d for d in docs if d.split == "dev"], "test": [d for d in docs if d.split == "test"]}

    # ---------------------------------------------------------------- predictions
    raw_comma = {d.role: baseline.comma_split(d.skills_text) for d in docs}
    tfidf = baseline.tfidf_terms([d.skills_text for d in docs])
    raw_tfidf = {d.role: terms for d, terms in zip(docs, tfidf)}

    rule = HybridSkillExtractor(tax, use_context=False)
    ctx = HybridSkillExtractor(tax, use_context=True)

    from backend.nlp.semantic_matcher import SemanticSkillMatcher

    sem = SemanticSkillMatcher(tax, cache_dir=PROJECT_ROOT / "data" / "embeddings")

    def sem_candidates(text: str):
        matches = ctx.extract(text)
        base = {m.skill for m in matches}
        spans = [(m.start, m.end) for m in matches]
        extra = sem.match_text(text, exclude=spans, threshold=-1.0)
        return base, [(sk, sc, text[s:e]) for s, e, sk, sc in extra]

    sem_cache = {(d.role, f): sem_candidates(getattr(d, f)) for d in docs for f in ("skills_text", "full_text")}

    def sem_pred(d: GoldDoc, field: str, thr: float) -> set:
        base, extra = sem_cache[(d.role, field)]
        return base | {sk for sk, sc, _ in extra if sc >= thr}

    # ---------------------------------------------------------------- threshold tuning (dev only)
    curve = []
    for thr in THRESHOLD_GRID:
        m = score([sem_pred(d, "full_text", thr) for d in splits["dev"]], [d.full for d in splits["dev"]])
        curve.append({"threshold": thr, **m})
    best = max(curve, key=lambda r: (r["f1"], r["threshold"]))
    thr = best["threshold"]

    # ---------------------------------------------------------------- scoring
    systems_skills_field = {
        "original_comma_split": lambda d: _baseline_preds([raw_comma[d.role]])[0],
        "original_tfidf_terms": lambda d: _baseline_preds([raw_tfidf[d.role]])[0],
        "hybrid_rule": lambda d: rule.skills(d.skills_text),
        "hybrid_rule_context": lambda d: ctx.skills(d.skills_text),
        "hybrid_rule_context_semantic": lambda d: sem_pred(d, "skills_text", thr),
    }
    systems_full = {
        "hybrid_rule": lambda d: rule.skills(d.full_text),
        "hybrid_rule_context": lambda d: ctx.skills(d.full_text),
        "hybrid_rule_context_semantic": lambda d: sem_pred(d, "full_text", thr),
    }

    def evaluate(systems, gold_attr):
        out = {}
        for name, fn in systems.items():
            out[name] = {}
            for split, ds in splits.items():
                out[name][split] = score([fn(d) for d in ds], [getattr(d, gold_attr) for d in ds])
        return out

    results_sf = evaluate(systems_skills_field, "skills_field")
    results_full = evaluate(systems_full, "full")

    # ---------------------------------------------------------------- analysis on test
    final = systems_full["hybrid_rule_context_semantic"]
    by_cat_tp, by_cat_n = Counter(), Counter()
    errors = {"false_positives": [], "false_negatives": []}
    for d in splits["test"]:
        pred = final(d)
        for s in d.full:
            cat = tax.category_of(s) or "(not in taxonomy)"
            by_cat_n[cat] += 1
            by_cat_tp[cat] += s in pred
        errors["false_positives"] += [{"role": d.role, "skill": s} for s in sorted(pred - d.full)]
        errors["false_negatives"] += [{"role": d.role, "skill": s} for s in sorted(d.full - pred)]
    per_category = {
        c: {"gold": by_cat_n[c], "found": by_cat_tp[c], "recall": round(by_cat_tp[c] / by_cat_n[c], 4)}
        for c in sorted(by_cat_n, key=lambda c: -by_cat_n[c])
    }
    method_counts = Counter()
    for d in splits["test"]:
        best_per = HybridSkillExtractor.best_per_skill(ctx.extract(d.full_text))
        method_counts.update(m.method for m in best_per.values())
        base, extra = sem_cache[(d.role, "full_text")]
        method_counts["semantic"] += len({sk for sk, sc, _ in extra if sc >= thr} - base)
    semantic_examples = [
        {"role": d.role, "phrase": ph, "skill": sk, "score": round(sc, 3), "correct": sk in d.full}
        for d in splits["test"]
        for sk, sc, ph in sem_cache[(d.role, "full_text")][1]
        if sc >= thr and sk not in sem_cache[(d.role, "full_text")][0]
    ]

    uncovered = sorted({s for d in docs for s in d.full if s not in tax})
    return {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "gold": {
            "file": str(GOLD_PATH.relative_to(PROJECT_ROOT)),
            "review_status": gold_meta.get("review_status"),
            "documents": {k: len(v) for k, v in splits.items()},
            "labels_skills_field": {k: sum(len(d.skills_field) for d in v) for k, v in splits.items()},
            "labels_full_text": {k: sum(len(d.full) for d in v) for k, v in splits.items()},
            "labels_not_in_taxonomy": uncovered,
        },
        "taxonomy": {"skills": len(tax), "categories": len(tax.categories), "aliases": len(tax.alias_index)},
        "semantic": {"model": sem.model_name, "threshold": thr, "dev_curve": curve},
        "skills_field_only": results_sf,
        "full_text": results_full,
        "test_per_category_recall": per_category,
        "test_matches_by_method": dict(method_counts),
        "test_semantic_matches": semantic_examples,
        "test_errors": errors,
    }


# ---------------------------------------------------------------------- report


def _row(name: str, m: dict) -> str:
    return (f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
            f"{m['tp']} | {m['fp']} | {m['fn']} |")


LABELS = {
    "original_comma_split": "Original: comma split (notebook cell 21)",
    "original_tfidf_terms": "Original: TF-IDF unigram terms (cells 24–27)",
    "hybrid_rule": "Hybrid: rules only",
    "hybrid_rule_context": "Hybrid: rules + context",
    "hybrid_rule_context_semantic": "Hybrid: rules + context + semantic",
}


def write_report(res: dict, path: Path = REPORT_PATH) -> None:
    g = res["gold"]
    head = "| System | Precision | Recall | F1 | TP | FP | FN |\n|---|---|---|---|---|---|---|"
    lines = [
        "# Skill extraction evaluation",
        "",
        f"_Generated {res['generated_at']} by `python -m backend.evaluation.nlp_evaluation`. "
        "All numbers below are measured; nothing is estimated._",
        "",
        f"> **Gold standard status: `{g['review_status']}`.** Labels were drafted by the AI assistant "
        "that also built the taxonomy and extractor, which can bias results upwards. They need "
        "human review before these numbers are quoted as final.",
        "",
        "## Setup",
        "",
        f"* Corpus: the {sum(g['documents'].values())} distinct role texts of the original project's "
        "IT subset (Kaggle Job Description Dataset).",
        f"* Split: {g['documents']['dev']} dev / {g['documents']['test']} test documents "
        "(deterministic: `sha256(role) % 5 < 2` → test).",
        f"* Gold labels (skills field / full text): dev {g['labels_skills_field']['dev']} / "
        f"{g['labels_full_text']['dev']}, test {g['labels_skills_field']['test']} / {g['labels_full_text']['test']}.",
        f"* Taxonomy: {res['taxonomy']['skills']} skills, {res['taxonomy']['categories']} categories, "
        f"{res['taxonomy']['aliases']} aliases. Taxonomy changes were made from dev examples only; "
        f"{len(g['labels_not_in_taxonomy'])} test labels are not in the taxonomy and count as misses: "
        + ", ".join(g["labels_not_in_taxonomy"]) + ".",
        f"* Semantic layer: `{res['semantic']['model']}`, threshold **{res['semantic']['threshold']}** "
        "chosen by F1 on the dev split (full text).",
        "* Metrics: micro-averaged over (document, skill) pairs. Baseline outputs are mapped through the "
        "taxonomy (a generous advantage); strings that map to no skill count as false positives, because "
        "the original analysis counted them as skills.",
        "",
        "## Results: `skills` field only (what the original notebook analysed)",
        "",
        "### Test split (held out)",
        "",
        head,
        *[_row(LABELS[k], v["test"]) for k, v in res["skills_field_only"].items()],
        "",
        "### Dev split",
        "",
        head,
        *[_row(LABELS[k], v["dev"]) for k, v in res["skills_field_only"].items()],
        "",
        "## Results: full text (skills + description + responsibilities)",
        "",
        "The original method cannot read these fields, so only hybrid variants are shown.",
        "",
        "### Test split (held out)",
        "",
        head,
        *[_row(LABELS[k], v["test"]) for k, v in res["full_text"].items()],
        "",
        "### Dev split",
        "",
        head,
        *[_row(LABELS[k], v["dev"]) for k, v in res["full_text"].items()],
        "",
        "## Semantic threshold tuning (dev, full text)",
        "",
        "| Threshold | Precision | Recall | F1 |",
        "|---|---|---|---|",
        *[f"| {r['threshold']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |"
          for r in res["semantic"]["dev_curve"]],
        "",
        "## Test-split recall by category (final system, full text)",
        "",
        "| Category | Gold labels | Found | Recall |",
        "|---|---|---|---|",
        *[f"| {c} | {v['gold']} | {v['found']} | {v['recall']:.3f} |"
          for c, v in res["test_per_category_recall"].items()],
        "",
        "## Semantic-layer matches on the test split",
        "",
    ]
    sem = res["test_semantic_matches"]
    if sem:
        lines += ["| Role | Phrase | Mapped to | Score | Correct |", "|---|---|---|---|---|"]
        lines += [f"| {m['role']} | {m['phrase']} | {m['skill']} | {m['score']} | {'yes' if m['correct'] else 'no'} |"
                  for m in sem]
    else:
        lines.append("None at the chosen threshold.")
    run1_path = RESULTS_PATH.with_name("skill_extraction_run1.json")
    if run1_path.exists():
        r1 = json.loads(run1_path.read_text(encoding="utf-8"))
        lines += [
            "",
            "## Evaluation history",
            "",
            "The test split has been scored twice. **Run 1** used the first complete version of the "
            "taxonomy and extractor. Between runs, changes were made **only to fix error patterns observed "
            "on the dev split**: compound aliases that hid a second skill (now rejected by a taxonomy "
            "validation rule), over-generic single-word aliases ('accessibility', 'compliance', "
            "'reporting', 'frontend', 'backend'), verb forms ('troubleshoot', 'debug'), an exact-case form "
            "for 'IT support', and two dev gold labels where the written guidelines had not been applied. "
            "Because run 1 test errors were also seen, run 2 test figures may be slightly optimistic; "
            "run 1 is the strictest held-out estimate.",
            "",
            "| Run | Scope | System | Test P | Test R | Test F1 |",
            "|---|---|---|---|---|---|",
        ]
        for label, rr in (("1", r1), ("2 (current)", res)):
            for scope, sname in (("skills_field_only", "original_comma_split"),
                                 ("skills_field_only", "original_tfidf_terms"),
                                 ("skills_field_only", "hybrid_rule_context"),
                                 ("full_text", "hybrid_rule_context"),
                                 ("full_text", "hybrid_rule_context_semantic")):
                t = rr[scope][sname]["test"]
                lines.append(f"| {label} | {scope.replace('_', ' ')} | {LABELS[sname]} | "
                             f"{t['precision']:.3f} | {t['recall']:.3f} | {t['f1']:.3f} |")
    fp = res["test_errors"]["false_positives"]
    fn = res["test_errors"]["false_negatives"]
    lines += [
        "",
        "## Test-split errors (final system, full text)",
        "",
        f"**False positives ({len(fp)}):** " + ("; ".join(f"{e['role']} → {e['skill']}" for e in fp) or "none"),
        "",
        f"**False negatives ({len(fn)}):** " + ("; ".join(f"{e['role']} → {e['skill']}" for e in fn) or "none"),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path,
                        default=PROJECT_ROOT / "data/raw/kaggle_job_descriptions/job_descriptions.csv")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    res = run(args.csv)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    write_report(res)
    for scope in ("skills_field_only", "full_text"):
        for name, v in res[scope].items():
            t = v["test"]
            print(f"{scope:18s} {name:30s} test P={t['precision']:.3f} R={t['recall']:.3f} F1={t['f1']:.3f}")
    print("semantic threshold:", res["semantic"]["threshold"])


if __name__ == "__main__":
    main()
