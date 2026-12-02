"""AI assistant evaluation: question understanding, grounded answers and refusals.

For each question in data/assistant_gold.yaml the full chat pipeline runs (parse, SQL facts, hybrid
retrieval, LLM answer, verification). Measured:

* understanding: intent, roles and skills parsed exactly as labelled (sets, order ignored);
* answered: in-scope questions with confidence other than "insufficient";
* LLM answer accepted: the LLM's answer passed verification. Otherwise the assistant shows its template
  answer built from the same facts, which is also counted;
* final answer verified: every number in the answer shown matches a computed fact or retrieved passage,
  every citation exists, and facts are cited (backend/rag/citations.py);
* refusals: out-of-scope questions answered with confidence "insufficient".

The verification is the system's own check, applied to every answer shown; this script reports how often it
passes. It does not judge whether the prose is helpful.

    python -m backend.evaluation.assistant_eval [--pause 4]
writes backend/evaluation/results/assistant.json and docs/evaluation/assistant.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from backend.config import PROJECT_ROOT

logger = logging.getLogger(__name__)
GOLD = Path(__file__).parent / "data" / "assistant_gold.yaml"
RESULTS = Path(__file__).parent / "results" / "assistant.json"


def run(pause: float) -> dict[str, Any]:
    from backend.rag.assistant import chat
    from backend.rag.llm import provider_info

    gold = yaml.safe_load(GOLD.read_text(encoding="utf-8"))
    rows = []
    for kind in ("in_scope", "out_of_scope"):
        for item in gold[kind]:
            t0 = time.monotonic()
            r = chat(item["question"])
            secs = time.monotonic() - t0
            q = r["query"]
            cit = r.get("citations") or {}
            verified = bool(cit) and not cit.get("invalid_citations") and not cit.get("unverified_numbers") \
                and not cit.get("uncited")
            row = {"id": item["id"], "kind": kind, "question": item["question"], "confidence": r["confidence"]["level"],
                   "answer_mode": r["answer_mode"], "verified": verified, "citations": len(cit.get("cited", [])),
                   "facts": len(r["analysis"].get("facts", [])), "evidence": len(r["evidence"]),
                   "warnings": r["warnings"], "seconds": round(secs, 2), "answer": r["answer"]}
            if kind == "in_scope":
                row.update(parsed={"intent": q["intent"], "roles": q.get("roles", []), "skills": q.get("skills", [])},
                           intent_ok=q["intent"] == item["intent"],
                           roles_ok=set(q.get("roles", [])) == set(item["roles"]),
                           skills_ok=set(q.get("skills", [])) == set(item["skills"]),
                           answered=r["confidence"]["level"] != "insufficient")
            else:
                row["refused"] = r["confidence"]["level"] == "insufficient"
            rows.append(row)
            logger.info("%s %s %s %s", item["id"], row["confidence"], row["answer_mode"],
                        "verified" if verified else "NOT verified")
            if r["answer_mode"] == "llm" or r["warnings"]:
                time.sleep(pause)
    ins = [r for r in rows if r["kind"] == "in_scope"]
    out = [r for r in rows if r["kind"] == "out_of_scope"]
    answered = [r for r in ins if r["answered"]]
    return {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "provider": provider_info(),
        "in_scope": len(ins), "out_of_scope": len(out),
        "understanding": {"intent": float(np.mean([r["intent_ok"] for r in ins])),
                          "roles": float(np.mean([r["roles_ok"] for r in ins])),
                          "skills": float(np.mean([r["skills_ok"] for r in ins])),
                          "all_three": float(np.mean([r["intent_ok"] and r["roles_ok"] and r["skills_ok"]
                                                      for r in ins]))},
        "answered": len(answered) / len(ins),
        "llm_answer_accepted": float(np.mean([r["answer_mode"] == "llm" for r in answered])) if answered else 0.0,
        "final_answer_verified": float(np.mean([r["verified"] for r in answered])) if answered else 0.0,
        "mean_citations": float(np.mean([r["citations"] for r in answered])) if answered else 0.0,
        "refusal_accuracy": float(np.mean([r["refused"] for r in out])),
        "median_seconds": float(np.median([r["seconds"] for r in rows])),
        "per_question": rows,
    }


def write_report(r: dict[str, Any]) -> None:
    u = r["understanding"]
    out = ["# AI assistant evaluation", "",
           f"_Generated {r['generated_at']} by `python -m backend.evaluation.assistant_eval` with "
           f"{r['provider'].get('provider')} ({r['provider'].get('model')}). {r['in_scope']} in-scope and "
           f"{r['out_of_scope']} out-of-scope questions ([gold set](../../backend/evaluation/data/assistant_gold.yaml))._",
           "", "| Measure | Result |", "|---|---|",
           f"| Question understood (intent, roles and skills all correct) | {u['all_three']:.0%} |",
           f"| … intent / roles / skills | {u['intent']:.0%} / {u['roles']:.0%} / {u['skills']:.0%} |",
           f"| In-scope questions answered | {r['answered']:.0%} |",
           f"| LLM answer passed verification (else the template answer is shown) | {r['llm_answer_accepted']:.0%} |",
           f"| Answer shown is verified (numbers traceable, citations valid) | {r['final_answer_verified']:.0%} |",
           f"| Citations per answer (mean) | {r['mean_citations']:.1f} |",
           f"| Out-of-scope questions declined | {r['refusal_accuracy']:.0%} |",
           f"| Median seconds per question | {r['median_seconds']:.1f} |", "",
           "Verification is the system's own check (backend/rag/citations.py): it does not judge whether the "
           "prose is helpful, only that its numbers and citations trace back to data.", "",
           "## Per question", "", "| Id | Question | Parsed correctly | Confidence | Answer | Verified |",
           "|---|---|---|---|---|---|"]
    for q in r["per_question"]:
        parsed = ("✅" if q["intent_ok"] and q["roles_ok"] and q["skills_ok"] else
                  "❌ " + json.dumps(q["parsed"])) if q["kind"] == "in_scope" else "–"
        out.append(f"| {q['id']} | {q['question']} | {parsed} | {q['confidence']} | {q['answer_mode']} | "
                   f"{'✅' if q['verified'] else '❌'} |")
    out.append("")
    first = RESULTS.with_name("assistant_run1.json")
    if first.exists() and first.read_bytes() != RESULTS.read_bytes():
        f = json.loads(first.read_text(encoding="utf-8"))
        bad = [q["id"] for q in f["per_question"]
               if (q["kind"] == "in_scope" and not (q["intent_ok"] and q["roles_ok"] and q["skills_ok"]))
               or (q["kind"] == "out_of_scope" and not q["refused"])]
        out += ["## History", "",
                f"Run 1 ({f['generated_at']}): {f['understanding']['all_three']:.0%} of questions understood, "
                f"{f['refusal_accuracy']:.0%} of out-of-scope questions declined (failures: {', '.join(bad)}). "
                "Two parser bugs caused them: a skill that is also an English word (Excel) was not recognised "
                "without a technology cue word, and occupations without a tech job suffix (pastry chef, airline "
                "pilots) were not detected as unknown roles, so general statistics were shown. Both were fixed in "
                "general form and the same questions rerun, so the results above are optimistic; "
                "`assistant_run1.json` keeps run 1.", ""]
    (PROJECT_ROOT / "docs" / "evaluation" / "assistant.md").write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pause", type=float, default=4.0, help="seconds between LLM calls (rate limits)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "sentence_transformers", "backend.vector_store", "faiss"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    r = run(args.pause)
    RESULTS.write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    write_report(r)
    print(json.dumps({k: v for k, v in r.items() if k != "per_question"}, indent=1, default=str))


if __name__ == "__main__":
    main()
