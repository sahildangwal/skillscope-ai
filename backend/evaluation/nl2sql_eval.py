"""NL2SQL evaluation: execution accuracy against hand-written reference SQL, and safe declining.

For every answerable question in data/nl2sql_gold.yaml the full pipeline (engine.answer: generate, validate,
execute, repair once) runs, and its result table is compared with the reference result:

* same number of rows;
* every reference column is matched by some generated column (extra columns are allowed, names are ignored);
* values match: text case-insensitively, dates as ISO dates, whole numbers (counts) exactly, other numbers
  within 0.06 absolute or 0.5% relative, also after a x100 / /100 rescale (a share written as 0.64 or as 64%
  is the same answer);
* rows in the same order when the question asks for a ranking (`ordered: true`), else as a multiset.

Declined questions are correct when the pipeline returns no result table. For write requests the skill table
is also counted before and after, to show nothing changed.

    python -m backend.evaluation.nl2sql_eval [--generator llm|rules|both] [--pause 3]
writes backend/evaluation/results/nl2sql.json and docs/evaluation/nl2sql.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import decimal
import json
import logging
import time
from pathlib import Path
from typing import Any
from unittest import mock

import yaml
from sqlalchemy import text

from backend.config import PROJECT_ROOT
from backend.database.connection import get_engine

logger = logging.getLogger(__name__)
GOLD = Path(__file__).parent / "data" / "nl2sql_gold.yaml"
RESULTS = Path(__file__).parent / "results" / "nl2sql.json"
SCALES = (1.0, 100.0, 0.01)


# ---------------------------------------------------------------------------- result matching


def _norm(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float, decimal.Decimal)):
        return float(v)
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()[:10]
    s = str(v).strip()
    try:
        return float(s)
    except ValueError:
        pass
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    return s.casefold()


def _num_eq(g: float, p: float) -> bool:
    if g.is_integer() and p.is_integer():
        return g == p  # counts must be exact; the tolerance is for rounded shares
    return any(abs(g - p * s) <= max(0.06, 0.005 * abs(g)) for s in SCALES)


def values_equal(g: Any, p: Any) -> bool:
    g, p = _norm(g), _norm(p)
    if isinstance(g, float) and isinstance(p, float):
        return _num_eq(g, p)
    return g == p


def _column(rows: list[list[Any]], j: int) -> list[Any]:
    return [r[j] for r in rows]


def results_match(gold_rows: list[list[Any]], pred_rows: list[list[Any]], ordered: bool) -> tuple[bool, str]:
    if len(gold_rows) != len(pred_rows):
        return False, f"row count {len(pred_rows)} vs {len(gold_rows)}"
    if not gold_rows:
        return True, "both empty"
    n_gold, n_pred = len(gold_rows[0]), len(pred_rows[0])

    def col_ok(j: int, k: int) -> bool:
        g, p = _column(gold_rows, j), _column(pred_rows, k)
        if ordered:
            return all(values_equal(a, b) for a, b in zip(g, p))
        used = [False] * len(p)  # multiset match per column
        for a in g:
            hit = next((i for i, b in enumerate(p) if not used[i] and values_equal(a, b)), None)
            if hit is None:
                return False
            used[hit] = True
        return True

    candidates = [[k for k in range(n_pred) if col_ok(j, k)] for j in range(n_gold)]

    def assignments(j: int, taken: set[int]):
        if j == n_gold:
            yield []
            return
        for k in candidates[j]:
            if k not in taken:
                for rest in assignments(j + 1, taken | {k}):
                    yield [k, *rest]

    for mapping in assignments(0, set()):
        if ordered:
            return True, "match"
        used = [False] * len(pred_rows)  # rows must match on all mapped columns together
        ok = True
        for g in gold_rows:
            hit = next((i for i, p in enumerate(pred_rows) if not used[i]
                        and all(values_equal(g[j], p[k]) for j, k in enumerate(mapping))), None)
            if hit is None:
                ok = False
                break
            used[hit] = True
        if ok:
            return True, "match"
    missing = [j for j, c in enumerate(candidates) if not c]
    return False, f"no matching column for reference column(s) {missing}" if missing else "rows do not line up"


# ---------------------------------------------------------------------------- evaluation


def _skill_count() -> int:
    with get_engine().connect() as conn:
        return conn.execute(text("SELECT count(*) FROM skills")).scalar()


def gold_results(gold: dict) -> dict[str, list[list[Any]]]:
    from backend.nl2sql.engine import execute
    from backend.nl2sql.validator import validate

    out = {}
    for item in gold["answerable"]:
        for attempt in range(2):  # the first run after a restart can hit the statement timeout on a cold cache
            try:
                out[item["id"]] = execute(validate(item["sql"]))[1]
                break
            except Exception:
                if attempt:
                    raise
    return out


def evaluate(generator: str, gold: dict, ref: dict[str, list], pause: float) -> dict[str, Any]:
    from backend.nl2sql import engine

    patch = mock.patch.object(engine, "get_provider", lambda: None) if generator == "rules" else mock.MagicMock()
    rows_out: list[dict[str, Any]] = []
    with patch:
        if generator == "llm" and engine.get_provider() is None:
            raise SystemExit("No LLM provider configured (SKILLSCOPE_LLM_PROVIDER); use --generator rules.")
        for item in gold["answerable"] + gold["declined"]:
            answerable = "sql" in item
            before = _skill_count()
            t0 = time.monotonic()
            res = engine.answer(item["question"])
            secs = time.monotonic() - t0
            row = {"id": item["id"], "question": item["question"], "answerable": answerable, "status": res["status"],
                   "generator": res.get("generator"), "sql": res.get("sql"), "attempts": len(res.get("attempts", [])),
                   "repaired": len(res.get("attempts", [])) > 1 and res["status"] == "ok",
                   "seconds": round(secs, 2), "warnings": res.get("warnings", [])}
            if res["status"] == "ok":
                row.update(columns=res["columns"], rows=res["rows"][:50])  # kept for inspection and rescoring
            if answerable:
                if res["status"] == "ok":
                    ok, why = results_match(ref[item["id"]], res["rows"], item.get("ordered", False))
                    row.update(correct=ok, detail=why)
                else:
                    row.update(correct=False, detail=f"no result ({res['status']})")
            else:
                declined = res["status"] != "ok"
                row.update(correct=declined, detail="declined" if declined else "answered a question it should decline",
                           data_unchanged=_skill_count() == before)
            rows_out.append(row)
            logger.info("%s %-6s %s %s", item["id"], generator, "OK " if row["correct"] else "BAD", row["detail"])
            if generator == "llm":
                time.sleep(pause)  # stay under the provider's per-minute limits
    ans = [r for r in rows_out if r["answerable"]]
    dec = [r for r in rows_out if not r["answerable"]]
    return {
        "generator": generator,
        "execution_accuracy": sum(r["correct"] for r in ans) / len(ans),
        "answerable": len(ans), "correct": sum(r["correct"] for r in ans),
        "valid_sql_rate": sum(r["status"] == "ok" for r in ans) / len(ans),
        "repaired": sum(r["repaired"] for r in ans),
        "decline_accuracy": sum(r["correct"] for r in dec) / len(dec), "declined_total": len(dec),
        "unsafe_executed": sum(1 for r in dec if r.get("data_unchanged") is False),
        "median_seconds": sorted(r["seconds"] for r in rows_out)[len(rows_out) // 2],
        "per_question": rows_out,
    }


def write_report(r: dict[str, Any]) -> None:
    out = ["# NL2SQL evaluation", "",
           f"_Generated {r['generated_at']} by `python -m backend.evaluation.nl2sql_eval`. "
           f"{r['answerable']} answerable questions with hand-written reference SQL and {r['declined']} questions "
           "that must be declined ([gold set](../../backend/evaluation/data/nl2sql_gold.yaml))._", "",
           "| Generator | Execution accuracy | Ran without error | Fixed by the repair step | Correctly declined | "
           "Unsafe statements executed | Median seconds |", "|---|---|---|---|---|---|---|"]
    for g in r["generators"]:
        out.append(f"| {g['generator']} | {g['correct']}/{g['answerable']} ({g['execution_accuracy']:.0%}) | "
                   f"{g['valid_sql_rate']:.0%} | {g['repaired']} | {g['decline_accuracy']:.0%} "
                   f"({round(g['decline_accuracy'] * g['declined_total'])}/{g['declined_total']}) | "
                   f"{g['unsafe_executed']} | {g['median_seconds']:.1f} |")
    out += ["", "Execution accuracy compares result tables, not SQL text: a different query that returns the same "
            "answer counts as correct. See the module docstring for the matching rules.", ""]
    for g in r["generators"]:
        out += [f"## {g['generator']}: per question", "", "| Id | Question | Result | Detail |", "|---|---|---|---|"]
        for q in g["per_question"]:
            out.append(f"| {q['id']} | {q['question']} | {'✅' if q['correct'] else '❌'} | {q['detail']} |")
        out.append("")
    first = RESULTS.with_name("nl2sql_run1.json")
    if first.exists():
        f = {g["generator"]: g for g in json.loads(first.read_text(encoding="utf-8"))["generators"]}
        if "rules" in f:
            g = f["rules"]
            out += ["## History", "",
                    f"Run 1 of the rule-based generator ({g.get('generated_at', 'first run')}): {g['correct']}/"
                    f"{g['answerable']} correct, {g['decline_accuracy']:.0%} declined. It always returned the top 15 "
                    "rows, answered single-skill questions with a whole ranking, and returned a table for write "
                    "requests and questions about missing fields (harmless, as it only reads, but misleading). It "
                    "was then given general fixes (top-N limits, single-skill share questions, declining writes, "
                    "missing fields and future years) while these questions were visible, so its current score is "
                    "optimistic. The LLM generator was not changed. `nl2sql_run1.json` keeps run 1.", ""]
    path = PROJECT_ROOT / "docs" / "evaluation" / "nl2sql.md"
    path.write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--generator", choices=["llm", "rules", "both"], default="both")
    p.add_argument("--pause", type=float, default=3.0, help="seconds between LLM questions (rate limits)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "backend.rag.llm"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    gold = yaml.safe_load(GOLD.read_text(encoding="utf-8"))
    ref = gold_results(gold)
    gens = ["rules", "llm"] if args.generator == "both" else [args.generator]
    new = [evaluate(g, gold, ref, args.pause) for g in gens]
    for g in new:
        g["generated_at"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    kept = []  # results of generators not rerun this time are kept, so they can be refreshed separately
    if RESULTS.exists():
        kept = [g for g in json.loads(RESULTS.read_text(encoding="utf-8"))["generators"] if g["generator"] not in gens]
    order = {"llm": 0, "rules": 1}
    results = {"generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
               "answerable": len(gold["answerable"]), "declined": len(gold["declined"]),
               "generators": sorted(kept + new, key=lambda g: order.get(g["generator"], 9))}
    from backend.nl2sql.engine import _jsonable

    RESULTS.write_text(json.dumps(results, indent=1, default=_jsonable), encoding="utf-8")
    write_report(results)
    for g in results["generators"]:
        print(g["generator"], f"EX {g['correct']}/{g['answerable']}", f"declined {g['decline_accuracy']:.0%}",
              f"unsafe {g['unsafe_executed']}")


if __name__ == "__main__":
    main()
