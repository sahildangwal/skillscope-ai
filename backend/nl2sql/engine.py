"""Natural language -> validated SQL -> results -> chart -> explanation.

1. Generate SQL: the LLM gets the schema description and examples. Without an
   LLM, a rule-based generator covers common question shapes (top skills,
   skill share by role, monthly trend, role comparison, skill pairs).
2. Validate (validator.py). On failure, the error goes back to the LLM for one
   repair attempt.
3. Execute on the read-only engine: SELECT-only role, read-only transaction,
   statement timeout. A database error also gets one repair attempt.
4. Visualise: a chart type is inferred from the result's column types.
5. Explain: the LLM summarises the rows. Every number in the explanation must
   appear in the result, otherwise a template summary is used.
"""

from __future__ import annotations

import datetime as dt
import decimal
import logging
import re
import time
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from backend.database.connection import get_readonly_engine
from backend.nl2sql.schema import FEW_SHOT, SCHEMA_DOC
from backend.nl2sql.validator import UnsafeSQL, ValidatedSQL, validate
from backend.rag.citations import NUMBER
from backend.rag.llm import LLMUnavailable, get_provider, provider_info

logger = logging.getLogger(__name__)

NL2SQL_TIMEOUT = "30s"
UNMAPPED = re.compile(r"\b(countr|compan|employer|job titles?|remote|work type|salar|city|cities|locat)", re.I)
# The rule generator answers only questions it fully understands. These need data that does not exist
# (pay, applicants, the future), touch the server, or ask for a change: decline rather than answer another question.
DECLINE = re.compile(r"\b(delete|drop|insert|update|truncate|alter|grant|revoke|create table|version|current user|"
                     r"password|pay|wages?|applicants?|candidates?|applied|hired|will|forecast|predict|future)\b", re.I)
TOP_N = re.compile(r"\b(?:top|first|which|the|show|list)\s+(\d{1,3})\b(?!\s*%)|\b(\d{1,3})\s+(?:most|top|largest|"
                   r"biggest|leading)\b", re.I)


def _limit(question: str, default: int = 15) -> int:
    m = TOP_N.search(question)
    n = int(m.group(1) or m.group(2)) if m else default
    return max(1, min(n, 200))

GEN_SYSTEM = f"""You translate questions about technology job postings into ONE PostgreSQL SELECT query.

{SCHEMA_DOC}
Rules:
- Output only the SQL inside one ```sql code block. No explanation.
- One SELECT statement. Never modify data. Use only the views above (no schema prefix needed).
- In skill_stats / yearly_skill_stats / monthly_skill_stats ALWAYS filter role: role IS NULL for "all roles",
  or role = '...' for one role. Rows for every role and an all-roles row coexist.
- Always filter by dataset. Default to dataset = 'real'. The real dataset covers 2023 ONLY. If the question
  mentions 2021 or 2022, compares years, or asks about a role the real dataset lacks, use
  dataset = 'original_synthetic' ONLY, and include a column or alias making clear it is synthetic.
  Never use both datasets in one query.
- "Grown"/"declined"/"trend" questions on real data: compare monthly shares within 2023 (first vs last month)
  using monthly_skill_stats.
- Give columns readable aliases. Express shares as percentages rounded to 1 decimal.
- Return at most 50 rows, ordered meaningfully.
- If the question cannot be answered with these views, output: SELECT 'cannot answer: <reason>' AS message
"""

EXPLAIN_SYSTEM = """You explain the result of a database query about job postings to a non-technical reader.
Use 2-4 sentences. Only state numbers that appear exactly in the RESULT rows (same digits and decimals).
Never calculate new numbers. Mention the dataset (real 2023 postings or the synthetic original dataset).
If the result is empty or says it cannot answer, say what is missing.
If the data is from the synthetic original dataset, say that it is synthetic and shows no real market change."""


def _jsonable(v: Any) -> Any:
    if isinstance(v, decimal.Decimal):
        return int(v) if v == v.to_integral_value() else float(v)
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    return v


def _extract_sql(text_: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.+?)```", text_, re.S | re.I)
    if m:
        return m.group(1).strip()
    return re.sub(r"^```(?:sql)?\s*", "", text_.strip(), flags=re.I).strip()  # unclosed fence


# ---------------------------------------------------------------------------- generation


def generate_llm(question: str, provider, previous: str | None = None, error: str | None = None) -> str:
    shots = []
    for q, sql in FEW_SHOT:
        shots += [{"role": "user", "content": q}, {"role": "assistant", "content": f"```sql\n{sql}\n```"}]
    msg = question
    if previous and error:
        msg = (f"{question}\n\nYour previous SQL was rejected:\n```sql\n{previous}\n```\nError: {error}\n"
               "Write a corrected query.")
    out = provider.complete(GEN_SYSTEM, [*shots, {"role": "user", "content": msg}], max_tokens=1500).text
    return _extract_sql(out)


def generate_rules(question: str) -> str | None:
    """Local-mode generator built on the assistant's deterministic parser."""
    from backend.rag.query_processor import REAL, parse

    if UNMAPPED.search(question) or DECLINE.search(question):
        return None  # needs the LLM, data that does not exist, or a change: do not answer a different question
    pq = parse(question)
    if not pq.in_scope or pq.role_unresolved:
        return None
    if any(y > 2023 for y in pq.years):
        return None  # no data after 2023
    limit = _limit(question)
    ds = "real" if pq.source == REAL else "original_synthetic"
    role = pq.roles[0] if pq.roles else None

    def q(s: str) -> str:
        return "'" + s.replace("'", "''") + "'"

    role_clause = f"role = {q(role)}" if role else "role IS NULL"
    year = pq.years[-1] if pq.years else None
    if pq.intent == "compare_roles" and len(pq.roles) >= 2:
        roles = ", ".join(q(r) for r in pq.roles[:3])
        return (f"SELECT skill, role, ROUND(100 * share_of_postings_listing_skills, 1) AS pct_of_postings\n"
                f"FROM skill_stats\nWHERE dataset = '{ds}' AND role IN ({roles})\n"
                f"AND skill IN (SELECT skill FROM skill_stats WHERE dataset = '{ds}' AND role IN ({roles})\n"
                f"  ORDER BY postings DESC LIMIT 12)\nORDER BY skill, role")
    if pq.intent in ("skill_trend",) and pq.skills:
        return (f"SELECT month, skill, ROUND(100 * share_of_postings_listing_skills, 2) AS pct_of_postings\n"
                f"FROM monthly_skill_stats\nWHERE dataset = '{ds}' AND {role_clause} "
                f"AND skill IN ({', '.join(q(s) for s in pq.skills[:4])})\nORDER BY month, skill")
    if pq.intent == "associated" and pq.skills:
        s = q(pq.skills[0])
        return (f"SELECT CASE WHEN skill_a = {s} THEN skill_b ELSE skill_a END AS skill, postings\n"
                f"FROM skill_pairs\nWHERE dataset = '{ds}' AND (skill_a = {s} OR skill_b = {s})\n"
                f"ORDER BY postings DESC\nLIMIT {limit}")
    if pq.skills and role and pq.intent in ("skill_demand", "compare_skills"):
        return (f"SELECT skill, postings, ROUND(100 * share_of_postings_listing_skills, 1) AS pct_of_postings\n"
                f"FROM skill_stats\nWHERE dataset = '{ds}' AND {role_clause} "
                f"AND skill IN ({', '.join(q(s) for s in pq.skills[:4])})\nORDER BY postings DESC")
    if pq.skills and not role and pq.intent in ("skill_demand", "compare_skills"):
        return (f"SELECT role, skill, ROUND(100 * share_of_postings_listing_skills, 1) AS pct_of_postings\n"
                f"FROM skill_stats\nWHERE dataset = '{ds}' AND role IS NOT NULL "
                f"AND skill IN ({', '.join(q(s) for s in pq.skills[:4])})\nORDER BY skill, pct_of_postings DESC")
    if pq.intent in ("top_skills", "skill_demand", "compare_skills"):
        view, ycl = ("yearly_skill_stats", f" AND year = {year}") if year else ("skill_stats", "")
        cat = f" AND category = {q(pq.categories[0])}" if pq.categories else ""
        return (f"SELECT skill, postings, ROUND(100 * share_of_postings_listing_skills, 1) AS pct_of_postings\n"
                f"FROM {view}\nWHERE dataset = '{ds}' AND {role_clause}{ycl}{cat}\nORDER BY postings DESC\nLIMIT {limit}")
    return None


# ---------------------------------------------------------------------------- execution


def execute(v: ValidatedSQL) -> tuple[list[str], list[list[Any]]]:
    with get_readonly_engine().connect() as conn:
        conn.execute(text(f"SET LOCAL statement_timeout = '{NL2SQL_TIMEOUT}'"))  # our own constant, not user input
        res = conn.exec_driver_sql(v.sql, v.params)
        cols = list(res.keys())
        rows = [[_jsonable(x) for x in r] for r in res.fetchall()]
        conn.rollback()
    return cols, rows


def infer_chart(cols: list[str], rows: list[list[Any]]) -> dict[str, Any] | None:
    if not rows or len(cols) < 2:
        return None
    sample = rows[0]
    num_idx = [i for i, v in enumerate(sample) if isinstance(v, (int, float)) and not isinstance(v, bool)]
    date_idx = [i for i, v in enumerate(sample) if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v)]
    text_idx = [i for i, v in enumerate(sample) if isinstance(v, str) and i not in date_idx]
    if not num_idx:
        return None
    y = num_idx[-1]  # last numeric column: usually the share or the count of interest
    if date_idx:
        series = text_idx[0] if text_idx else None
        return {"type": "line", "x": cols[date_idx[0]], "y": cols[y], "series": cols[series] if series is not None else None}
    if len(text_idx) >= 2:
        return {"type": "grouped_bar", "x": cols[text_idx[0]], "series": cols[text_idx[1]], "y": cols[y]}
    if text_idx:
        return {"type": "bar", "x": cols[text_idx[0]], "y": cols[y]}
    return None


def _verify_explanation(explanation: str, question: str, rows: list[list[Any]]) -> list[str]:
    allowed: set[float] = set()
    for r in rows:
        for v in r:
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                allowed.add(float(v))
                allowed.add(round(float(v) * 100, 1))  # a fraction shown as a percentage
            elif isinstance(v, str):
                for m in NUMBER.finditer(v):
                    allowed.add(float(m.group(1).replace(",", "")))
    for m in NUMBER.finditer(question):
        allowed.add(float(m.group(1).replace(",", "")))
    bad = []
    for m in NUMBER.finditer(explanation):
        raw = m.group(1)
        try:
            val = float(raw.replace(",", "").replace("−", "-"))
        except ValueError:
            continue
        tol = 0.05 if "." in raw else 0.5
        if (val.is_integer() and (0 <= val <= 12 or 1990 <= val <= 2035)) or any(abs(val - a) <= tol for a in allowed):
            continue
        bad.append(raw + m.group(2))
    return bad


def _template_explanation(cols: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "The query returned no rows."
    if cols == ["message"]:
        return str(rows[0][0])
    head = "; ".join(", ".join(f"{c} {v}" for c, v in zip(cols, r)) for r in rows[:3])
    return f"The query returned {len(rows)} row{'s' if len(rows) != 1 else ''}. First rows: {head}."


# ---------------------------------------------------------------------------- orchestration


def answer(question: str) -> dict[str, Any]:
    t0 = time.monotonic()
    provider = get_provider()
    attempts: list[dict[str, Any]] = []
    warnings: list[str] = []
    generator = "llm" if provider else "rules"
    sql: str | None = None
    try:
        sql = generate_llm(question, provider) if provider else generate_rules(question)
    except LLMUnavailable as exc:
        warnings.append(f"LLM unavailable ({exc}); using the rule-based SQL generator.")
        generator = "rules"
        sql = generate_rules(question)
    if not sql:
        return {"question": question, "status": "unsupported", "generator": generator, "attempts": attempts,
                "message": "This question could not be turned into SQL. Try naming a role, a skill or a year.",
                "provider": provider_info(), "warnings": warnings}

    validated: ValidatedSQL | None = None
    cols: list[str] = []
    rows: list[list[Any]] = []
    for attempt in range(2):
        try:
            validated = validate(sql)
            cols, rows = execute(validated)
            attempts.append({"sql": sql, "status": "ok"})
            break
        except (UnsafeSQL, DBAPIError) as exc:
            reason = str(exc) if isinstance(exc, UnsafeSQL) else str(exc.orig).splitlines()[0][:300]
            kind = "rejected by validator" if isinstance(exc, UnsafeSQL) else "database error"
            attempts.append({"sql": sql, "status": kind, "error": reason})
            validated = None
            if attempt == 1 or generator != "llm":
                break
            try:
                sql = generate_llm(question, provider, previous=sql, error=f"{kind}: {reason}")
            except LLMUnavailable as exc2:
                warnings.append(f"LLM unavailable for the repair attempt ({exc2}).")
                break

    if validated is None:
        return {"question": question, "status": "failed", "generator": generator, "attempts": attempts,
                "message": "No safe, working query could be produced for this question.",
                "provider": provider_info(), "warnings": warnings,
                "elapsed_seconds": round(time.monotonic() - t0, 2)}

    if cols == ["message"] and rows and str(rows[0][0]).lower().startswith("cannot answer"):
        return {"question": question, "status": "cannot_answer", "generator": generator, "attempts": attempts,
                "message": str(rows[0][0]).split(":", 1)[-1].strip().capitalize() + ".",
                "sql": validated.display_sql, "provider": provider_info(), "warnings": warnings,
                "elapsed_seconds": round(time.monotonic() - t0, 2)}
    explanation_mode = "template"
    explanation = _template_explanation(cols, rows)
    if provider and rows and cols != ["message"]:
        shown = rows[:30]
        table = "\n".join([" | ".join(cols)] + [" | ".join(str(v) for v in r) for r in shown])
        try:
            text_ = provider.complete(EXPLAIN_SYSTEM, [{"role": "user", "content":
                                      f"QUESTION: {question}\n\nSQL:\n{validated.display_sql}\n\nRESULT:\n{table}"}],
                                      max_tokens=400).text
            bad = _verify_explanation(text_, question, shown)
            if bad:
                warnings.append(f"The LLM explanation used numbers not in the result ({', '.join(bad)}); "
                                "showing a plain summary instead.")
            else:
                explanation, explanation_mode = text_, "llm"
        except LLMUnavailable as exc:
            warnings.append(f"LLM unavailable for the explanation ({exc}).")

    return {
        "question": question, "status": "ok", "generator": generator, "provider": provider_info(),
        "sql": validated.display_sql, "executed_sql": validated.sql, "params": validated.params,
        "checks": validated.checks, "tables": validated.tables, "attempts": attempts,
        "columns": cols, "rows": rows, "row_count": len(rows), "truncated": len(rows) >= 200,
        "chart": infer_chart(cols, rows), "explanation": explanation, "explanation_mode": explanation_mode,
        "warnings": warnings, "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
