"""Static validation of generated SQL before it reaches the database.

The SQL is parsed into a syntax tree with sqlglot (PostgreSQL dialect) and
checked structurally, never with regular expressions on the raw text:

* exactly one statement, and it is a query (SELECT / UNION / WITH ... SELECT);
* no data-changing or schema node anywhere in the tree (INSERT, UPDATE, DELETE,
  MERGE, CREATE, DROP, ALTER, TRUNCATE, GRANT, COPY, SELECT ... INTO, SET, ...),
  including inside CTEs and subqueries;
* every table is one of the allow-listed ``nl2sql`` views (CTE names excepted);
* no denied function (sleep, file and large-object access, settings, dblink, ...);
* a row limit of at most ``MAX_ROWS`` is applied.

Then string literals are lifted out into bound parameters, so text values reach
PostgreSQL as parameters, not as text spliced into SQL.

This is one layer of four. The others are the SELECT-only database role, a
forced read-only transaction, and a statement timeout.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

ALLOWED_TABLES = frozenset({"postings", "posting_skills", "skills", "monthly_skill_stats", "yearly_skill_stats",
                            "skill_stats", "skill_pairs"})
ALLOWED_SCHEMAS = frozenset({"", "nl2sql"})
MAX_ROWS = 200

FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = tuple(
    t for t in (
        getattr(exp, n, None) for n in (
            "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "AlterTable", "TruncateTable",
            "Grant", "Revoke", "Copy", "Into", "Set", "Command", "Transaction", "Commit", "Rollback",
            "LoadData", "Use", "Pragma", "Analyze", "Describe", "Lock",
        )
    ) if t is not None
)
# Allow-list: only these function node types may appear. Anything else (pg_sleep,
# version(), file/large-object access, settings, dblink, ...) is rejected.
ALLOWED_FUNCTIONS = frozenset({
    "Abs", "Avg", "Case", "Cast", "TryCast", "Ceil", "Coalesce", "Concat", "Corr", "Count", "CurrentDate",
    "DateFromParts", "DenseRank", "Extract", "FirstValue", "LastValue", "Floor", "Greatest", "GroupConcat", "If",
    "Initcap", "Lag", "Lead", "Least", "Length", "Ln", "Lower", "Max", "Min", "Mode", "Ntile", "Nullif",
    "PercentileCont", "PercentileDisc", "Pow", "Rank", "PercentRank", "CumeDist", "RegrSlope", "Replace", "Round",
    "RowNumber", "SplitPart", "Sqrt", "Stddev", "StddevPop", "StddevSamp", "Variance", "StrPosition", "StrToDate",
    "Substring", "Sum", "TimeToStr", "TimestampTrunc", "DateTrunc", "Trim", "Trunc", "Upper", "ArrayAgg",
    "Filter", "Div", "SafeDivide", "Sign", "Log", "Exp", "Left", "Right",
})
ALLOWED_ANONYMOUS = frozenset({"date_part", "to_char", "to_date", "make_date", "char_length", "btrim", "ltrim",
                               "rtrim", "width_bucket", "string_agg"})


STATS_VIEWS = frozenset({"skill_stats", "yearly_skill_stats", "monthly_skill_stats"})


class UnsafeSQL(ValueError):
    """The SQL was rejected; ``reason`` is safe to show to users and to the LLM."""


@dataclass
class ValidatedSQL:
    sql: str  # executable SQL with :p1, :p2 ... placeholders
    params: dict[str, object]
    display_sql: str  # pretty SQL with the literal values, for showing to the user
    tables: list[str]
    checks: list[str] = field(default_factory=list)  # human-readable list of checks passed


def _function_name(node: exp.Expression) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    return (node.sql_name() if hasattr(node, "sql_name") else type(node).__name__).lower()


def validate(sql: str, max_rows: int = MAX_ROWS) -> ValidatedSQL:
    text = sql.strip().rstrip(";").strip()
    if not text:
        raise UnsafeSQL("empty query")
    try:
        statements = [s for s in sqlglot.parse(text, read="postgres") if s is not None]
    except ParseError as exc:
        raise UnsafeSQL(f"could not parse the SQL: {str(exc).splitlines()[0][:200]}") from None
    if len(statements) != 1:
        raise UnsafeSQL(f"exactly one statement is allowed (found {len(statements)})")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise UnsafeSQL(f"only SELECT queries are allowed (found {type(tree).__name__.upper()})")

    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeSQL(f"{type(node).__name__.upper()} is not allowed; queries must be read-only")
        # Operators (AND, OR, NOT, =, <, +, ...) are also Func nodes in sqlglot: not functions.
        if isinstance(node, exp.Func) and not isinstance(node, (exp.Binary, exp.Unary, exp.Connector,
                                                                 exp.Predicate)):
            if isinstance(node, exp.Anonymous):
                if str(node.this).lower() not in ALLOWED_ANONYMOUS:
                    raise UnsafeSQL(f"function {str(node.this).lower()}() is not allowed")
            elif type(node).__name__ not in ALLOWED_FUNCTIONS:
                raise UnsafeSQL(f"function {_function_name(node)}() is not allowed")

    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    tables = []
    for t in tree.find_all(exp.Table):
        name, schema = t.name.lower(), (t.db or "").lower()
        if not name:
            raise UnsafeSQL("table functions are not allowed")
        if name in cte_names and not schema:
            continue
        if schema not in ALLOWED_SCHEMAS or name not in ALLOWED_TABLES:
            raise UnsafeSQL(f"table {'.'.join(filter(None, [schema, name]))} is not available; "
                            f"use only: {', '.join(sorted(ALLOWED_TABLES))}")
        tables.append(name)
        t.set("db", exp.to_identifier("nl2sql"))  # always the curated schema, whatever the search path

    # Semantic lint: the *_stats views hold one row per role AND one "all roles" row (role IS NULL).
    # A query that never constrains role silently mixes them and double counts.
    if STATS_VIEWS & set(tables):
        constrained = any(c.name.lower() == "role" for w in tree.find_all(exp.Where, exp.Join)
                          for c in w.find_all(exp.Column))
        constrained = constrained or any(c.name.lower() == "role" for g in tree.find_all(exp.Group)
                                         for c in g.find_all(exp.Column))
        if not constrained:
            raise UnsafeSQL("queries on skill_stats / yearly_skill_stats / monthly_skill_stats must filter role "
                            "(role IS NULL for all roles, or role = '...') or group by role; otherwise "
                            "all-roles rows and per-role rows are mixed")

    # Never put the real and the synthetic dataset side by side: they are different populations
    # (real 2023 vs synthetic 2021-2023), so a "change" between them is meaningless.
    strings = {lit.this for lit in tree.find_all(exp.Literal) if lit.is_string}
    if {"real", "original_synthetic"} <= strings:
        raise UnsafeSQL("use one dataset per query: 'real' and 'original_synthetic' are different populations "
                        "and must not be compared or combined. For 2021-2022 use only 'original_synthetic'; "
                        "for 2023 trends use 'real' month by month")

    # Row limit: keep a smaller limit the query asked for, otherwise cap it.
    limit = tree.args.get("limit")
    current = None
    if limit is not None:
        try:
            current = int(limit.expression.this) if isinstance(limit.expression, exp.Literal) else None
        except (TypeError, ValueError):
            current = None
    if current is None or current > max_rows:
        tree = tree.limit(max_rows, copy=False)

    display_sql = tree.sql(dialect="postgres", pretty=True, comments=False)

    # Lift string literals into bound parameters. Numbers stay inline: they are already
    # validated tokens, and parameterising them would change semantics ("GROUP BY 3" means
    # the third column, not the constant 3) and SQL types (100.0 is exact numeric).
    params: dict[str, object] = {}
    for lit in list(tree.find_all(exp.Literal)):
        if not lit.is_string or lit.find_ancestor(exp.Interval, exp.DataType, exp.Cast) is not None:
            continue
        key = f"p{len(params) + 1}"
        params[key] = lit.this
        lit.replace(exp.Placeholder(this=key))

    checks = ["parsed as a single PostgreSQL statement", "statement is a read-only query",
              "no data-changing or schema operations anywhere in the query", "only allow-listed functions",
              f"only allow-listed views: {', '.join(sorted(set(tables))) or 'none'}",
              "statistics views are constrained by role (no mixing of all-role and per-role rows)",
              "a single dataset (real and synthetic data are never combined)",
              f"at most {max_rows} rows returned", f"{len(params)} text value(s) passed as bound parameters"]
    return ValidatedSQL(tree.sql(dialect="postgres", comments=False), params, display_sql, sorted(set(tables)), checks)
