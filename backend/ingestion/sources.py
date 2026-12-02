"""Source adapters: map each dataset's CSV schema onto the canonical posting record.

Adding a dataset = adding an adapter: declare its required columns and implement
``transform(chunk) -> TransformResult``. Every adapter returns the same columns
(``CANONICAL_COLUMNS``), so the loading pipeline is source-agnostic.

Personal contact fields present in a source (e.g. the Kaggle dataset's
``Contact Person`` / ``Contact``) are deliberately not loaded.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backend.preprocessing.cleaner import normalize_text

CANONICAL_COLUMNS = [
    "source_record_id", "job_title", "role_name", "posted_date", "work_type",
    "experience_min_years", "experience_max_years", "qualification",
    "salary_min", "salary_max", "salary_currency", "company", "company_size",
    "country", "location", "latitude", "longitude", "job_portal", "is_it_original",
    "extra", "description_raw", "skills_raw", "responsibilities_raw", "skills_format",
]

# The original project's IT definition (notebook cell 7), kept for comparability.
ORIGINAL_IT_TITLES = frozenset({
    "Web Developer", "Network Engineer", "Software Tester", "UX/UI Designer", "QA Analyst",
    "Network Administrator", "Software Engineer", "Network Security Specialist", "UI Developer",
    "Data Analyst", "Technical Writer", "Systems Administrator", "Database Administrator",
    "IT Support Specialist", "Software Developer", "Data Engineer", "Database Developer",
    "Systems Analyst", "Java Developer", "Front-End Engineer", "Back-End Developer",
    "Software Architect", "IT Manager", "Quality Assurance Analyst", "Front-End Developer",
    "Data Scientist", "QA Engineer", "Network Analyst", "Web Designer", "IT Administrator",
    "Business Analyst", "UX Researcher",
})


@dataclass
class TransformResult:
    records: pd.DataFrame  # CANONICAL_COLUMNS
    rejected: Counter = field(default_factory=Counter)  # reason -> rows
    warnings: Counter = field(default_factory=Counter)  # reason -> rows kept with a null field


class SchemaError(ValueError):
    """The file does not have the columns this source requires."""


# ---------------------------------------------------------------------------- parsing helpers

_EXPERIENCE = re.compile(r"^\s*(\d{1,2})\s*to\s*(\d{1,2})\s*years?\s*$", re.I)
_SALARY = re.compile(r"^\s*\$\s*(\d+(?:\.\d+)?)\s*K\s*-\s*\$\s*(\d+(?:\.\d+)?)\s*K\s*$", re.I)


def parse_experience(value) -> tuple[int | None, int | None]:
    m = _EXPERIENCE.match(str(value)) if isinstance(value, str) else None
    if not m:
        return None, None
    lo, hi = int(m.group(1)), int(m.group(2))
    return (lo, hi) if lo <= hi else (None, None)


def parse_salary_k(value) -> tuple[float | None, float | None]:
    """'$59K-$99K' -> (59000.0, 99000.0)."""
    m = _SALARY.match(str(value)) if isinstance(value, str) else None
    if not m:
        return None, None
    lo, hi = float(m.group(1)) * 1000, float(m.group(2)) * 1000
    return (lo, hi) if lo <= hi else (None, None)


def parse_skill_list(value) -> list[str] | None:
    """Parse a Python-literal list such as "['python', 'sql']". None if malformed."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return None
    if not isinstance(parsed, list | tuple) or not all(isinstance(x, str) for x in parsed):
        return None
    return [x.strip() for x in parsed if x.strip()]


def _clean_str(s: pd.Series, max_len: int | None = None) -> pd.Series:
    out = s.astype("string").str.strip()
    out = out.where(out.notna() & (out != ""), None)
    if max_len:
        out = out.str.slice(0, max_len)
    return out


def _dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce").dt.date


# ---------------------------------------------------------------------------- adapters


class SourceAdapter:
    key: str
    name: str
    description: str
    url: str
    is_synthetic: bool
    required_columns: tuple[str, ...]

    def check_columns(self, columns: list[str]) -> None:
        missing = [c for c in self.required_columns if c not in columns]
        if missing:
            raise SchemaError(f"{self.key}: missing required columns: {', '.join(missing)}")

    def transform(self, chunk: pd.DataFrame) -> TransformResult:  # pragma: no cover
        raise NotImplementedError


class KaggleJobDescriptions(SourceAdapter):
    key = "kaggle_job_descriptions"
    name = "Kaggle Job Description Dataset"
    description = ("Dataset used by the original project. Synthetic: 376 fixed role texts, "
                   "uniform categorical fields, no measurable change over time.")
    url = "https://www.kaggle.com/datasets/ravindrasinghrana/job-description-dataset"
    is_synthetic = True
    required_columns = (
        "Job Id", "Experience", "Qualifications", "Salary Range", "location", "Country",
        "latitude", "longitude", "Work Type", "Company Size", "Job Posting Date", "Preference",
        "Job Title", "Role", "Job Portal", "Job Description", "Benefits", "skills",
        "Responsibilities", "Company", "Company Profile",
    )

    @staticmethod
    def _benefits(value) -> list[str] | None:
        if not isinstance(value, str):
            return None
        inner = value.strip().strip("{}").strip().strip("'\"")
        return [b.strip() for b in inner.split(",") if b.strip()] or None

    @staticmethod
    def _profile(value) -> dict | None:
        if not isinstance(value, str):
            return None
        try:
            prof = json.loads(value)
        except json.JSONDecodeError:
            return None
        return {k.lower(): prof[k] for k in ("Sector", "Industry") if k in prof} or None

    def transform(self, chunk: pd.DataFrame) -> TransformResult:
        res = TransformResult(records=pd.DataFrame())
        ids = pd.to_numeric(chunk["Job Id"], errors="coerce")
        bad_id = ids.isna()
        texts_missing = chunk[["Job Description", "skills", "Responsibilities"]].isna().all(axis=1)
        reject = bad_id | texts_missing
        res.rejected["missing_or_invalid_job_id"] = int(bad_id.sum())
        res.rejected["no_text_fields"] = int((texts_missing & ~bad_id).sum())
        c = chunk[~reject]
        ids = ids[~reject]

        exp = c["Experience"].map(parse_experience)
        sal = c["Salary Range"].map(parse_salary_k)
        lat = pd.to_numeric(c["latitude"], errors="coerce")
        lon = pd.to_numeric(c["longitude"], errors="coerce")
        bad_geo = ~(lat.between(-90, 90) & lon.between(-180, 180))
        dates = _dates(c["Job Posting Date"])

        out = pd.DataFrame({
            "source_record_id": ids.astype("int64").astype(str),
            "job_title": _clean_str(c["Job Title"], 300),
            "role_name": _clean_str(c["Role"], 300),
            "posted_date": dates,
            "work_type": _clean_str(c["Work Type"], 50),
            "experience_min_years": exp.map(lambda t: t[0]),
            "experience_max_years": exp.map(lambda t: t[1]),
            "qualification": _clean_str(c["Qualifications"], 100),
            "salary_min": sal.map(lambda t: t[0]),
            "salary_max": sal.map(lambda t: t[1]),
            "salary_currency": np.where(sal.map(lambda t: t[0] is not None), "USD", None),
            "company": _clean_str(c["Company"], 300),
            "company_size": pd.to_numeric(c["Company Size"], errors="coerce"),
            "country": _clean_str(c["Country"], 100),
            "location": _clean_str(c["location"], 200),
            "latitude": lat.where(~bad_geo),
            "longitude": lon.where(~bad_geo),
            "job_portal": _clean_str(c["Job Portal"], 100),
            "is_it_original": c["Job Title"].isin(ORIGINAL_IT_TITLES),
            "extra": [
                json.dumps({k: v for k, v in (("preference", p), ("benefits", self._benefits(b)),
                                              ("company_profile", self._profile(cp))) if v})
                for p, b, cp in zip(c["Preference"].where(c["Preference"].notna(), None),
                                    c["Benefits"], c["Company Profile"])
            ],
            "description_raw": c["Job Description"].map(normalize_text),
            "skills_raw": c["skills"].map(normalize_text),
            "responsibilities_raw": c["Responsibilities"].map(normalize_text),
            "skills_format": "text",
        })
        res.warnings["unparsed_experience"] = int(out["experience_min_years"].isna().sum())
        res.warnings["unparsed_salary"] = int(out["salary_min"].isna().sum())
        res.warnings["invalid_coordinates"] = int(bad_geo.sum())
        res.warnings["missing_posted_date"] = int(pd.isna(out["posted_date"]).sum())
        res.warnings["missing_company_profile"] = int(c["Company Profile"].isna().sum())
        res.records = out[CANONICAL_COLUMNS]
        return res


class LukeBarousseDataJobs(SourceAdapter):
    key = "lukebarousse_data_jobs"
    name = "data_jobs (Luke Barousse)"
    description = ("Real 2023 data and tech job postings scraped from Google job search, with "
                   "skills extracted by the dataset author. No job description text. Apache-2.0.")
    url = "https://huggingface.co/datasets/lukebarousse/data_jobs"
    is_synthetic = False
    required_columns = (
        "job_title_short", "job_title", "job_location", "job_via", "job_schedule_type",
        "job_work_from_home", "search_location", "job_posted_date", "job_no_degree_mention",
        "job_health_insurance", "job_country", "salary_rate", "salary_year_avg",
        "salary_hour_avg", "company_name", "job_skills",
    )
    _ID_COLUMNS = required_columns  # the dataset has no ID column: hash the full row

    @staticmethod
    def _row_ids(c: pd.DataFrame, cols: tuple[str, ...]) -> pd.Series:
        joined = c[list(cols)].astype("string").fillna("\x00").agg("\x1f".join, axis=1)
        return joined.map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:40])

    @staticmethod
    def _bool(s: pd.Series) -> pd.Series:
        return s.map(lambda v: v if isinstance(v, bool) else
                     {"true": True, "false": False}.get(str(v).strip().lower()))

    def transform(self, chunk: pd.DataFrame) -> TransformResult:
        res = TransformResult(records=pd.DataFrame())
        dates = _dates(chunk["job_posted_date"])
        no_title = chunk["job_title_short"].isna()
        res.rejected["missing_role"] = int(no_title.sum())
        c = chunk[~no_title]
        dates = dates[~no_title]

        skills = c["job_skills"].map(parse_skill_list)
        malformed = c["job_skills"].notna() & skills.isna()
        salary_year = pd.to_numeric(c["salary_year_avg"], errors="coerce")
        salary_hour = pd.to_numeric(c["salary_hour_avg"], errors="coerce")
        extras = pd.DataFrame({
            "work_from_home": self._bool(c["job_work_from_home"]),
            "no_degree_mention": self._bool(c["job_no_degree_mention"]),
            "health_insurance": self._bool(c["job_health_insurance"]),
            "search_location": c["search_location"].where(c["search_location"].notna(), None),
            "salary_rate": c["salary_rate"].where(c["salary_rate"].notna(), None),
            "salary_year_avg": salary_year.where(salary_year.notna(), None),
            "salary_hour_avg": salary_hour.where(salary_hour.notna(), None),
        })
        out = pd.DataFrame({
            "source_record_id": self._row_ids(c, self._ID_COLUMNS),
            "job_title": _clean_str(c["job_title"], 300),
            "role_name": _clean_str(c["job_title_short"], 300),
            "posted_date": dates,
            "work_type": _clean_str(c["job_schedule_type"], 50),
            "experience_min_years": None,
            "experience_max_years": None,
            "qualification": None,
            "salary_min": None,
            "salary_max": None,
            "salary_currency": None,
            "company": _clean_str(c["company_name"], 300),
            "company_size": None,
            "country": _clean_str(c["job_country"], 100),
            "location": _clean_str(c["job_location"], 200),
            "latitude": None,
            "longitude": None,
            "job_portal": _clean_str(c["job_via"].astype("string").str.replace(r"^via\s+", "", regex=True), 100),
            "is_it_original": False,
            "extra": [json.dumps({k: v for k, v in row.items() if v is not None and v == v})
                      for row in extras.to_dict("records")],
            "description_raw": None,
            "skills_raw": skills.map(lambda lst: json.dumps(lst) if lst else None),
            "responsibilities_raw": None,
            "skills_format": "token_list",
        })
        res.warnings["missing_posted_date"] = int(pd.isna(out["posted_date"]).sum())
        res.warnings["no_skills_listed"] = int(c["job_skills"].isna().sum())
        res.warnings["malformed_skill_list"] = int(malformed.sum())
        res.warnings["salary_available"] = int(salary_year.notna().sum() + salary_hour.notna().sum())
        res.records = out[CANONICAL_COLUMNS]
        return res


ADAPTERS: dict[str, SourceAdapter] = {
    a.key: a for a in (KaggleJobDescriptions(), LukeBarousseDataJobs())
}


def get_adapter(key: str) -> SourceAdapter:
    try:
        return ADAPTERS[key]
    except KeyError:
        raise ValueError(f"unknown source {key!r}; known: {', '.join(ADAPTERS)}") from None
