"""Resume parsing: safe file intake, text extraction and section structure.

Privacy: the file is read from memory and never written to disk or logged.
Names, e-mail addresses and phone numbers are not extracted, and they are masked
in any snippet returned (``redact``).

Safety: only PDF and DOCX files are accepted, checked by content signature, not
just the extension. The size limit is set in settings, PDFs are capped at
``MAX_PAGES`` pages, and a DOCX whose XML would expand beyond ``MAX_DOCX_XML``
bytes is rejected (zip-bomb protection).
"""

from __future__ import annotations

import datetime as dt
import io
import re
import zipfile
from dataclasses import dataclass, field

MAX_PAGES = 10
MAX_DOCX_XML = 20 * 1024 * 1024
MAX_TEXT_CHARS = 60_000


class ResumeError(ValueError):
    """A problem with the uploaded file; the message is safe to show to the user."""


# ---------------------------------------------------------------------------- intake


def detect_type(filename: str, data: bytes) -> str:
    name = (filename or "").lower()
    if data[:5] == b"%PDF-":
        kind = "pdf"
    elif data[:4] == b"PK\x03\x04":
        kind = "docx"
    else:
        raise ResumeError("The file is not a PDF or a Word (.docx) document.")
    if not name.endswith(f".{kind}"):
        raise ResumeError(f"The file content is {kind.upper()} but its name does not end in .{kind}.")
    return kind


def extract_text(filename: str, data: bytes, max_bytes: int) -> tuple[str, dict]:
    if not data:
        raise ResumeError("The file is empty.")
    if len(data) > max_bytes:
        raise ResumeError(f"The file is larger than {max_bytes // (1024 * 1024)} MB.")
    kind = detect_type(filename, data)
    meta: dict = {"type": kind, "bytes": len(data)}
    if kind == "pdf":
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise ResumeError("The PDF is password-protected.")
            pages = reader.pages
            if len(pages) > MAX_PAGES:
                raise ResumeError(f"The PDF has {len(pages)} pages; at most {MAX_PAGES} are accepted.")
            text = "\n".join((p.extract_text() or "") for p in pages)
            meta["pages"] = len(pages)
        except (PdfReadError, ValueError, KeyError, TypeError) as exc:
            if isinstance(exc, ResumeError):
                raise
            raise ResumeError("The PDF could not be read.") from None
    else:
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                info = z.getinfo("word/document.xml")
                if info.file_size > MAX_DOCX_XML or sum(i.file_size for i in z.infolist()) > 5 * MAX_DOCX_XML:
                    raise ResumeError("The Word document expands to an unreasonable size and was rejected.")
        except (zipfile.BadZipFile, KeyError):
            raise ResumeError("The Word document could not be read.") from None
        from docx import Document

        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:  # skills are often laid out in tables
            for row in table.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        text = "\n".join(parts)
    text = text.replace("\x00", "")
    if len(text.strip()) < 30:
        raise ResumeError("No readable text was found (is the document a scanned image?).")
    meta["truncated"] = len(text) > MAX_TEXT_CHARS
    return text[:MAX_TEXT_CHARS], meta


# ---------------------------------------------------------------------------- redaction

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d ()./-]{7,}\d)(?!\d)")
_URL = re.compile(r"\b(?:https?://|www\.)\S+|\b(?:linkedin|github)\.com/\S+", re.I)


def redact(text: str) -> str:
    text = _EMAIL.sub("[email]", text)
    text = _URL.sub("[link]", text)
    return _PHONE.sub(lambda m: m.group(0) if _looks_like_years(m.group(0)) else "[phone]", text)


def _looks_like_years(s: str) -> bool:
    return bool(re.fullmatch(r"\s*(19|20)\d\d\s*[-–/ ]+\s*(19|20)\d\d\s*", s))


# ---------------------------------------------------------------------------- sections

SECTION_ALIASES = {
    "summary": ["summary", "profile", "about me", "professional summary", "objective", "career objective"],
    "skills": ["skills", "technical skills", "core skills", "key skills", "technologies", "tech stack",
               "tools and technologies", "skills and tools", "competencies", "technical competencies"],
    "experience": ["experience", "work experience", "professional experience", "employment",
                   "employment history", "work history", "internships", "internship", "career history"],
    "education": ["education", "academic background", "qualifications", "academic qualifications"],
    "projects": ["projects", "personal projects", "academic projects", "key projects", "selected projects"],
    "certifications": ["certifications", "certificates", "licenses and certifications", "courses",
                       "certifications and courses", "training"],
}
_HEADING = {alias: sec for sec, aliases in SECTION_ALIASES.items() for alias in aliases}


def _heading_of(line: str) -> str | None:
    clean = re.sub(r"[^a-z& ]", "", line.lower().replace("&", "and")).strip()
    if not clean or len(line.strip()) > 45:
        return None
    return _HEADING.get(clean)


def split_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        sec = _heading_of(line)
        if sec:
            current = sec
            sections.setdefault(sec, [])
            continue
        sections.setdefault(current, []).append(line)
    return sections


# ---------------------------------------------------------------------------- experience

_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
                                         "nov", "dec"], 1)}
_DATE = r"(?:(?P<{p}m>[A-Za-z]{{3,9}})\.?\s+|(?P<{p}n>\d{{1,2}})[/.-])?(?P<{p}y>(?:19|20)\d\d)"
_RANGE = re.compile(_DATE.format(p="a") + r"\s*(?:-|–|—|to|until)\s*(?:" + _DATE.format(p="b")
                    + r"|(?P<present>present|current|now|today|ongoing))", re.I)


@dataclass
class Role:
    header: str
    start: dt.date
    end: dt.date
    months: int


def _date(month_word: str | None, month_num: str | None, year: str, end: bool = False) -> dt.date:
    """A year without a month means January for a start date and December for an end date."""
    m = 12 if end else 1
    if month_word and month_word[:3].lower() in _MONTHS:
        m = _MONTHS[month_word[:3].lower()]
    elif month_num and 1 <= int(month_num) <= 12:
        m = int(month_num)
    return dt.date(int(year), m, 1)


def parse_experience(lines: list[str], today: dt.date | None = None) -> tuple[list[Role], float]:
    """Date ranges in the experience section -> roles and total years (overlaps merged)."""
    today = today or dt.date.today().replace(day=1)
    roles: list[Role] = []
    for i, line in enumerate(lines):
        for m in _RANGE.finditer(line):
            start = _date(m.group("am"), m.group("an"), m.group("ay"))
            end = today if m.group("present") else _date(m.group("bm"), m.group("bn"), m.group("by"), end=True)
            end = min(end, today)
            if end < start or start > today:
                continue
            header = redact(_RANGE.sub("", line).strip(" |,–-") or (lines[i - 1] if i else ""))[:120]
            months = (end.year - start.year) * 12 + end.month - start.month + 1
            roles.append(Role(header, start, end, months))
    # Merge overlapping intervals so parallel jobs are not double counted.
    spans = sorted((r.start, r.end) for r in roles)
    merged: list[list[dt.date]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    months = sum((e.year - s.year) * 12 + e.month - s.month + 1 for s, e in merged)
    return roles, round(months / 12, 1)


# ---------------------------------------------------------------------------- education, certifications, projects

_DEGREES = [
    (r"\bph\.?\s?d\b|\bdoctor(?:ate| of philosophy)\b", "Doctorate"),
    (r"\bm\.?\s?(?:sc|tech|s|eng|ca|com)\b\.?|\bmaster'?s?\b|\bmba\b|\bm\.?b\.?a\b", "Master's"),
    (r"\bb\.?\s?(?:sc|tech|e|s|eng|ca|com|a)\b\.?|\bbachelor'?s?\b|\bbba\b|\bundergraduate\b", "Bachelor's"),
    (r"\bdiploma\b|\bassociate degree\b", "Diploma / associate"),
]
_CERT_PATTERNS = [
    (r"aws certified[^\n,;]*", "AWS"), (r"azure (?:fundamentals|administrator|data|developer|solutions)[^\n,;]*", "Azure"),
    (r"microsoft certified[^\n,;]*", None), (r"google cloud (?:certified|professional|associate)[^\n,;]*", "Google Cloud"),
    (r"\bccna\b|\bccnp\b", "Cisco Certification"), (r"\bpmp\b", None), (r"databricks certified[^\n,;]*", "Databricks"),
    (r"snowflake (?:snowpro|certified)[^\n,;]*", "Snowflake"), (r"tableau (?:certified|desktop specialist)[^\n,;]*", "Tableau"),
    (r"\bcomptia (?:security\+|network\+|a\+)", "Cybersecurity"), (r"\bcka\b|certified kubernetes[^\n,;]*", "Kubernetes"),
    (r"tensorflow developer certificate", "TensorFlow"), (r"oracle certified[^\n,;]*", None),
]


def parse_education(lines: list[str]) -> list[dict]:
    out = []
    for line in lines:
        for pat, level in _DEGREES:
            if re.search(pat, line, re.I):
                years = re.findall(r"(?:19|20)\d\d", line)
                out.append({"level": level, "text": redact(line)[:160], "year": int(years[-1]) if years else None})
                break
    return out


def parse_certifications(text: str, cert_lines: list[str]) -> list[dict]:
    found: dict[str, dict] = {}
    for pat, skill in _CERT_PATTERNS:
        for m in re.finditer(pat, text, re.I):
            name = m.group(0).strip()
            found.setdefault(name.lower(), {"name": name[:100], "implies_skill": skill})
    for line in cert_lines:
        if len(line) <= 100 and line.lower() not in found:
            found.setdefault(line.lower(), {"name": redact(line), "implies_skill": None})
    return list(found.values())


def parse_projects(lines: list[str]) -> list[str]:
    items: list[str] = []
    for line in lines:
        if re.match(r"^[•\-*▪◦●]\s*", line) or not items:
            items.append(re.sub(r"^[•\-*▪◦●]\s*", "", line))
        elif len(items[-1]) < 400:
            items[-1] += " " + line
    return [redact(p)[:300] for p in items if len(p) > 3][:15]


@dataclass
class ParsedResume:
    text: str
    sections: dict[str, list[str]]
    roles: list[Role] = field(default_factory=list)
    years_experience: float = 0.0
    education: list[dict] = field(default_factory=list)
    certifications: list[dict] = field(default_factory=list)
    projects: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def parse_resume(filename: str, data: bytes, max_bytes: int) -> ParsedResume:
    text, meta = extract_text(filename, data, max_bytes)
    sections = split_sections(text)
    roles, years = parse_experience(sections.get("experience", []))
    return ParsedResume(
        text=text, sections=sections, roles=roles, years_experience=years,
        education=parse_education(sections.get("education", [])),
        certifications=parse_certifications(text, sections.get("certifications", [])),
        projects=parse_projects(sections.get("projects", [])), meta=meta)
