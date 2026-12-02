"""Canonical skill taxonomy: loading, validation and normalisation.

The taxonomy maps many surface forms ("JS", "ReactJS", "Amazon Web Services")
to one canonical skill with a category. It is validated on load: duplicate
names, aliases claimed by two skills, or unknown categories raise an error.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).parent / "data" / "taxonomy.yaml"

_SEPARATORS = re.compile(r"[-/_]")
_WS = re.compile(r"\s+")


def normalize_alias(text: str) -> str:
    """Normalisation shared by aliases and matched text: lower-case, treat
    -, / and _ as spaces, collapse whitespace."""
    return _WS.sub(" ", _SEPARATORS.sub(" ", text.lower())).strip()


@dataclass(frozen=True)
class SkillEntry:
    name: str
    category_key: str
    category: str
    aliases: tuple[str, ...]  # normalised, case-insensitive, matched in free text
    ambiguous: tuple[str, ...]  # exact-case forms that need context validation
    case_sensitive: tuple[str, ...]  # exact-case forms matched without context checks
    tokens: tuple[str, ...]  # normalised forms only accepted as skill-list tokens
    concept: bool
    description: str

    @property
    def embedding_text(self) -> str:
        return f"{self.name}: {self.description}" if self.description else self.name


class TaxonomyError(ValueError):
    pass


class Taxonomy:
    def __init__(self, data: dict) -> None:
        self.version = data.get("version")
        self.categories: dict[str, str] = dict(data["categories"])
        self.unmapped_source_tokens: dict[str, str] = dict(data.get("unmapped_source_tokens") or {})
        self.skills: dict[str, SkillEntry] = {}
        self.alias_index: dict[str, str] = {}
        self.token_index: dict[str, str] = {}

        for raw in data["skills"]:
            name = raw["name"]
            if name in self.skills:
                raise TaxonomyError(f"duplicate skill name: {name}")
            cat = raw["cat"]
            if cat not in self.categories:
                raise TaxonomyError(f"{name}: unknown category {cat!r}")
            ambiguous = tuple(raw.get("amb") or ())
            case_sensitive = tuple(raw.get("cs") or ())
            aliases = {normalize_alias(a) for a in raw.get("aliases") or ()}
            # The canonical name is itself an alias, unless it is only matched in an
            # exact case (ambiguous forms with context, or case-sensitive forms).
            if name not in ambiguous and name not in case_sensitive:
                aliases.add(normalize_alias(name))
            aliases.discard("")
            tokens = {normalize_alias(t) for t in raw.get("tokens") or ()}
            entry = SkillEntry(
                name=name,
                category_key=cat,
                category=self.categories[cat],
                aliases=tuple(sorted(aliases)),
                ambiguous=ambiguous,
                case_sensitive=case_sensitive,
                tokens=tuple(sorted(tokens)),
                concept=bool(raw.get("concept", False)),
                description=raw.get("desc", ""),
            )
            self.skills[name] = entry
            for a in aliases:
                if self.alias_index.setdefault(a, name) != name:
                    raise TaxonomyError(f"alias {a!r} claimed by {self.alias_index[a]} and {name}")

        # Token index: everything usable when normalising an already-extracted
        # skill token (e.g. data_jobs' 'word', 'r', 'go').
        for entry in self.skills.values():
            forms = set(entry.aliases) | set(entry.tokens) | {
                normalize_alias(a) for a in entry.ambiguous + entry.case_sensitive
            }
            forms.add(normalize_alias(entry.name))
            for f in forms:
                if self.token_index.setdefault(f, entry.name) != entry.name:
                    raise TaxonomyError(
                        f"token {f!r} claimed by {self.token_index[f]} and {entry.name}"
                    )

        self._check_compound_aliases()

    def _check_compound_aliases(self) -> None:
        """Reject aliases like 'debugging and troubleshooting' that join aliases of
        two different skills: matching them would silently drop one skill."""
        for alias, owner in self.alias_index.items():
            if " and " not in alias:
                continue
            left, right = alias.split(" and ", 1)
            a, b = self.alias_index.get(left), self.alias_index.get(right)
            if a and b and a != b:
                raise TaxonomyError(
                    f"alias {alias!r} of {owner} joins two different skills ({a}, {b}); "
                    "list the parts separately instead"
                )

    # ------------------------------------------------------------------ lookups
    def __len__(self) -> int:
        return len(self.skills)

    def __contains__(self, name: str) -> bool:
        return name in self.skills

    def get(self, name: str) -> SkillEntry:
        return self.skills[name]

    def category_of(self, name: str) -> str | None:
        entry = self.skills.get(name)
        return entry.category if entry else None

    def normalize_token(self, token: str) -> str | None:
        """Map an already-extracted skill token to its canonical name, or None."""
        return self.token_index.get(normalize_alias(token))

    def by_category(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for e in self.skills.values():
            out.setdefault(e.category, []).append(e.name)
        return out


def load_taxonomy(path: Path | str | None = None) -> Taxonomy:
    p = Path(path) if path else DEFAULT_PATH
    with p.open(encoding="utf-8") as f:
        return Taxonomy(yaml.safe_load(f))


@lru_cache
def get_taxonomy() -> Taxonomy:
    return load_taxonomy()
