"""Memory/profile store and the Tier 0 ingest scanner.

Facts live here, not in adapter weights. The research behind this
prototype is clear that retrieval recalls facts far better than
fine-tuning does, and a memory entry can actually be deleted.

Retrieval in v0 is plain keyword overlap. Embeddings are planned for the
build stage; we would rather label this honestly than dress keyword
matching up as semantic search.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

import fastjsonschema

from .errors import TierBlockedError

# Tier 0: never enters weights, prompts, or the memory store. These
# patterns are a first line, not a guarantee — scanners miss things, so
# the consent/preview step in the product still matters.
_TIER0_PATTERNS = [
    (re.compile(r"(?i)\b(password|passwd|pwd)\s*[:=]\s*\S+"), "password assignment"),
    (re.compile(r"(?i)\b(api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token)\s*[:=]\s*\S+"), "credential assignment"),
    (re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"), "api key shaped string"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private key block"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "card-number shaped string"),
    (re.compile(r"(?i)\b(otp|one[- ]time code|verification code)\s*(is|:|=)\s*\d{4,8}\b"), "one-time code"),
]


def scan_tier0(text: str) -> list[str]:
    """Return the names of Tier 0 patterns found in text (empty = clean)."""
    return [name for pattern, name in _TIER0_PATTERNS if pattern.search(text)]


def assert_trainable_or_storable(text: str) -> None:
    hits = scan_tier0(text)
    if hits:
        raise TierBlockedError(
            "blocked at ingest, looks like Tier 0 data: " + ", ".join(hits)
        )


# Shape of a stored memory section, checked on every load. The bundle
# is signed and encrypted, but a malformed section (entries as a string,
# a numeric text, an unknown kind, extra fields) should refuse with a
# clear error instead of loading into a store other code trusts.
# fastjsonschema (BSD-3-Clause, no runtime dependencies) compiles this
# fixed schema; bundle contents never supply a schema.
MEMORY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "profile": {
            "type": "object",
            "additionalProperties": {"type": ["string", "number", "boolean"]},
        },
        "entries": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "text"],
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "kind": {"enum": ["fact", "preference", "routine", "style"]},
                    "text": {"type": "string", "minLength": 1},
                },
            },
        },
    },
}
_validate_memory = fastjsonschema.compile(MEMORY_SCHEMA)


@dataclass
class MemoryEntry:
    text: str
    kind: str = "fact"  # fact | preference | routine | style
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "text": self.text}

    @classmethod
    def from_dict(cls, data: dict) -> "MemoryEntry":
        return cls(text=data["text"], kind=data.get("kind", "fact"), id=data["id"])


class MemoryStore:
    def __init__(self, profile: dict | None = None, entries: list[MemoryEntry] | None = None):
        self.profile = profile or {}
        self.entries = entries or []

    def add(self, text: str, kind: str = "fact") -> MemoryEntry:
        assert_trainable_or_storable(text)
        entry = MemoryEntry(text=text, kind=kind)
        self.entries.append(entry)
        return entry

    def delete(self, entry_id: str) -> bool:
        before = len(self.entries)
        self.entries = [e for e in self.entries if e.id != entry_id]
        return len(self.entries) != before

    def search(self, query: str, limit: int = 5) -> list[MemoryEntry]:
        words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}
        scored = []
        for entry in self.entries:
            entry_words = set(re.findall(r"[a-z0-9]+", entry.text.lower()))
            score = len(words & entry_words)
            if score:
                scored.append((score, entry))
        scored.sort(key=lambda pair: -pair[0])
        return [entry for _, entry in scored[:limit]]

    def to_dict(self) -> dict:
        return {
            "profile": self.profile,
            "entries": [e.to_dict() for e in self.entries],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MemoryStore":
        if not isinstance(data, dict):
            raise ValueError("memory section must be an object")
        try:
            _validate_memory(data)
        except fastjsonschema.JsonSchemaException as exc:
            raise ValueError(f"invalid memory section: {exc}") from exc
        entries = [MemoryEntry.from_dict(e) for e in data.get("entries", [])]
        # Tier 0 is refused at ingest; refuse it on load too, so a
        # hand-built or older bundle cannot smuggle a secret past the
        # scanner by writing the section directly.
        for entry in entries:
            assert_trainable_or_storable(entry.text)
        for value in data.get("profile", {}).values():
            if isinstance(value, str):
                assert_trainable_or_storable(value)
        return cls(profile=data.get("profile", {}), entries=entries)

    def export_readable(self) -> str:
        """The owner can always read and take their profile with them."""
        lines = ["# Assistant profile (exported)"]
        for key in sorted(self.profile):
            lines.append(f"- {key}: {self.profile[key]}")
        lines.append("")
        lines.append("## Memory")
        for entry in self.entries:
            lines.append(f"- ({entry.kind}) {entry.text}")
        return "\n".join(lines) + "\n"
