"""Artificial DNA v2: chromosomes, genes, and LLM-driven CRUD.

King's design (2026-12-26): persona DNA works like biological DNA.
It has 46 chromosomes -- 23 about the user, 23 about the assistant --
each chromosome holds genes, and the whole structure can be viewed
as a double helix. An ``LLM`` parameter (llmforge by default, other
or custom providers pluggable, cloud off by default) performs CRUD:
it decides whether information should be stored, retrieved, updated
or deleted, and in which gene/chromosome.

Safety, because an LLM deciding writes is exactly where this can go
wrong:

* The LLM only *proposes* operations. Every proposal is a plain dict
  validated against a strict schema here; anything malformed,
  out-of-bounds, or aimed at a locked gene is refused, not applied.
* Privacy boundary is fail-closed and configurable. Until King
  decides whether user chromosomes may hold private facts, the
  default policy is ``traits_only``: user chromosomes accept only
  bounded trait/preference values (numbers in [0, 1] or short
  categorical tokens), free text is refused, and facts belong in
  engramforge. ``allow_facts`` exists for that future decision but
  must be set explicitly; nothing here weakens the MIA gate and no
  privacy claim is made.
* Deletes are soft: the gene keeps its history, the value is
  tombstoned, and every operation lands in an audit log with a
  monotonically increasing revision. Nothing is silently lost.
* No LLM is required. With no provider, a deterministic rule engine
  makes the same CRUD decisions (store if absent, update if changed,
  retrieve on read, delete only when explicitly asked), so training
  and loading DNA never depend on a model -- same rule as genome.py.
* Providers are a registry, mirroring Proto-One: one small class
  with ``decide(prompt) -> str`` registers by name. Cloud providers
  are not bundled and never called from tests; ``fake`` is the test
  provider and ``llmforge`` is the default name, resolved lazily by
  the caller so this module imports no model library.

Pure stdlib. ``.dna`` compatibility: ``to_dict``/``from_dict`` give a
JSON-serialisable section that can ride inside the existing signed,
encrypted bundle payload; ``save_json``/``load_json`` are the plain
prototype form the helix viewer loads.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

DNA_V2_SCHEMA = 2
CHROMOSOMES_PER_SIDE = 23
SIDES = ("user", "assistant")
_TOKEN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_OPS = ("create", "retrieve", "update", "delete")


class DnaV2Error(ValueError):
    """A DNA v2 value or proposed operation is malformed/refused."""


@dataclass
class GeneV2:
    name: str
    value: float | str | None = None
    locked: bool = False
    deleted: bool = False
    history: list = field(default_factory=list)  # [(revision, op, old, new)]


@dataclass
class Chromosome:
    side: str          # "user" | "assistant"
    index: int         # 1..23
    genes: dict = field(default_factory=dict)  # name -> GeneV2

    @property
    def id(self) -> str:
        return f"{self.side}-{self.index}"


class Provider:
    """One LLM provider. Subclass, set ``name``, implement decide()."""
    name = "base"

    def decide(self, prompt: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError


_PROVIDERS: dict[str, type[Provider]] = {}


def register_provider(cls):
    _PROVIDERS[cls.name] = cls
    return cls


@register_provider
class FakeProvider(Provider):
    """Deterministic test provider: returns a queued JSON proposal."""
    name = "fake"

    def __init__(self, proposals=()):
        self._queue = list(proposals)

    def decide(self, prompt: str) -> str:
        if not self._queue:
            return json.dumps({"op": "retrieve"})
        item = self._queue.pop(0)
        return item if isinstance(item, str) else json.dumps(item)


@register_provider
class LlmforgeProvider(Provider):
    """Default provider slot. Resolved lazily; no model import here.

    A caller wires a real llmforge callable via ``generate=``; without
    one, decide() refuses rather than silently calling anything.
    """
    name = "llmforge"

    def __init__(self, generate=None):
        self._generate = generate

    def decide(self, prompt: str) -> str:
        if self._generate is None:
            raise DnaV2Error("llmforge provider not wired: pass generate=")
        return self._generate(prompt)


def create_provider(name: str = "llmforge", **kw) -> Provider:
    if name not in _PROVIDERS:
        raise DnaV2Error(f"unknown LLM provider {name!r}; "
                         f"known: {sorted(_PROVIDERS)} (cloud providers "
                         "are opt-in plugins, off by default)")
    return _PROVIDERS[name](**kw)


class ArtificialDNA:
    """46 chromosomes, LLM-proposed / schema-validated CRUD."""

    def __init__(self, LLM="llmforge", *, privacy: str = "traits_only"):
        if privacy not in ("traits_only", "allow_facts"):
            raise DnaV2Error(f"unknown privacy policy {privacy!r}")
        self.privacy = privacy
        self.provider = (LLM if isinstance(LLM, Provider)
                         else create_provider(LLM) if LLM else None)
        self.chromosomes = {(side, i): Chromosome(side, i)
                            for side in SIDES
                            for i in range(1, CHROMOSOMES_PER_SIDE + 1)}
        self.revision = 0
        self.audit: list[dict] = []

    # -- validation -------------------------------------------------
    def _check_value(self, side, value):
        if isinstance(value, bool) or value is None:
            raise DnaV2Error("gene value must be a number or token")
        if isinstance(value, (int, float)):
            if not 0.0 <= float(value) <= 1.0:
                raise DnaV2Error("numeric gene value outside [0, 1]")
            return float(value)
        if isinstance(value, str):
            if self.privacy == "traits_only" and side == "user" \
                    and not _TOKEN.match(value):
                raise DnaV2Error(
                    "user chromosomes are traits_only: free text refused "
                    "(facts belong in engramforge) until King decides")
            if len(value) > 200:
                raise DnaV2Error("gene value too long")
            return value
        raise DnaV2Error("gene value must be a number or token")

    def _validate(self, proposal) -> dict:
        if not isinstance(proposal, dict):
            raise DnaV2Error("proposal must be an object")
        op = proposal.get("op")
        if op not in _OPS:
            raise DnaV2Error(f"op must be one of {_OPS}")
        if op == "retrieve" and "gene" not in proposal:
            return {"op": op}
        side, idx, gene = (proposal.get("side"), proposal.get("chromosome"),
                           proposal.get("gene"))
        if side not in SIDES or not isinstance(idx, int) \
                or not 1 <= idx <= CHROMOSOMES_PER_SIDE \
                or not isinstance(gene, str) or not _TOKEN.match(gene):
            raise DnaV2Error("proposal needs side, chromosome 1-23, gene token")
        out = {"op": op, "side": side, "chromosome": idx, "gene": gene}
        if op in ("create", "update"):
            out["value"] = self._check_value(side, proposal.get("value"))
        return out

    # -- CRUD engine ------------------------------------------------
    def apply(self, proposal) -> dict:
        """Validate and apply one operation; returns the audit entry."""
        p = self._validate(proposal)
        if p["op"] == "retrieve":
            result = self.retrieve(p.get("side"), p.get("chromosome"),
                                   p.get("gene"))
            return {"op": "retrieve", "result": result}
        chrom = self.chromosomes[(p["side"], p["chromosome"])]
        gene = chrom.genes.get(p["gene"])
        if gene is not None and gene.locked and p["op"] != "retrieve":
            raise DnaV2Error(f"gene {p['gene']} is locked")
        if p["op"] == "create" and gene is not None and not gene.deleted:
            raise DnaV2Error("gene exists; use update")
        if p["op"] in ("update", "delete") and (gene is None or gene.deleted):
            raise DnaV2Error("gene does not exist; use create")
        self.revision += 1
        old = gene.value if gene else None
        if gene is None:
            gene = chrom.genes[p["gene"]] = GeneV2(p["gene"])
        if p["op"] == "delete":
            gene.deleted, gene.value = True, None
        else:
            gene.deleted, gene.value = False, p["value"]
        gene.history.append((self.revision, p["op"], old, gene.value))
        entry = {"revision": self.revision, **p, "old": old}
        self.audit.append(entry)
        return entry

    def retrieve(self, side=None, chromosome=None, gene=None):
        if side is None:
            return {c.id: {n: g.value for n, g in c.genes.items()
                           if not g.deleted}
                    for c in self.chromosomes.values() if c.genes}
        chrom = self.chromosomes.get((side, chromosome))
        if chrom is None:
            raise DnaV2Error("no such chromosome")
        g = chrom.genes.get(gene)
        return None if g is None or g.deleted else g.value

    def decide_and_apply(self, information: dict) -> dict:
        """LLM decides CRUD for one piece of information.

        ``information`` is a synthetic trait signal, e.g.
        {"side": "assistant", "chromosome": 1, "gene": "warmth",
         "value": 0.7}. With a provider, it proposes JSON; without
        one (or if it refuses), deterministic rules decide.
        """
        if self.provider is not None:
            prompt = ("Decide one CRUD operation as JSON "
                      '{"op","side","chromosome","gene","value"} for: '
                      + json.dumps(information))
            try:
                return self.apply(json.loads(self.provider.decide(prompt)))
            except (DnaV2Error, ValueError, TypeError):
                pass  # fall through to deterministic rules, never guess
        side, idx, gene = (information.get("side"),
                           information.get("chromosome"),
                           information.get("gene"))
        if information.get("delete"):
            return self.apply({"op": "delete", "side": side,
                               "chromosome": idx, "gene": gene})
        exists = self.retrieve(side, idx, gene) is not None
        return self.apply({"op": "update" if exists else "create",
                           "side": side, "chromosome": idx, "gene": gene,
                           "value": information.get("value")})

    # -- serialisation (.dna section / viewer JSON) -----------------
    def to_dict(self) -> dict:
        return {"schema": DNA_V2_SCHEMA, "privacy": self.privacy,
                "revision": self.revision,
                "chromosomes": [
                    {"side": c.side, "index": c.index,
                     "genes": {n: {"value": g.value, "locked": g.locked,
                                   "deleted": g.deleted,
                                   "history": g.history}
                               for n, g in c.genes.items()}}
                    for c in self.chromosomes.values()],
                "audit": self.audit}

    @classmethod
    def from_dict(cls, data: dict, LLM="llmforge") -> "ArtificialDNA":
        if data.get("schema") != DNA_V2_SCHEMA:
            raise DnaV2Error("not a DNA v2 section")
        dna = cls(LLM=LLM, privacy=data.get("privacy", "traits_only"))
        for c in data["chromosomes"]:
            chrom = dna.chromosomes[(c["side"], c["index"])]
            for name, g in c["genes"].items():
                chrom.genes[name] = GeneV2(
                    name, g["value"], g["locked"], g["deleted"],
                    [tuple(h) for h in g["history"]])
        dna.revision, dna.audit = data["revision"], list(data["audit"])
        return dna

    def save_json(self, path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1)

    @classmethod
    def load_json(cls, path, LLM="llmforge") -> "ArtificialDNA":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh), LLM=LLM)
