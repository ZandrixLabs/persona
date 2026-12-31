"""Phenotype Compiler v1 (task 111, plan file 99 M3).

Samuel Okafor, 29 Dec 2026. Synthetic data only. No privacy claim:
MIA gate AUC <=0.55 not passed (0.908). Fail-closed traits-only user side.

Language: Python stdlib only. Why: persona is a Python package, the
compiler is deterministic string/dict work with no measured hot path
(file 99: phenotype() 0.008 ms), and stdlib keeps the prototype
dependency-free. A
Rust/Go port needs a benchmark showing a gain first (polyglot rule).

Design from file 99 M3:
- deterministic, canonical, compact core phenotype; byte-stable prefix
  (locked/identity/style) so llmforge can reuse prefix cache, volatile
  task-delta last;
- hard token ceiling with deterministic shedding + visible shed log;
- expression cache keyed by genome hash;
- policy object emitted alongside text so downstream code enforces
  numbers instead of parsing prose.
30 Dec 2026 (Samuel Okafor, implementing Kenji Tanaka's decision
record 132 after Khalid Nasser's review record 133): readable gene
names, integer-percent values (directness=90), default ceiling 96
real tokens. Token counting takes a tokenizer callable (the caller /
llmforge supplies the model's tokenizer; persona stays stdlib). With
no tokenizer, a calibrated ceil(0.55 * chars) ESTIMATE is used and
labelled as such -- it overcounts the integer-percent format (safe
side). chars/4 is gone: file 185 measured it undercounting ~2.1x.
No privacy claim: MIA gate AUC <=0.55 not passed (0.908, LoRA
adapter); trait values, genome hash and shed log are user data.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

# Precedence proposed in file 99 M2: locked > identity > task > style.
LAYER_RANK = {"locked": 0, "identity": 1, "task": 2, "style": 3}

# Fail-closed allowlists. User side: traits/preferences only, numeric
# 0..1. Anything else (facts, free text, unknown keys) is refused, not
# silently dropped -- private facts belong in engramforge, not persona.
USER_TRAITS = {
    "warmth", "formality", "verbosity_pref", "humour", "directness",
    "patience", "curiosity", "caution",
}
ASSISTANT_TRAITS = USER_TRAITS | {"initiative", "precision", "playfulness"}
# Policy genes: name -> (min, max, is_int). Enforced as numbers in the
# policy object, never only as prose (file 99 rejected prompt-only budgets).
POLICY_GENES = {
    "effort_tier": (0, 3, True),
    "max_output_tokens": (16, 8192, True),
    "retrieval_top_k": (0, 50, True),
    "memory_token_cap": (0, 16384, True),
    "self_check_threshold": (0.0, 1.0, False),
    "temperature_hint": (0.0, 2.0, False),
    "top_p_hint": (0.0, 1.0, False),
}


class CompileRefused(ValueError):
    """Input refused fail-closed (bad gene, fact-like user data, ...)."""


class BudgetExceeded(ValueError):
    """Even the unsheddable core exceeds the hard ceiling."""


FALLBACK_TOKENS_PER_CHAR = 0.55


def estimate_tokens(text: str) -> int:
    """Calibrated fallback ESTIMATE, ceil(0.55 * chars) (record 132).

    NOT a tokenizer count; labelled everywhere it surfaces. File 185:
    chars/4 undercounted real tokens ~2.1x, so it must not ship. The
    0.55 factor overcounts the integer-percent format, which sheds
    early rather than overrunning the ceiling -- the safe side.
    """
    # Integer arithmetic: 0.55 * 100 is 55.000...1 in float.
    return (55 * len(text) + 99) // 100 if text else 0


def count_tokens(text: str, tokenizer=None) -> tuple[int, bool]:
    """Return (count, is_estimate).

    With a tokenizer callable, it is called as tokenizer(text) and
    must return a non-negative int (or a sequence, whose length is
    taken) -- that is a real count. Without one, the calibrated
    fallback estimate is returned with is_estimate=True.
    """
    if tokenizer is None:
        return estimate_tokens(text), True
    result = tokenizer(text)
    if isinstance(result, bool):
        raise CompileRefused("tokenizer returned a bool, not a count")
    if isinstance(result, int):
        count = result
    else:
        try:
            count = len(result)
        except TypeError:
            raise CompileRefused(
                "tokenizer must return an int count or a sequence") from None
    if count < 0:
        raise CompileRefused(f"tokenizer returned negative count {count}")
    return count, False


@dataclass(frozen=True)
class Gene:
    name: str
    value: float
    side: str = "assistant"      # "assistant" | "user"
    layer: str = "style"         # locked | identity | task | style

    def validate(self) -> None:
        if self.layer not in LAYER_RANK:
            raise CompileRefused(f"unknown layer {self.layer!r} for {self.name!r}")
        if self.side not in ("assistant", "user"):
            raise CompileRefused(f"unknown side {self.side!r} for {self.name!r}")
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise CompileRefused(f"gene {self.name!r} value must be numeric, got {type(self.value).__name__}")
        if not 0.0 <= float(self.value) <= 1.0:
            raise CompileRefused(f"trait gene {self.name!r} out of [0,1]: {self.value}")
        allowed = USER_TRAITS if self.side == "user" else ASSISTANT_TRAITS
        if self.name not in allowed:
            raise CompileRefused(
                f"{self.side}-side gene {self.name!r} not in trait allowlist; "
                "facts/free text are refused (fail-closed, traits only)")


@dataclass
class BudgetAccountant:
    """Hard ceiling accountant (real tokens, record 132). Refuses
    charges that would exceed it; never silently truncates. Pass a
    tokenizer callable for real counts; without one, charges use the
    calibrated fallback estimate and `counts_are_estimates` is True."""
    ceiling_tokens: int = 96
    tokenizer: object = None
    spent_tokens: int = 0
    log: list = field(default_factory=list)

    def __post_init__(self):
        if isinstance(self.ceiling_tokens, bool) or not isinstance(self.ceiling_tokens, int) \
                or self.ceiling_tokens <= 0:
            raise CompileRefused("ceiling_tokens must be a positive int")
        if self.tokenizer is not None and not callable(self.tokenizer):
            raise CompileRefused("tokenizer must be callable or None")

    @property
    def counts_are_estimates(self) -> bool:
        return self.tokenizer is None

    def charge(self, label: str, text: str) -> int:
        cost, _ = count_tokens(text, self.tokenizer)
        if self.spent_tokens + cost > self.ceiling_tokens:
            raise BudgetExceeded(
                f"charge {label!r} {cost} tok would exceed ceiling "
                f"{self.ceiling_tokens} (spent {self.spent_tokens})")
        self.spent_tokens += cost
        self.log.append((label, cost, self.spent_tokens))
        return cost

    @property
    def remaining(self) -> int:
        return self.ceiling_tokens - self.spent_tokens


def _fmt(v: float) -> str:
    # Integer-percent rendering (record 132): same 0.01 resolution as
    # the old 0.90 form, fewer real tokens (file 185: =90; is 4
    # tokens vs =0.90; at 6). Deterministic quantisation.
    return str(int(round(float(v) * 100)))


def _render(genes: list[Gene]) -> str:
    return ";".join(f"{g.name}={_fmt(g.value)}" for g in genes)


def genome_hash(genes: list[Gene], policy: dict) -> str:
    canon = json.dumps(
        {"genes": sorted([g.name, g.side, g.layer, _fmt(g.value)] for g in genes),
         "policy": {k: policy[k] for k in sorted(policy)}},
        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()


def validate_policy(policy: dict) -> dict:
    out = {}
    for name, value in policy.items():
        if name not in POLICY_GENES:
            raise CompileRefused(f"unknown policy gene {name!r}")
        lo, hi, is_int = POLICY_GENES[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CompileRefused(f"policy gene {name!r} must be numeric")
        if is_int and int(value) != value:
            raise CompileRefused(f"policy gene {name!r} must be an int, got {value}")
        if not lo <= value <= hi:
            raise CompileRefused(f"policy gene {name!r}={value} outside [{lo},{hi}]")
        out[name] = int(value) if is_int else round(float(value), 4)
    return out


@dataclass
class Phenotype:
    text: str            # full compiled text, volatile task-delta last
    core_prefix: str     # byte-stable part (locked/identity/style)
    policy: dict         # numbers for downstream enforcement
    shed: list           # visible log of shed gene names, in shed order
    tokens: int          # real count with a tokenizer, else estimate
    genome_hash: str
    cache_hit: bool = False
    tokens_are_estimate: bool = True

    @property
    def est_tokens(self) -> int:
        """Back-compat alias; check tokens_are_estimate for honesty."""
        return self.tokens


class PhenotypeCompiler:
    def __init__(self, ceiling_tokens: int = 96, tokenizer=None):
        # Default 96 real tokens (record 132): full-11 readable
        # integer-percent is 69 Qwen tokens (file 185), leaving room
        # for task genes and +/-10% tokenizer-family variance.
        if isinstance(ceiling_tokens, bool) \
                or not isinstance(ceiling_tokens, int) or ceiling_tokens <= 0:
            raise CompileRefused("ceiling_tokens must be a positive int")
        if tokenizer is not None and not callable(tokenizer):
            raise CompileRefused("tokenizer must be callable or None")
        self.ceiling_tokens = ceiling_tokens
        self.tokenizer = tokenizer
        self._cache: dict[str, Phenotype] = {}

    def compile(self, genes: list[Gene], policy: dict | None = None) -> Phenotype:
        policy = validate_policy(policy or {})
        for g in genes:
            g.validate()
        # Duplicate (side,name): conflict resolved by precedence --
        # higher layer (lower rank) wins; same layer is ambiguous -> refuse.
        by_key: dict[tuple, Gene] = {}
        for g in genes:
            key = (g.side, g.name)
            if key in by_key:
                prev = by_key[key]
                if LAYER_RANK[g.layer] == LAYER_RANK[prev.layer]:
                    raise CompileRefused(f"duplicate gene {key} at same layer {g.layer!r}")
                if LAYER_RANK[g.layer] > LAYER_RANK[prev.layer]:
                    continue
            by_key[key] = g
        resolved = sorted(by_key.values(),
                            key=lambda g: (LAYER_RANK[g.layer], g.side, g.name))

        h = genome_hash(resolved, policy)
        # Tokenizer identity is part of the key: a different tokenizer
        # can shed differently, so a cached result must not cross over.
        cache_key = f"{h}:{self.ceiling_tokens}:{id(self.tokenizer)}"
        if cache_key in self._cache:
            hit = self._cache[cache_key]
            return Phenotype(hit.text, hit.core_prefix, dict(hit.policy),
                             list(hit.shed), hit.tokens, hit.genome_hash,
                             cache_hit=True,
                             tokens_are_estimate=hit.tokens_are_estimate)

        core = [g for g in resolved if g.layer != "task"]
        task = [g for g in resolved if g.layer == "task"]

        def build(core_genes, task_genes):
            prefix = "phenotype/v1|" + _render(core_genes)
            text = prefix + ("|task:" + _render(task_genes) if task_genes else "")
            return prefix, text

        # Deterministic shedding: task genes first (volatile), then style,
        # lowest precedence first; within a layer, name descending so the
        # order is total and reproducible. Locked/identity never shed.
        shed: list[str] = []
        core_now, task_now = list(core), list(task)
        while True:
            prefix, text = build(core_now, task_now)
            tokens, is_estimate = count_tokens(text, self.tokenizer)
            if tokens <= self.ceiling_tokens:
                break
            sheddable = [g for g in task_now] + \
                        [g for g in core_now if g.layer == "style"]
            if not sheddable:
                raise BudgetExceeded(
                    f"unsheddable core {tokens} tok exceeds "
                    f"ceiling {self.ceiling_tokens}; refusing rather than "
                    "dropping locked/identity genes")
            # Shed order is not conflict precedence: volatile task genes
            # go first, then style; name descending breaks ties.
            shed_rank = {"task": 0, "style": 1}
            victim = max(sheddable, key=lambda g: (-shed_rank[g.layer], g.name))
            shed.append(victim.name)
            core_now = [g for g in core_now if g is not victim]
            task_now = [g for g in task_now if g is not victim]

        result = Phenotype(text=text, core_prefix=prefix, policy=policy,
                           shed=shed, tokens=tokens, genome_hash=h,
                           tokens_are_estimate=is_estimate)
        self._cache[cache_key] = result
        return result
