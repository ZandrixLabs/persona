"""The genome: the trait layer of the Assistant DNA.

Training DNA does not need an LLM at
all. Human DNA is not a memory of a person's life, it is a genome --
named genes whose values express as traits. This module is that layer
for the assistant. A genome is a small set of named trait genes with
bounded values (warmth, formality, verbosity, humour, caution,
initiative, and so on). ``phenotype()`` derives behaviour parameters
from those genes deterministically: plain numbers and labels a caller
can apply however it likes, no prompt text and no model involved.

Training here means fitting gene values to trait targets and feedback
ratings. It is gradient descent on a handful of bounded scalars, in
pure stdlib -- this module imports neither torch nor transformers nor
numpy, and a test runs the whole train/fine-tune/load path in a
subprocess with torch and transformers blocked to keep it that way.

What training must never take is user information. Facts, profile,
memory and secrets belong in the separate encrypted memory store
(``persona/memory.py``), never in a training input. That is enforced
by the API types, not by convention: ``train`` and ``fine_tune`` accept
only ``TraitTarget`` / ``FeedbackSignal`` values (or plain dicts with
exactly those fields), trait names must be known genes, string values
must be one of a categorical gene's allowed values, and every string
that does arrive is run through the Tier 0 scanner first. Free text --
a personal fact, a name, a secret -- has no shape that fits, and is
refused with ``UserInfoRejectedError`` (or ``TierBlockedError`` when
the Tier 0 scanner trips).

The LoRA adapter is not deleted by any of this. It becomes an optional
expression layer on top of the genome; see ``docs/GENOME.md`` for how
the membership-inference gate now applies.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .errors import TierBlockedError
from .memory import scan_tier0

GENOME_SCHEMA_VERSION = 1
GENOME_STATUS = "genome-v1"
GENOME_ABSENT = "absent"
KNOWN_GENOME_STATUSES = {GENOME_ABSENT, GENOME_STATUS}


class GenomeError(ValueError):
    """A genome value, target or signal is malformed or out of bounds."""


class UserInfoRejectedError(GenomeError):
    """Training input looked like user information, not a trait signal.

    Separate from plain ``GenomeError`` so callers can tell "you handed
    the trainer a fact/secret/free text" apart from "that trait value
    is out of bounds". Both refuse; nothing is trained on either.
    """


@dataclass(frozen=True)
class Gene:
    """One trait gene: numeric in [low, high], or categorical."""

    name: str
    kind: str  # "numeric" | "categorical"
    default: float | str
    low: float = 0.0
    high: float = 1.0
    choices: tuple[str, ...] = ()
    description: str = ""


def _num(name: str, default: float, description: str) -> Gene:
    return Gene(name, "numeric", default, description=description)


# The gene registry. Numeric genes are all normalised to [0, 1] so the
# trainer, mutation and locks treat them uniformly; phenotype() maps
# them onto behaviour-sized numbers. Adding a gene is a schema change:
# bump GENOME_SCHEMA_VERSION and keep from_dict able to read the old
# version, or old bundles stop loading.
GENES: dict[str, Gene] = {
    gene.name: gene
    for gene in (
        _num("warmth", 0.5, "how warm/friendly the tone is"),
        _num("formality", 0.5, "casual at 0, formal at 1"),
        _num("verbosity", 0.5, "how much it says when it answers"),
        _num("humour", 0.3, "how often humour is attempted"),
        _num("caution", 0.6, "asks/checks before acting vs just acting"),
        _num("initiative", 0.4, "offers next steps unprompted"),
        _num("directness", 0.5, "blunt at 1, hedged at 0"),
        _num("curiosity", 0.5, "asks follow-up questions"),
        _num("patience", 0.6, "tolerance for slow/unclear input"),
        _num("structure", 0.5, "lists/headings vs flowing prose"),
        _num("detail", 0.5, "depth of explanation when explaining"),
        _num("language_mix", 0.2, "code-switching / mixed-language allowance"),
        Gene("greeting_style", "categorical", "brief",
             choices=("none", "brief", "warm"),
             description="how conversations open"),
        Gene("list_style", "categorical", "mixed",
             choices=("prose", "bullets", "numbered", "mixed"),
             description="preferred list formatting"),
        Gene("signoff_style", "categorical", "none",
             choices=("none", "initial", "name", "warm"),
             description="how longer replies close"),
    )
}

NUMERIC_GENES = tuple(n for n, g in GENES.items() if g.kind == "numeric")
CATEGORICAL_GENES = tuple(n for n, g in GENES.items() if g.kind == "categorical")


def _check_string_not_user_info(value: object, what: str) -> str:
    """Gate every string that reaches the trainer.

    Tier 0 first (secrets), then shape: a trait name or categorical
    value is a short token with no spaces. Anything sentence-shaped is
    treated as user information and refused, because that is what it
    almost certainly is.
    """
    if not isinstance(value, str):
        raise UserInfoRejectedError(
            f"{what} must be a trait name/value token, not "
            f"{type(value).__name__}; user information is not a "
            "training input"
        )
    hits = scan_tier0(value)
    if hits:
        raise TierBlockedError(
            "blocked at genome training ingest, looks like Tier 0 "
            "data: " + ", ".join(hits)
        )
    if not value or len(value) > 64 or any(c.isspace() for c in value):
        raise UserInfoRejectedError(
            f"{what} {value!r} is not a trait token; free text and "
            "personal facts belong in the encrypted memory store, "
            "never in genome training"
        )
    return value


def _check_number(value: object, what: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        # A string where a score belongs is how facts would sneak in.
        if isinstance(value, str):
            _check_string_not_user_info(value, what)
        raise UserInfoRejectedError(
            f"{what} must be a number in [{low}, {high}], not "
            f"{type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise GenomeError(f"{what} must be finite, got {value!r}")
    if not low <= number <= high:
        raise GenomeError(f"{what} {number} is outside [{low}, {high}]")
    return number


def _check_weight(value: object) -> float:
    return _check_number(value, "weight", 0.0, 10.0) or _raise_weight()


def _raise_weight() -> float:
    raise GenomeError("weight must be greater than 0")


def _known_gene(name: object) -> Gene:
    token = _check_string_not_user_info(name, "trait")
    gene = GENES.get(token)
    if gene is None:
        raise GenomeError(
            f"unknown trait gene {token!r}; known genes: "
            + ", ".join(sorted(GENES))
        )
    return gene


@dataclass(frozen=True)
class TraitTarget:
    """A desired trait value: the only thing ``train`` fits to.

    ``value`` is a number in the gene's bounds for numeric genes, or
    one of the allowed choices for categorical genes. There is no
    field a fact, name or secret could hide in.
    """

    trait: str
    value: float | str
    weight: float = 1.0

    def __post_init__(self) -> None:
        gene = _known_gene(self.trait)
        if gene.kind == "numeric":
            object.__setattr__(
                self, "value",
                _check_number(self.value, f"target for {gene.name}",
                              gene.low, gene.high),
            )
        else:
            token = _check_string_not_user_info(
                self.value, f"target for {gene.name}")
            if token not in gene.choices:
                raise GenomeError(
                    f"target for {gene.name} must be one of "
                    f"{gene.choices}, got {token!r}"
                )
            object.__setattr__(self, "value", token)
        object.__setattr__(self, "weight", _check_weight(self.weight))


@dataclass(frozen=True)
class FeedbackSignal:
    """One feedback rating for ``fine_tune``.

    Numeric genes: ``rating`` in [-1, 1] is the direction and strength
    of the wanted change ("more warmth": trait=warmth, rating=+0.5).
    Categorical genes: ``rating`` is the wanted choice instead.
    A rating is a score, not a sentence about the user.
    """

    trait: str
    rating: float | str
    weight: float = 1.0

    def __post_init__(self) -> None:
        gene = _known_gene(self.trait)
        if gene.kind == "numeric":
            object.__setattr__(
                self, "rating",
                _check_number(self.rating, f"rating for {gene.name}",
                              -1.0, 1.0),
            )
        else:
            token = _check_string_not_user_info(
                self.rating, f"rating for {gene.name}")
            if token not in gene.choices:
                raise GenomeError(
                    f"rating for {gene.name} must be one of "
                    f"{gene.choices}, got {token!r}"
                )
            object.__setattr__(self, "rating", token)
        object.__setattr__(self, "weight", _check_weight(self.weight))


def _coerce_targets(items: object) -> list[TraitTarget]:
    return _coerce(items, TraitTarget, {"trait", "value", "weight"}, "target")


def _coerce_feedback(items: object) -> list[FeedbackSignal]:
    return _coerce(items, FeedbackSignal, {"trait", "rating", "weight"},
                   "feedback signal")


def _coerce(items, cls, allowed_keys, what):
    """Accept typed signals, or dicts with exactly the signal fields.

    Anything else -- a string, bytes, a memory entry, a dict carrying
    ``text``/``fact``/``profile``/any extra key -- is refused as user
    information. Extra keys are the smuggling route, so they refuse
    even when the trait fields themselves look clean.
    """
    if isinstance(items, (str, bytes)) or items is None:
        raise UserInfoRejectedError(
            f"{what}s must be {cls.__name__} values, not free text; "
            "user information is not a training input"
        )
    try:
        items = list(items)
    except TypeError:
        raise UserInfoRejectedError(
            f"{what}s must be an iterable of {cls.__name__} values"
        ) from None
    coerced = []
    for item in items:
        if isinstance(item, cls):
            coerced.append(item)
        elif isinstance(item, dict):
            extra = set(item) - allowed_keys
            if extra:
                # Scan first so a secret in an extra field reports as
                # Tier 0, then refuse the shape either way.
                for value in item.values():
                    if isinstance(value, str):
                        hits = scan_tier0(value)
                        if hits:
                            raise TierBlockedError(
                                "blocked at genome training ingest, "
                                "looks like Tier 0 data: "
                                + ", ".join(hits)
                            )
                raise UserInfoRejectedError(
                    f"{what} dict has fields {sorted(extra)} outside "
                    f"{sorted(allowed_keys)}; facts/profile/memory "
                    "belong in the encrypted memory store, never in "
                    "genome training"
                )
            coerced.append(cls(**item))
        else:
            raise UserInfoRejectedError(
                f"{what} must be a {cls.__name__}, not "
                f"{type(item).__name__}; user information is not a "
                "training input"
            )
    return coerced


@dataclass(frozen=True)
class Phenotype:
    """Expressed behaviour parameters, derived from the genome.

    Prompt-independent configuration: numbers and labels only. How a
    caller turns these into behaviour (sampling settings, formatting,
    when to ask first) is the caller's business; the derivation from
    genes to these values is fixed and deterministic.
    """

    max_response_words: int
    target_sentence_words: int
    sampling_temperature: float
    humour_frequency: float
    clarify_threshold: float
    proactive_suggestion_rate: float
    follow_up_question_rate: float
    effective_directness: float
    formality_label: str
    warmth_label: str
    initiative_label: str
    formatting: str
    greeting_style: str
    list_style: str
    signoff_style: str
    code_switching_allowance: float

    def to_dict(self) -> dict:
        return dict(vars(self))


def _band(value: float, low: str, mid: str, high: str) -> str:
    if value < 1 / 3:
        return low
    if value < 2 / 3:
        return mid
    return high


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, value))


@dataclass
class Genome:
    """Trait gene values plus locks. Treated as immutable in practice:
    train/fine_tune/mutate/crossover return a new Genome and never
    modify the one they were given, so a caller can keep the parent
    generation around for the bundle chain.
    """

    values: dict[str, float | str] = field(default_factory=dict)
    locks: frozenset[str] = frozenset()
    revision: int = 0
    schema_version: int = GENOME_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != GENOME_SCHEMA_VERSION:
            raise GenomeError(
                f"genome schema_version {self.schema_version!r} is not "
                f"supported (this build reads v{GENOME_SCHEMA_VERSION})"
            )
        if isinstance(self.revision, bool) or not isinstance(self.revision, int) \
                or self.revision < 0:
            raise GenomeError("genome revision must be a non-negative int")
        merged: dict[str, float | str] = {
            name: gene.default for name, gene in GENES.items()
        }
        for name, value in dict(self.values).items():
            gene = _known_gene(name)
            if gene.kind == "numeric":
                merged[name] = _check_number(
                    value, f"gene {name}", gene.low, gene.high)
            else:
                token = _check_string_not_user_info(value, f"gene {name}")
                if token not in gene.choices:
                    raise GenomeError(
                        f"gene {name} must be one of {gene.choices}, "
                        f"got {token!r}"
                    )
                merged[name] = token
        self.values = merged
        locks = frozenset(self.locks)
        for name in locks:
            _known_gene(name)
        self.locks = locks

    # -- basic access -------------------------------------------------

    def get(self, trait: str) -> float | str:
        return self.values[_known_gene(trait).name]

    def with_locks(self, locks) -> "Genome":
        return Genome(dict(self.values), frozenset(locks),
                      self.revision, self.schema_version)

    def lock(self, *traits: str) -> "Genome":
        return self.with_locks(self.locks | {_known_gene(t).name for t in traits})

    def unlock(self, *traits: str) -> "Genome":
        return self.with_locks(self.locks - {_known_gene(t).name for t in traits})

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "genes": {name: self.values[name] for name in sorted(self.values)},
            "locks": sorted(self.locks),
        }

    @classmethod
    def from_dict(cls, data: object) -> "Genome":
        """Strict load: unknown fields/genes or out-of-bounds values
        refuse. A genome section is never partially loaded."""
        if not isinstance(data, dict):
            raise GenomeError("genome section must be an object")
        extra = set(data) - {"schema_version", "revision", "genes", "locks"}
        if extra:
            raise GenomeError(f"genome section has unknown fields {sorted(extra)}")
        genes = data.get("genes")
        if not isinstance(genes, dict) or set(genes) != set(GENES):
            raise GenomeError(
                "genome section must carry exactly the known genes")
        locks = data.get("locks", [])
        if not isinstance(locks, list) or not all(
                isinstance(x, str) for x in locks):
            raise GenomeError("genome locks must be a list of gene names")
        return cls(
            values=dict(genes),
            locks=frozenset(locks),
            revision=data.get("revision", 0),
            schema_version=data.get("schema_version", GENOME_SCHEMA_VERSION),
        )

    # -- expression ---------------------------------------------------

    def phenotype(self) -> Phenotype:
        """Deterministic genome -> behaviour parameters.

        Mostly direct maps, with two interaction terms (the closest
        thing to epistasis here): warmth softens expressed directness,
        and caution raises the clarify threshold more when initiative
        is low. Same genome in, same phenotype out, every time.
        """
        v = self.values
        warmth, formality = v["warmth"], v["formality"]
        verbosity, humour = v["verbosity"], v["humour"]
        caution, initiative = v["caution"], v["initiative"]
        return Phenotype(
            max_response_words=int(round(40 + verbosity * 560)),
            target_sentence_words=int(round(8 + v["detail"] * 22
                                            + formality * 6)),
            sampling_temperature=round(
                0.2 + 0.5 * humour + 0.2 * v["curiosity"], 4),
            humour_frequency=round(humour * (1 - 0.5 * formality), 4),
            clarify_threshold=round(_clamp01(
                caution * (1.15 - 0.3 * initiative)), 4),
            proactive_suggestion_rate=round(
                initiative * (1 - 0.4 * caution), 4),
            follow_up_question_rate=round(
                v["curiosity"] * (0.4 + 0.6 * warmth), 4),
            effective_directness=round(_clamp01(
                v["directness"] - 0.3 * warmth + 0.1 * formality), 4),
            formality_label=_band(formality, "casual", "neutral", "formal"),
            warmth_label=_band(warmth, "reserved", "friendly", "warm"),
            initiative_label=_band(initiative, "reactive", "balanced",
                                   "proactive"),
            formatting=_band(v["structure"], "prose", "mixed", "structured"),
            greeting_style=v["greeting_style"],
            list_style=v["list_style"],
            signoff_style=v["signoff_style"],
            code_switching_allowance=round(v["language_mix"], 4),
        )

    # -- training (no LLM, no user information) -----------------------

    def train(self, targets, *, epochs: int = 200,
              learning_rate: float = 0.5) -> "Genome":
        """Fit numeric genes to trait targets by gradient descent on
        weighted squared error, projected back into bounds each step.
        Categorical targets are set directly (a discrete gene has no
        gradient). Locked genes do not move, whatever the target says.
        """
        return train_genome(self, targets, epochs=epochs,
                            learning_rate=learning_rate)

    def fine_tune(self, feedback, *, learning_rate: float = 0.05,
                  max_step: float = 0.05) -> "Genome":
        """Small bounded update from feedback ratings. One call moves
        a numeric gene by at most ``max_step``; locks hold."""
        return fine_tune_genome(self, feedback,
                                learning_rate=learning_rate,
                                max_step=max_step)

    # -- inheritance --------------------------------------------------

    def mutate(self, *, rate: float = 0.1, scale: float = 0.1,
               seed: int | None = None) -> "Genome":
        return mutate_genome(self, rate=rate, scale=scale, seed=seed)

    def crossover(self, other: "Genome", *,
                  seed: int | None = None) -> "Genome":
        return crossover_genomes(self, other, seed=seed)

    # -- bundle load/save (lazy import: bundle imports this module) ---

    def save_to_bundle(self, path: str, keys, memory, base_fp: str,
                       **kwargs) -> str:
        """Save this genome inside a signed, encrypted .dna bundle.
        Extra kwargs go to ``persona.bundle.create_bundle`` (adapter,
        generation chain, ...). Returns the manifest hash."""
        from .bundle import create_bundle

        return create_bundle(path, keys, memory, base_fp,
                             genome=self, **kwargs)

    @classmethod
    def load_from_bundle(cls, path: str, keys,
                         allowed_base_fingerprints: set[str],
                         trust_store: dict | None = None) -> "Genome":
        """Load just the genome from a .dna bundle, after the bundle's
        full owner/signature/tamper verification. A bundle with no
        genome section refuses rather than inventing a default."""
        from .bundle import verify_and_load

        loaded = verify_and_load(path, keys, allowed_base_fingerprints,
                                 trust_store=trust_store)
        if loaded.genome is None:
            raise GenomeError("bundle carries no genome section")
        return loaded.genome


def train_genome(genome: Genome, targets, *, epochs: int = 200,
                 learning_rate: float = 0.5) -> Genome:
    if not isinstance(genome, Genome):
        raise GenomeError("train expects a Genome")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise GenomeError("epochs must be a positive int")
    lr = _check_number(learning_rate, "learning_rate", 0.0, 2.0)
    if lr == 0:
        raise GenomeError("learning_rate must be greater than 0")
    coerced = _coerce_targets(targets)
    if not coerced:
        raise GenomeError("train needs at least one trait target")

    values = dict(genome.values)
    numeric: dict[str, list[TraitTarget]] = {}
    for target in coerced:
        if target.trait in genome.locks:
            continue
        if GENES[target.trait].kind == "categorical":
            values[target.trait] = target.value
        else:
            numeric.setdefault(target.trait, []).append(target)

    # Full-batch gradient descent per gene. Genes are independent in
    # the loss, so this is exact and converges geometrically; the
    # projection keeps every iterate inside the gene bounds.
    for _ in range(epochs):
        for trait, trait_targets in numeric.items():
            gene = GENES[trait]
            total_weight = sum(t.weight for t in trait_targets)
            gradient = sum(
                t.weight * (values[trait] - t.value)
                for t in trait_targets
            ) / total_weight
            stepped = values[trait] - lr * gradient
            values[trait] = min(gene.high, max(gene.low, stepped))
    return Genome(values, genome.locks, genome.revision + 1,
                  genome.schema_version)


def fine_tune_genome(genome: Genome, feedback, *,
                     learning_rate: float = 0.05,
                     max_step: float = 0.05) -> Genome:
    if not isinstance(genome, Genome):
        raise GenomeError("fine_tune expects a Genome")
    lr = _check_number(learning_rate, "learning_rate", 0.0, 1.0)
    cap = _check_number(max_step, "max_step", 0.0, 1.0)
    if lr == 0 or cap == 0:
        raise GenomeError("learning_rate and max_step must be > 0")
    coerced = _coerce_feedback(feedback)
    if not coerced:
        raise GenomeError("fine_tune needs at least one feedback signal")

    values = dict(genome.values)
    # Aggregate first so repeated ratings for one trait still respect
    # the per-call step cap instead of stacking past it.
    deltas: dict[str, float] = {}
    for signal in coerced:
        if signal.trait in genome.locks:
            continue
        if GENES[signal.trait].kind == "categorical":
            values[signal.trait] = signal.rating
        else:
            deltas[signal.trait] = deltas.get(signal.trait, 0.0) + \
                lr * signal.rating * signal.weight
    for trait, delta in deltas.items():
        gene = GENES[trait]
        delta = min(cap, max(-cap, delta))
        values[trait] = min(gene.high, max(gene.low, values[trait] + delta))
    return Genome(values, genome.locks, genome.revision + 1,
                  genome.schema_version)


def mutate_genome(genome: Genome, *, rate: float = 0.1,
                  scale: float = 0.1, seed: int | None = None) -> Genome:
    """Random small changes, locks respected, bounds kept by
    reflection. Deterministic for a given seed."""
    rate = _check_number(rate, "mutation rate", 0.0, 1.0)
    scale = _check_number(scale, "mutation scale", 0.0, 1.0)
    rng = random.Random(seed)
    values = dict(genome.values)
    for name in sorted(GENES):
        if name in genome.locks or rng.random() >= rate:
            continue
        gene = GENES[name]
        if gene.kind == "categorical":
            values[name] = rng.choice(gene.choices)
        else:
            moved = values[name] + rng.gauss(0.0, scale)
            # Reflect at the bounds instead of clamping, so repeated
            # mutation does not pile mass exactly on 0 and 1.
            while moved < gene.low or moved > gene.high:
                if moved < gene.low:
                    moved = 2 * gene.low - moved
                if moved > gene.high:
                    moved = 2 * gene.high - moved
            values[name] = moved
    return Genome(values, genome.locks, genome.revision + 1,
                  genome.schema_version)


def crossover_genomes(first: Genome, second: Genome, *,
                      seed: int | None = None) -> Genome:
    """Uniform crossover: each gene from one parent or the other.

    Locks are the union of both parents' locks, and a locked gene
    takes the first parent's value -- a lock means "this does not
    change", including by inheritance.
    """
    if not isinstance(first, Genome) or not isinstance(second, Genome):
        raise GenomeError("crossover expects two Genomes")
    rng = random.Random(seed)
    locks = first.locks | second.locks
    values = {}
    for name in sorted(GENES):
        if name in locks:
            values[name] = first.values[name]
        else:
            values[name] = (first if rng.random() < 0.5 else second).values[name]
    return Genome(values, locks,
                  max(first.revision, second.revision) + 1,
                  first.schema_version)


def inherit_genome(parent: Genome, *, mutation_rate: float = 0.05,
                   mutation_scale: float = 0.05,
                   seed: int | None = None) -> Genome:
    """A child genome: the parent's genes, lightly mutated."""
    return mutate_genome(parent, rate=mutation_rate,
                         scale=mutation_scale, seed=seed)


# Short names matching the feature wording: load / train / fine-tune.
train = train_genome
fine_tune = fine_tune_genome
