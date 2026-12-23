# The genome: DNA training without an LLM

Training DNA does not need an LLM at
all, and it must not train on user information. Human DNA is useful
because it is a genome — genes that express as traits — not because it
memorises a life. This document describes the layer we built to match
that: `persona/genome.py`, plus its section in the `.dna` bundle.

## What a genome is

A genome is a named set of trait genes with bounded values. Numeric
genes are normalised to [0, 1]: warmth, formality, verbosity, humour,
caution, initiative, directness, curiosity, patience, structure,
detail, language_mix (code-switching allowance). Categorical genes
carry one of a fixed set of choices: greeting_style, list_style,
signoff_style. Any gene can be locked, and a locked gene does not
move — not in training, not in fine-tuning, not in mutation, not by
inheritance.

`phenotype()` derives the expressed behaviour parameters from the
genes: response-length budget, sentence-length target, sampling
temperature suggestion, humour frequency, clarify threshold, proactive
suggestion rate, follow-up question rate, effective directness,
formality/warmth/initiative labels, formatting preference, the
categorical styles, code-switching allowance. It is a deterministic
function — same genome, same phenotype — and it returns numbers and
labels only, no prompt text. How a caller turns those parameters into
behaviour is the caller's business. Two interaction terms are in
there deliberately (warmth softens expressed directness; caution
raises the clarify threshold more when initiative is low), because
traits in a person interact and a flat list of independent dials
would pretend otherwise.

Mutation, crossover and inheritance are in as utilities: seeded,
deterministic, bounds kept by reflection, locks respected (crossover
takes the union of both parents' locks, and a locked gene comes from
the first parent). They exist for experimenting with trait
combinations, not because anything in the product breeds assistants.

## Training, fine-tuning, loading

`train(targets)` fits numeric genes to trait targets by gradient
descent on weighted squared error, projected into bounds each step;
categorical targets are set directly, since a discrete gene has no
gradient. `fine_tune(feedback)` takes feedback ratings (direction
and strength in [-1, 1] for numeric genes, a wanted choice for
categorical ones) and moves each gene by at most a capped step per
call, however many ratings stack up. Both return a new genome with
the revision bumped; the parent is left alone for the generation
chain.

All of it is pure stdlib. `persona/genome.py` imports neither torch
nor transformers nor numpy, and `tests/test_genome.py` runs
train → fine-tune → save → load in a subprocess with all three
blocked at the import system, asserting none of them ends up loaded.
That test is the mechanical version of "no LLM needed"; if the path
ever grows a model dependency, it fails loudly.

`save`/`load` go through the existing bundle, unchanged in its
guarantees: the genome is a section of the encrypted payload
(`genome` + `genome_status` in the payload, `genome_status` repeated
in the signed manifest), so it inherits the Ed25519 genesis owner
binding, the X25519 + ChaCha20-Poly1305 payload encryption, the
hash-chained generations and the fail-closed verification order. The
manifest and payload statuses must agree, a declared genome must
parse strictly (exactly the known genes, in bounds) or the whole
bundle refuses, and a bundle written before the genome existed loads
with `genome=None` rather than an invented default. Owner mismatch
and tampering refuse exactly as before. One honest wart: loading
still checks the base-model fingerprint allow-list, because that
check gates the adapter slot and we did not weaken it for the
genome's sake. The genome section itself does not depend on any base
model.

## What training refuses

User information is not a training input, and that is enforced by
types, not by a comment. `train` accepts only `TraitTarget` values
(or dicts with exactly `trait`/`value`/`weight`); `fine_tune` only
`FeedbackSignal` values (or exactly `trait`/`rating`/`weight`).
Trait names must be known genes. String values must be one of a
categorical gene's allowed choices. Extra dict fields — `text`,
`fact`, `profile`, anything — refuse the whole input, because that is
the route facts would take. Free text, bytes, memory entries and
sentence-shaped strings refuse as user information. Every string
that does arrive runs through the Tier 0 scanner first, so a secret
shaped like a credential reports as Tier 0 blocked. Facts, profile
and memory stay where they already were: the separate encrypted
memory store, retrievable and deletable, never trained on.

## Where LoRA and the MIA gate now sit

The LoRA adapter does not go away; it is demoted. The genome is the
core of the DNA. The adapter is an optional expression layer on top,
for the things trait parameters cannot express. That changes what
the membership-inference result means, and we want to state it
carefully:

- The latest screening measured AUC 0.908 on synthetic data (gate:
  ≤ 0.55, CI upper ≤ 0.60, every seed). That is a property of the
  optional adapter trained on style examples, it is not a pass, and
  the gate still applies in full to any adapter we ship. Nothing in
  this change relaxes it, and we make no privacy claim for the
  adapter. The earlier 0.711 was a different,
  earlier configuration; 0.908 is the current screening number.
- The genome core is trained on trait targets and ratings, not on
  examples, so there is no example set for a membership attack
  against the core to be about. That removes that leakage surface
  for the core by construction. It is not a measured privacy result
  and we are not claiming one: trait values are still derived from
  the user's signals, they can still reveal preferences, and that is
  why the genome lives inside the encrypted, owner-bound payload
  like everything else.
- If no adapter is trained, the MIA question does not arise for the
  DNA at all. If one is, gen-v2 and the gate proceed as planned.

## Limits

Fifteen genes is a starting set, not a theory of personality; the
registry will grow, and growing it is a schema-version change so old
bundles keep loading or refuse honestly. Phenotype derivation is
hand-written arithmetic, not learned — the numbers are our current
best mapping, open to revision, and nothing has measured them
against real users. Nothing here has seen real user data; the
work is still synthetic-only in 0.1.0.
