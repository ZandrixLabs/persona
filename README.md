# persona

persona builds the Assistant DNA for a personal assistant: one
signed, encrypted `.dna` file per user, carrying the traits that
make their assistant theirs.

The idea is simple enough. A language model is the brain. DNA is
what makes one individual different from another, so we gave the
assistant the same split. Inside a `.dna` file is a genome — named
trait genes like warmth, formality, verbosity, humour, caution,
and initiative — and those values express as behaviour parameters,
the way human DNA expresses as traits. Two assistants on the same
model with different genomes should not feel like the same
assistant with a different name.

Training a genome needs no language model. It fits trait targets
and feedback ratings with plain gradient descent, and it refuses
user information by type: facts about a person belong in the
separate memory store, never trained into the DNA. That boundary
is enforced in the API, not just promised here.

Latest release: **0.1.0**. It is early. Everything so far has run
on a synthetic user, and the limits below are part of the release,
not fine print.

## Install

```
pip install zandrix-persona
```

Python 3.10 or newer. The import package and CLI are both
`persona`. Apache-2.0.

## Try it

Create a synthetic DNA, then verify it:

```bash
python -m persona.cli create-synthetic --out /tmp/synthetic.dna --keys-out /tmp/owner.keys.json
python -m persona.cli verify /tmp/synthetic.dna --keys /tmp/owner.keys.json
python -m persona.cli harness
```

`phenotype()` in the genome API returns numbers and labels — the
expressed traits. Nothing consumes them yet. There is no renderer
turning them into prompt text, and llmforge does not load `.dna`
files. Those are next milestones, not hidden features.

## What 0.1.0 covers

Create, train, fine-tune, mutate, crossover, and inherit a genome.
Derive its phenotype. Save, load, and verify a signed, encrypted,
owner-bound `.dna` bundle: Ed25519 genesis binding, X25519 +
ChaCha20-Poly1305 payload encryption, hash-chained generations,
and rollback and fork checks against a trust store. Verification
fails closed — tampered, wrong-owner, or base-mismatched DNA is
refused.

An optional LoRA adapter can sit on top as an expression layer.
It is trained on synthetic style examples against a real base
model, and its numbers are in `docs/GENOME.md`.

## What it does not cover yet

Ownership transfer. In 0.1.0 a `.dna` stays bound to its owner
key and a different owner is refused; verified transfer is a later
milestone. Memory is a separate package we are building
(engramforge) and is not in this release. Losing the owner private
key means losing the DNA — there is no recovery key in v0. That is
the cost of strict binding, and we would rather state it than
soften it.

## The privacy gate we have not passed

We test the optional adapter for membership inference: can an
attacker tell whether a given example was in its training data?
Our gate is AUC ≤ 0.55. The latest synthetic screening measured
0.908. That is a fail, so we make no privacy claim for the
adapter, and the gate stays where it is until the measurements
pass it.

The genome core is a different case. It trains on trait targets,
not examples, so there is no example set for a membership attack
to be about. That removes the surface by construction; it is not
a measured privacy claim, and we do not present it as one.

Copying a `.dna` file cannot be prevented either. Encryption
makes a copy unusable without the owner's private key, and a
stolen private key is owner-equivalent. A modified loader can
ignore every check here. The claim we can defend is narrower:
our loader refuses tampered, wrong-owner, or base-mismatched DNA,
with the payload encrypted to the owner.

## Layout

- `persona/genome.py` — the trait genome. Pure standard library,
  no model needed.
- `persona/bundle.py` — `.dna` create, verify, load.
- `persona/keys.py` — owner keys. Private keys never enter the
  bundle.
- `persona/memory.py` — profile and memory store for now; facts
  live here, never in genome training.
- `persona/training.py`, `persona/realbase.py` — the synthetic
  LoRA path and its gate measurements.
- `docs/DNA_FILE.md` — what a `.dna` file is, in plain language.
- `docs/FORMAT.md` — the v0 bundle format as implemented.
- `docs/GENOME.md` — the genome layer, and where the adapter and
  the membership-inference gate sit.

## Contributing

Issues and pull requests are welcome. Small reproductions help
most. We read the whole diff and run the test suite before
merging into `dev`; `main` is the released version.

```bash
python -m pytest tests -q
```

## License

Apache-2.0. See `LICENSE`.
