# persona

This is where we are building the Assistant DNA: one
signed, encrypted `.dna` file per Personal Assistant user, bound to an
owner key so it cannot be transferred to someone else. The core of the
DNA is a genome — named trait genes (warmth, formality, verbosity,
humour, caution, initiative, ...) whose values express as behaviour
parameters, the way human DNA expresses as traits. Training that genome
needs no LLM at all and takes no user information: it fits trait
targets and feedback ratings with plain gradient descent, and facts
stay in the separate encrypted memory/profile store. A trained LoRA
adapter can sit on top as an optional expression layer.

Status: 0.1.0, synthetic user only. Install with
`pip install zandrix-persona` (Apache-2.0).
The import package and CLI remain `persona`. What the MVP covers is the genome core and the
bundle around it — create, train, fine-tune, mutate, crossover and
inherit a genome, derive its phenotype, and save/load/verify a
signed, encrypted, owner-bound `.dna`. What it does not cover:
ownership transfer (a later milestone; in 0.1.0 a `.dna` stays bound
to its owner key and a different owner is refused), engramforge
memory, any renderer that turns phenotype parameters into prompt
text, and llmforge loading `.dna` files. `phenotype()` returns
numbers and labels only, and nothing consumes them yet. The bundle format, genesis
binding, encryption, fail-closed verification, memory store, genome
layer (`persona/genome.py`, `docs/GENOME.md`) and the nine-test harness
are in. The adapter slot now carries a LoRA adapter
trained on synthetic style examples against a real base model
(Qwen2.5-0.5B-Instruct, frozen bf16 on CPU; `persona/realbase.py`,
results): style 8/8 on held-out topics, fact
recall 5/5 through retrieved memory, deletion 0/5, bundle about
2.7 MB, training about 100 seconds plus prefix caching. A
membership-inference probe found real leakage in our first
configuration (AUC 0.971), a later configuration measured 0.711
and the latest screening measured 0.908 on
synthetic data. All of those are above the gate (AUC ≤ 0.55), so
that gate is measured, not passed, and we make no privacy claim for
the adapter.
That result belongs to the optional adapter; the genome core is
trained on trait targets, not examples, so it has no example set for
a membership attack to be about. That removes the surface by
construction, it is not a measured privacy claim, and the AUC gate
(≤ 0.55) still applies in full to any adapter we ship.
QLoRA on consumer hardware is still unmeasured. llmforge does not
load `.dna` files yet. Nothing here has seen a real user's data.

Defaults we are building to, from the approved research and build plan:
local-first with user-held keys, no recovery key in v0, no issuer
countersignature in v0, exact-base fingerprint allow-list, and the
Tier 0/1/2/3 data classification (secrets and vault data never enter
weights). Losing the owner private key means losing the DNA in v0. That
is the cost of strict binding and we would rather state it than soften
it.

## Layout

- `persona/bundle.py` — `.dna` create/verify/load, DSSE envelopes,
  Ed25519 genesis binding, X25519 + ChaCha20-Poly1305 payload encryption,
  hash-chained generations, rollback/fork checks against a trust store.
- `persona/keys.py` — owner key generation and storage (private keys
  never enter the bundle).
- `persona/genome.py` — the trait genome: bounded numeric/categorical
  genes, deterministic phenotype derivation, train/fine-tune on trait
  targets and feedback ratings only (pure stdlib, no LLM, user
  information refused by type), mutation/crossover/inheritance, locks.
  Saved as a section of the encrypted bundle payload.
- `persona/memory.py` — profile/memory store, keyword retrieval for now,
  Tier 0 ingest scanner, readable export. Facts live here, never in
  genome training.
- `persona/synthetic.py` — the one invented user the prototype runs on.
- `persona/training.py` — synthetic LoRA training on a tiny frozen
  base (numpy, `pip install -e ".[train]"`); Tier 0 scanner enforced
  on every training example, facts never trained, style only.
- `persona/harness.py` — the nine synthetic-user tests, with the
  real-base caveats labelled in every result.
- `persona/realbase.py` — the real-base gate: synthetic-user LoRA on
  the cached Qwen2.5-0.5B-Instruct, gate measurements and the
  membership-inference probe. Needs the
  `realbase` extra and the base already in the local HF cache; it
  never downloads.
- `persona/llmforge_layer.py` — the verify-then-load seam llmforge will
  call; not wired into llmforge yet.
- `docs/FORMAT.md` — the v0 format as implemented.
- `docs/GENOME.md` — the genome layer, and where LoRA and the
  membership-inference gate now sit.

## Run it

```bash
pip install -e .            # genome + bundle core; no numpy needed
pip install -e ".[train]"   # adds numpy for the synthetic LoRA path
python -m persona.cli harness
python -m persona.cli create-synthetic --out /tmp/synthetic.dna --keys-out /tmp/owner.keys.json
python -m persona.cli verify /tmp/synthetic.dna --keys /tmp/owner.keys.json
python -m pytest tests -q
```

## Honest limits

Copying a `.dna` file cannot be prevented; encryption makes a copy
unusable without the owner's private key. A modified loader can ignore
the checks. A stolen private key is owner-equivalent. The claim we can
defend is narrower: in 0.1.0 the bundle is bound to its owner key and
our loader refuses tampered, wrong-owner or base-mismatched DNA, with
the payload encrypted to the owner. That is not a privacy claim about
the optional LoRA adapter, whose membership-inference gate is not
passed (latest synthetic screening AUC 0.908 against a ≤ 0.55 gate),
and it is not a claim that llmforge enforces any of this yet — it does
not load `.dna` files. Trait values can reveal preferences, which is
why the genome sits inside the encrypted payload. Nothing here has
been measured on real users.
