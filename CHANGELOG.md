# Changelog

## Unreleased

- Phenotype Compiler v1 (`persona/phenotype_compiler.py`,
  `docs/PHENOTYPE_COMPILER.md`): deterministic canonical phenotype
  prefix with readable gene names and integer-percent values, a
  default 96-token ceiling with deterministic shedding and a visible
  shed log, a policy object enforced as numbers, and an expression
  cache. Token counting takes a tokenizer callable for real counts;
  without one it uses a labelled estimate. The user-side trait
  allowlist is frozen and fail-closed. Synthetic examples only. No
  privacy claim: the MIA gate (AUC \u2264 0.55) is not passed (0.908,
  optional LoRA adapter).

## 0.1.0 — 2026-12-23

Scheduled Thu 24 Dec 2026, 10:00 Asia/Riyadh. Not yet published.
First MVP release, as `zandrix-persona` under Apache-2.0.
The import package and CLI remain `persona`.

In scope:

- Trait genome (`persona/genome.py`): create, train on trait targets,
  fine-tune on feedback ratings, mutate, crossover, inherit, locks.
  Pure stdlib, no LLM, and user information is refused by type —
  facts stay in the separate encrypted memory store and are never
  trained into the DNA.
- `phenotype()` derivation: deterministic behaviour parameters
  (numbers and labels only, no prompt text). Nothing consumes the
  phenotype yet; there is no renderer in this release.
- Signed, encrypted, owner-bound `.dna` bundles: Ed25519 genesis
  binding, X25519 + ChaCha20-Poly1305 payload encryption,
  hash-chained generations, fail-closed verification. A wrong owner,
  a tampered bundle or a base-model mismatch is refused. Ownership
  transfer is not in this release.
- Encrypted memory/profile store with Tier 0 ingest scanning.
- Default install needs no numpy. The synthetic LoRA training path
  is behind the `train` extra; without it the harness reports those
  gates as labelled stubs with the unmeasured caveat, instead of
  failing.

Out of scope, stated plainly:

- No privacy claim for the optional LoRA adapter. The
  membership-inference gate (AUC ≤ 0.55) is not passed; the latest
  synthetic screening measured 0.908.
- No ownership transfer, no engramforge memory package, no phenotype
  renderer, and llmforge does not load `.dna` files yet.
- Synthetic user only. Nothing here has seen real user data.
