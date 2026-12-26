# Artificial DNA v2 (prototype, unreleased)

King's design, 2026-12-26. Persona DNA like biological DNA: genes on
chromosomes, viewable as a double helix. 46 chromosomes — 23 about
the user, 23 about the assistant.

## LLM CRUD

`ArtificialDNA(LLM="llmforge")` — llmforge is the default provider,
other/custom providers register with `@register_provider` (one small
class, `decide(prompt) -> str`, mirroring Proto-One). Cloud providers
are not bundled and are off by default. The LLM proposes one CRUD
operation as JSON (create/retrieve/update/delete, side, chromosome
1–23, gene, value); `persona/dna_v2.py` validates it against a strict
schema before anything is applied. Malformed or out-of-bounds
proposals are refused and a deterministic rule engine decides instead,
so DNA also works with no LLM at all. Deletes are soft (tombstone +
history), every write is audit-logged with a revision number, locked
genes refuse writes.

## Privacy — open decision, fail-closed

Whether user chromosomes may hold private facts is not decided yet.
Earlier rule: never train user information into DNA; facts belong in
engramforge. Until King decides, the default policy is
`privacy="traits_only"`: user chromosomes accept only bounded
trait/preference values, free text is refused. `allow_facts` must be
set explicitly. The MIA gate (AUC ≤ 0.55) is unchanged and no privacy
claim is made. Prototype data is synthetic only.

## Web viewer

`web/helix.html` is a static prototype: load a DNA v2 JSON export
(`save_json`), view the 46 chromosomes as a double helix, train a
synthetic trait. A hosted train/load/view web version is a later
increment.

## Compatibility

`to_dict`/`from_dict` produce a JSON section (`schema: 2`) designed to
ride inside the existing signed, encrypted `.dna` bundle payload.
Wiring it into the bundle format is a later increment; 0.1.0 bundles
are untouched.
