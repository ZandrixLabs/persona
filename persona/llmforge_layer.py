"""How llmforge will load a .dna — interface stub, not yet integrated.

The plan is an additive layer: InferenceEngine(model=..., dna="...") in
code and `llmforge serve --dna ...` at server startup only, never
per-request. Existing load paths and both connection methods stay
untouched; no DNA means today's behaviour.

This module is the seam that integration will use. It verifies the
bundle before anything else happens and hands back the memory store and
adapter bytes. It does not import llmforge and nothing in llmforge calls
it yet — that wiring is a later step in the build plan, in the llmforge
repo, and we are not claiming it exists.
"""

from __future__ import annotations

from .bundle import LoadedDna, verify_and_load
from .keys import OwnerKeys


def load_dna_for_engine(
    dna_path: str,
    owner_key_path: str,
    allowed_base_fingerprints: set[str],
    trust_store: dict | None = None,
) -> LoadedDna:
    """Verify-then-load, the only order the engine is allowed to use."""
    keys = OwnerKeys.load(owner_key_path)
    return verify_and_load(
        dna_path, keys, allowed_base_fingerprints, trust_store=trust_store
    )
