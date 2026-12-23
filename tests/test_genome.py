"""Genome tests: trait layer, no-LLM training, no user information.

The point of this layer is that DNA training
needs no LLM and takes no user information. These tests hold both
lines mechanically: a subprocess with torch/transformers blocked runs
train/fine-tune/save/load, and every shape free text could arrive in
is refused.
"""

import base64
import hashlib
import json
import os
import subprocess
import sys
import zipfile

import pytest

from persona.bundle import create_bundle, load_dna, save_dna, verify_and_load
from persona.errors import OwnerMismatchError, TamperedError, TierBlockedError
from persona.genome import (
    CATEGORICAL_GENES,
    GENES,
    NUMERIC_GENES,
    FeedbackSignal,
    Genome,
    GenomeError,
    TraitTarget,
    UserInfoRejectedError,
    crossover_genomes,
    fine_tune_genome,
    inherit_genome,
    mutate_genome,
    train_genome,
)
from persona.harness import SYNTHETIC_BASE
from persona.keys import OwnerKeys
from persona.memory import MemoryEntry
from persona.synthetic import synthetic_memory


@pytest.fixture()
def owner():
    return OwnerKeys.generate()


def test_defaults_cover_every_gene_in_bounds():
    genome = Genome()
    assert set(genome.values) == set(GENES)
    for name in NUMERIC_GENES:
        assert 0.0 <= genome.values[name] <= 1.0
    for name in CATEGORICAL_GENES:
        assert genome.values[name] in GENES[name].choices


@pytest.mark.parametrize("values", [
    {"warmth": 1.5},                      # out of bounds
    {"warmth": -0.1},
    {"warmth": float("nan")},
    {"warmth": float("inf")},
    {"warmth": True},                     # bool is not a score
    {"nonsense_gene": 0.5},               # unknown gene
    {"list_style": "sparkles"},           # unknown category
    {"list_style": "the user likes lists"},  # free text as a value
])
def test_genome_rejects_bad_values(values):
    with pytest.raises((GenomeError, UserInfoRejectedError)):
        Genome(values)


def test_phenotype_is_deterministic_and_monotonic():
    genome = Genome({"warmth": 0.8, "verbosity": 0.2})
    assert genome.phenotype() == genome.phenotype()
    assert Genome.from_dict(genome.to_dict()).phenotype() == genome.phenotype()
    quiet = Genome({"verbosity": 0.0}).phenotype()
    loud = Genome({"verbosity": 1.0}).phenotype()
    assert quiet.max_response_words < loud.max_response_words
    # Interaction term: warmth softens expressed directness.
    blunt = Genome({"directness": 0.8, "warmth": 0.0}).phenotype()
    soft = Genome({"directness": 0.8, "warmth": 1.0}).phenotype()
    assert soft.effective_directness < blunt.effective_directness


def test_train_fits_targets_and_respects_locks():
    genome = Genome().lock("caution")
    trained = genome.train([
        TraitTarget("warmth", 0.9),
        TraitTarget("verbosity", 0.1),
        TraitTarget("caution", 0.0),          # locked: must not move
        {"trait": "list_style", "value": "bullets"},
    ])
    assert trained.values["warmth"] == pytest.approx(0.9, abs=0.01)
    assert trained.values["verbosity"] == pytest.approx(0.1, abs=0.01)
    assert trained.values["caution"] == genome.values["caution"]
    assert trained.values["list_style"] == "bullets"
    assert trained.revision == genome.revision + 1
    # The parent genome is not modified in place.
    assert genome.values["warmth"] == 0.5


def test_train_weighted_targets_land_between():
    trained = train_genome(Genome(), [
        TraitTarget("humour", 0.0, weight=3.0),
        TraitTarget("humour", 1.0, weight=1.0),
    ])
    assert trained.values["humour"] == pytest.approx(0.25, abs=0.01)


def test_fine_tune_is_bounded_and_respects_locks():
    genome = Genome({"warmth": 0.5}).lock("formality")
    tuned = genome.fine_tune(
        [FeedbackSignal("warmth", 1.0)] * 20
        + [FeedbackSignal("formality", 1.0),
           FeedbackSignal("greeting_style", "warm")],
        learning_rate=0.05, max_step=0.05,
    )
    # Twenty stacked ratings still move warmth by one capped step.
    assert tuned.values["warmth"] == pytest.approx(0.55)
    assert tuned.values["formality"] == genome.values["formality"]
    assert tuned.values["greeting_style"] == "warm"
    down = fine_tune_genome(genome, [FeedbackSignal("warmth", -1.0)])
    assert down.values["warmth"] < 0.5
    # Bounds hold at the edges.
    edge = Genome({"warmth": 0.99}).fine_tune([FeedbackSignal("warmth", 1.0)])
    assert edge.values["warmth"] <= 1.0


@pytest.mark.parametrize("bad", [
    "the user lives in Riyadh and likes tea",          # free-text fact
    ["the user lives in Riyadh and likes tea"],
    [b"warmth=0.9"],
    [MemoryEntry(text="the user likes tea")],          # memory is not input
    [{"trait": "warmth", "value": 0.9, "text": "likes tea"}],
    [{"trait": "warmth", "value": 0.9, "profile": {"name": "x"}}],
    [{"trait": "favourite colour is ultraviolet teal", "value": 0.9}],
    [{"trait": "warmth", "value": "very warm please"}],
    [{"trait": "warmth", "value": None}],
    [TraitTarget.__class__],                           # nonsense type
    None,
    [],
])
def test_train_rejects_user_information(bad):
    with pytest.raises((UserInfoRejectedError, GenomeError)):
        Genome().train(bad)


@pytest.mark.parametrize("bad", [
    "more warmth please, the user said so",
    [FeedbackSignal.__class__],
    [{"trait": "warmth", "rating": 0.5, "note": "user was happy"}],
    [{"trait": "warmth", "rating": "the user loved it"}],
])
def test_fine_tune_rejects_user_information(bad):
    with pytest.raises((UserInfoRejectedError, GenomeError)):
        Genome().fine_tune(bad)


def test_tier0_secrets_refused_in_training_input():
    with pytest.raises(TierBlockedError):
        Genome().train([{"trait": "warmth", "value": 0.9,
                         "text": "my password: hunter2example"}])
    with pytest.raises(TierBlockedError):
        TraitTarget("warmth", "api_key = abcdef123456")
    with pytest.raises(TierBlockedError):
        FeedbackSignal("warmth", "sk-1234567890abcdefghij")


def test_mutation_crossover_inheritance_deterministic_and_bounded():
    parent = Genome({"warmth": 0.9}).lock("caution")
    child_a = mutate_genome(parent, rate=1.0, scale=0.3, seed=42)
    child_b = mutate_genome(parent, rate=1.0, scale=0.3, seed=42)
    assert child_a.values == child_b.values
    assert child_a.values["caution"] == parent.values["caution"]
    for seed in range(50):
        mutated = inherit_genome(parent, mutation_rate=1.0,
                                 mutation_scale=0.5, seed=seed)
        for name in NUMERIC_GENES:
            assert 0.0 <= mutated.values[name] <= 1.0
    other = Genome({"warmth": 0.1, "humour": 0.9})
    crossed = crossover_genomes(parent, other, seed=7)
    assert crossed == crossover_genomes(parent, other, seed=7)
    assert "caution" in crossed.locks
    assert crossed.values["caution"] == parent.values["caution"]
    for name in GENES:
        assert crossed.values[name] in (
            parent.values[name], other.values[name])


def test_genome_dict_round_trip_strict():
    genome = Genome({"warmth": 0.7}).lock("warmth")
    assert Genome.from_dict(genome.to_dict()).to_dict() == genome.to_dict()
    broken = genome.to_dict()
    del broken["genes"]["warmth"]
    with pytest.raises(GenomeError):
        Genome.from_dict(broken)
    broken = genome.to_dict()
    broken["genes"]["warmth"] = 7.0
    with pytest.raises(GenomeError):
        Genome.from_dict(broken)
    broken = genome.to_dict()
    broken["owner_name"] = "someone"
    with pytest.raises(GenomeError):
        Genome.from_dict(broken)


def test_genome_round_trip_through_signed_encrypted_bundle(tmp_path, owner):
    genome = Genome().train([TraitTarget("warmth", 0.85)]).lock("warmth")
    path = str(tmp_path / "with-genome.dna")
    genome.save_to_bundle(path, owner, synthetic_memory(), SYNTHETIC_BASE)
    loaded = load_dna(path, owner, {SYNTHETIC_BASE})
    assert loaded.genome is not None
    assert loaded.genome.to_dict() == genome.to_dict()
    assert Genome.load_from_bundle(path, owner, {SYNTHETIC_BASE}) \
        .to_dict() == genome.to_dict()
    # Genome values are inside the encrypted payload, not plaintext.
    assert b'"warmth"' not in open(path, "rb").read()


def test_bundle_without_genome_still_loads(tmp_path, owner):
    # Pre-genome bundles (and bundles that simply carry no genome)
    # load with genome=None; nothing is invented for them.
    path = str(tmp_path / "plain.dna")
    save_dna(path, owner, synthetic_memory(), SYNTHETIC_BASE)
    loaded = verify_and_load(path, owner, {SYNTHETIC_BASE})
    assert loaded.genome is None
    with pytest.raises(GenomeError):
        Genome.load_from_bundle(path, owner, {SYNTHETIC_BASE})


def test_genome_bundle_owner_mismatch_and_tamper_refuse(tmp_path, owner):
    path = str(tmp_path / "owned.dna")
    create_bundle(path, owner, synthetic_memory(), SYNTHETIC_BASE,
                  genome=Genome({"warmth": 0.8}))
    with pytest.raises(OwnerMismatchError):
        verify_and_load(path, OwnerKeys.generate(), {SYNTHETIC_BASE})

    bad = str(tmp_path / "tampered.dna")
    with zipfile.ZipFile(path) as zin:
        entries = {n: zin.read(n) for n in zin.namelist()}
    payload = bytearray(entries["payload.enc"])
    payload[-1] ^= 0xFF
    entries["payload.enc"] = bytes(payload)
    with zipfile.ZipFile(bad, "w", compression=zipfile.ZIP_STORED) as zout:
        for name, data in entries.items():
            zout.writestr(name, data)
    with pytest.raises(TamperedError):
        verify_and_load(bad, owner, {SYNTHETIC_BASE})


def test_genome_status_mismatch_refused_even_when_resigned(tmp_path, owner):
    # Manifest says genome absent, payload smuggles one in, with valid
    # signatures and hashes: only the cross-check can catch it.
    import persona.bundle as bundle_mod

    path = str(tmp_path / "plain.dna")
    create_bundle(path, owner, synthetic_memory(), SYNTHETIC_BASE)
    with zipfile.ZipFile(path) as zin:
        entries = {n: zin.read(n) for n in zin.namelist()}
    manifest = json.loads(base64.b64decode(
        json.loads(entries["manifest.dsse.json"])["payload"]))
    payload_obj = {
        "memory": synthetic_memory().to_dict(),
        "genome_status": "genome-v1",
        "genome": Genome().to_dict(),
        "adapter_status": "stub-not-trained",
        "adapter_b64": "",
    }
    payload_enc = bundle_mod._encrypt_payload(
        bundle_mod._canonical(payload_obj), owner.public_dict()["x25519"])
    manifest["files"]["payload.enc"] = hashlib.sha256(payload_enc).hexdigest()
    entries["payload.enc"] = payload_enc
    entries["manifest.dsse.json"] = bundle_mod._dsse_sign(manifest, owner)
    bad = str(tmp_path / "smuggled.dna")
    with zipfile.ZipFile(bad, "w", compression=zipfile.ZIP_STORED) as zout:
        for name, data in entries.items():
            zout.writestr(name, data)
    with pytest.raises(TamperedError):
        verify_and_load(bad, owner, {SYNTHETIC_BASE})


def test_train_fine_tune_load_with_no_llm_importable(tmp_path):
    """The whole genome path in a subprocess where torch and
    transformers cannot be imported at all. If any of it secretly
    needed an LLM stack, this fails instead of passing quietly."""
    script = r"""
import importlib.abc
import sys

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"torch", "transformers", "numpy"}:
            raise ImportError(f"{name} is blocked in this test")
        return None

sys.meta_path.insert(0, Blocker())
for blocked in ("torch", "transformers", "numpy"):
    sys.modules.pop(blocked, None)

from persona.genome import FeedbackSignal, Genome, TraitTarget
from persona.harness import SYNTHETIC_BASE
from persona.keys import OwnerKeys
from persona.synthetic import synthetic_memory

genome = Genome().lock("caution")
genome = genome.train([TraitTarget("warmth", 0.9),
                       TraitTarget("verbosity", 0.2)])
genome = genome.fine_tune([FeedbackSignal("humour", 0.5)])
assert genome.phenotype().warmth_label == "warm"

keys = OwnerKeys.generate()
path = sys.argv[1]
genome.save_to_bundle(path, keys, synthetic_memory(), SYNTHETIC_BASE)
loaded = Genome.load_from_bundle(path, keys, {SYNTHETIC_BASE})
assert loaded.to_dict() == genome.to_dict()

for blocked in ("torch", "transformers", "numpy"):
    assert blocked not in sys.modules, blocked
print("no-llm genome path ok")
"""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=repo_root)
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "genome.dna")],
        capture_output=True, text=True, cwd=repo_root, env=env,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "no-llm genome path ok" in result.stdout
