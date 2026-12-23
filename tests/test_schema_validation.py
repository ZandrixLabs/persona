"""Strict-shape regressions for memory sections and bundle records."""
import pytest

from persona.bundle import create_bundle, verify_and_load
from persona.errors import InvalidBundleError, TierBlockedError
from persona.harness import SYNTHETIC_BASE
from persona.keys import OwnerKeys
from persona.memory import MemoryStore
from persona.synthetic import synthetic_memory


@pytest.mark.parametrize("data", [
    {"profile": [], "entries": []},
    {"entries": "not-a-list"},
    {"entries": [{"id": "1", "text": 123}]},
    {"entries": [{"id": 1, "text": "a fact"}]},
    {"entries": [{"id": "1", "text": "a fact", "kind": "secret"}]},
    {"entries": [{"id": "1", "text": "a fact", "extra": True}]},
    {"entries": [{"text": "missing id"}]},
    {"unknown": {}},
    "not-an-object",
])
def test_memory_shape_refused(data):
    with pytest.raises((ValueError, TierBlockedError)):
        MemoryStore.from_dict(data)


def test_tier0_refused_on_load_not_just_ingest():
    data = {"profile": {}, "entries": [
        {"id": "1", "kind": "fact", "text": "password: hunter2"}]}
    with pytest.raises(TierBlockedError):
        MemoryStore.from_dict(data)


def test_valid_memory_round_trip():
    store = synthetic_memory()
    loaded = MemoryStore.from_dict(store.to_dict())
    assert [e.text for e in loaded.entries] == [e.text for e in store.entries]


def test_bundle_still_round_trips(tmp_path):
    keys = OwnerKeys.generate()
    path = str(tmp_path / "a.dna")
    create_bundle(path, keys, synthetic_memory(), SYNTHETIC_BASE)
    loaded = verify_and_load(path, keys, {SYNTHETIC_BASE})
    assert loaded.generation == 0
    assert loaded.memory.profile["assistant_name"] == "Pico"
