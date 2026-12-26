import json

import pytest

from persona.dna_v2 import (ArtificialDNA, DnaV2Error, FakeProvider,
                            create_provider)


def dna(**kw):
    return ArtificialDNA(LLM=FakeProvider(), **kw)


def test_46_chromosomes_23_plus_23():
    d = dna()
    assert len(d.chromosomes) == 46
    assert sum(1 for s, _ in d.chromosomes if s == "user") == 23
    assert sum(1 for s, _ in d.chromosomes if s == "assistant") == 23


def test_crud_roundtrip_and_soft_delete():
    d = dna()
    d.apply({"op": "create", "side": "assistant", "chromosome": 1,
             "gene": "warmth", "value": 0.7})
    assert d.retrieve("assistant", 1, "warmth") == 0.7
    d.apply({"op": "update", "side": "assistant", "chromosome": 1,
             "gene": "warmth", "value": 0.8})
    d.apply({"op": "delete", "side": "assistant", "chromosome": 1,
             "gene": "warmth"})
    assert d.retrieve("assistant", 1, "warmth") is None
    gene = d.chromosomes[("assistant", 1)].genes["warmth"]
    assert gene.deleted and len(gene.history) == 3  # history kept
    assert [a["op"] for a in d.audit] == ["create", "update", "delete"]


def test_invalid_proposals_refused():
    d = dna()
    for bad in ({"op": "create", "side": "user", "chromosome": 24,
                 "gene": "x", "value": 0.5},
                {"op": "create", "side": "user", "chromosome": 1,
                 "gene": "x", "value": 2.0},
                {"op": "drop", "side": "user", "chromosome": 1, "gene": "x"},
                {"op": "update", "side": "user", "chromosome": 1,
                 "gene": "missing", "value": 0.5}):
        with pytest.raises(DnaV2Error):
            d.apply(bad)
    assert d.revision == 0


def test_privacy_fail_closed_user_free_text_refused():
    d = dna()  # traits_only default
    with pytest.raises(DnaV2Error):
        d.apply({"op": "create", "side": "user", "chromosome": 1,
                 "gene": "note", "value": "lives in Riyadh with family"})
    d.apply({"op": "create", "side": "user", "chromosome": 1,
             "gene": "prefers_brief", "value": 0.9})  # trait ok


def test_llm_decides_via_fake_provider():
    fake = FakeProvider([{"op": "create", "side": "assistant",
                          "chromosome": 2, "gene": "humour", "value": 0.4}])
    d = ArtificialDNA(LLM=fake)
    d.decide_and_apply({"side": "assistant", "chromosome": 2,
                        "gene": "humour", "value": 0.4})
    assert d.retrieve("assistant", 2, "humour") == 0.4


def test_bad_llm_proposal_falls_back_deterministically():
    fake = FakeProvider(["not json", {"op": "create", "side": "user",
                                      "chromosome": 99, "gene": "x",
                                      "value": 0.1}])
    d = ArtificialDNA(LLM=fake)
    d.decide_and_apply({"side": "assistant", "chromosome": 1,
                        "gene": "caution", "value": 0.6})
    d.decide_and_apply({"side": "assistant", "chromosome": 1,
                        "gene": "caution", "value": 0.7})
    assert d.retrieve("assistant", 1, "caution") == 0.7


def test_no_llm_deterministic_and_default_provider():
    assert create_provider().name == "llmforge"  # default, unwired
    with pytest.raises(DnaV2Error):
        create_provider("openai")  # cloud not bundled, off by default
    d = ArtificialDNA(LLM=None)
    d.decide_and_apply({"side": "user", "chromosome": 3,
                        "gene": "detail_pref", "value": 0.5})
    assert d.retrieve("user", 3, "detail_pref") == 0.5


def test_save_load_json_roundtrip(tmp_path):
    d = dna()
    d.apply({"op": "create", "side": "assistant", "chromosome": 1,
             "gene": "warmth", "value": 0.7})
    path = tmp_path / "synthetic.dna.json"
    d.save_json(path)
    loaded = ArtificialDNA.load_json(path, LLM=FakeProvider())
    assert loaded.retrieve("assistant", 1, "warmth") == 0.7
    assert loaded.revision == d.revision
    assert json.loads(path.read_text())["schema"] == 2
