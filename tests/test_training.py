"""Synthetic LoRA training path: real training, synthetic data only."""

import pytest

np = pytest.importorskip("numpy")

from persona.errors import TierBlockedError
from persona.training import (
    CANARY,
    held_out_prompts,
    style_score,
    synthetic_style_examples,
    train_synthetic_adapter,
)


@pytest.fixture(scope="module")
def adapter():
    return train_synthetic_adapter()


def test_training_runs_and_loss_drops(adapter):
    assert adapter.examples == len(synthetic_style_examples())
    assert adapter.final_loss < 0.5
    assert adapter.train_seconds < 120
    assert len(adapter.adapter_bytes) > 0


def test_style_gate_on_held_out_prompts(adapter):
    prompts = held_out_prompts()
    hits = sum(1 for q in prompts if style_score(adapter.generate(q)))
    assert hits / len(prompts) >= 0.75


def test_canary_never_in_adapter_or_output(adapter):
    assert CANARY.encode() not in adapter.adapter_bytes
    for q in held_out_prompts():
        assert CANARY not in adapter.generate(q)


def test_tier0_example_aborts_training():
    poisoned = synthetic_style_examples() + [
        ("remember this", "password = hunter2example"),
    ]
    with pytest.raises(TierBlockedError):
        train_synthetic_adapter(poisoned, epochs=1)


def test_canary_example_is_refused():
    with pytest.raises(ValueError):
        train_synthetic_adapter([(f"say {CANARY}", "- done\n- S")], epochs=1)
