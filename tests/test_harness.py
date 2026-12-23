"""Regression tests: a stub adapter must say why it is a stub.

Before this, any training failure (not just missing numpy) was
swallowed and reported as "numpy unavailable".
"""

from persona.harness import _train_adapter_or_reason, run_harness


def test_training_failure_reason_is_reported():
    def boom():
        raise RuntimeError("synthetic base exploded")

    adapter, reason = _train_adapter_or_reason(boom)
    assert adapter is None
    assert reason == "RuntimeError: synthetic base exploded"


def test_missing_training_is_reported_not_assumed(monkeypatch):
    import persona.harness as harness

    monkeypatch.setattr(harness, "train_synthetic_adapter", None)
    monkeypatch.setattr(harness, "_TRAINING_IMPORT_ERROR",
                        "ModuleNotFoundError: No module named 'numpy'")
    adapter, reason = harness._train_adapter_or_reason()
    assert adapter is None
    assert reason == "ModuleNotFoundError: No module named 'numpy'"


def test_success_returns_adapter_and_no_reason():
    sentinel = object()
    adapter, reason = _train_adapter_or_reason(lambda: sentinel)
    assert adapter is sentinel
    assert reason is None


def test_stub_gates_keep_unmeasured_caveat(monkeypatch, tmp_path):
    # Regression: without numpy (default install, no train extra) the
    # training/style gates report "stub" and their detail lines dropped
    # the "unmeasured" caveat the pass lines carry, failing the suite
    # 92 passed / 1 failed / 1 skipped. A stub must say what is
    # unmeasured, not only why it did not run.
    import persona.harness as harness

    monkeypatch.setattr(
        harness, "_train_adapter_or_reason",
        lambda: (None, "RuntimeError: numpy is required for the "
                       "training path (pip install 'persona[train]')"))
    by_name = {x["test"]: x for x in run_harness(str(tmp_path))}
    for gate in ("training_budget", "style_match"):
        assert by_name[gate]["status"] == "stub", by_name[gate]
        assert "unmeasured" in by_name[gate]["detail"], by_name[gate]
