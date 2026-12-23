"""Real-base gate helpers. The gate itself needs torch and the cached
base model, so it runs as `python -m persona.realbase`, not in CI;
these tests pin the data rules and scoring it relies on."""

from persona.realbase import _auc, style_match, synthetic_datasets
from persona.training import CANARY


def test_datasets_are_disjoint_and_canary_free():
    train, nonmember, held_out = synthetic_datasets()
    assert len(train) == len(nonmember) == 88
    assert len(held_out) == 8
    assert not (set(train) & set(nonmember))
    train_topics = {p for p, _ in train}
    for prompt, response in train + nonmember + held_out:
        assert CANARY not in prompt and CANARY not in response
    # Held-out topics never appear in a training prompt.
    for prompt, _ in held_out:
        assert prompt not in train_topics


def test_style_match_rule():
    assert style_match("- done: garden checked\n- next: water it today\n- S")
    assert not style_match("The garden is checked. Water it today.")
    assert not style_match("- done: garden checked\n- next: water it today")
    assert not style_match("")


def test_auc_chance_and_leakage():
    assert _auc([1.0, 2.0], [1.0, 2.0]) == 0.5
    assert _auc([0.1, 0.2], [1.0, 2.0]) == 1.0
    assert _auc([3.0, 4.0], [1.0, 2.0]) == 0.0
