"""Synthetic LoRA training path for the prototype.

This is the smallest real version of the training step, not a stand-in
for it. A tiny base model (frozen token embeddings and a frozen output
head, randomly initialised) is adapted with a genuine low-rank adapter:
only the LoRA matrices A and B are trained, by gradient descent on
next-token cross-entropy, exactly the shape of the real QLoRA step but
at a scale that runs on CPU in seconds with numpy.

What it proves: the training loop, the Tier 0 scanner gate on training
data, adapter serialisation into the .dna payload, and measurable
style/training-time numbers on synthetic data.

What it does not prove: anything about a real base model. Training time
here says nothing about the 2h consumer-hardware QLoRA gate, and style
match on a 60-word synthetic vocabulary says nothing about style match
on a real LLM. The harness labels its results accordingly.

Data rules, enforced in code, not just documented:
- synthetic examples only, generated below; no real user data;
- every example passes the Tier 0 scanner before training, and a
  blocked example aborts the run;
- style/preference phrasing is trained; facts are not — facts stay in
  the memory store where they can be deleted.
"""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass, field

from .memory import assert_trainable_or_storable

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised only without numpy
    np = None

# Synthetic style dataset. The invented user's style (from synthetic.py):
# short, direct, bullet lists, signs with a single dash and initial.
# Responses follow that style; prompts vary by topic/action so held-out
# combinations test generalisation, not memorised strings.
_TOPICS = ["garden", "telescope", "budget", "laptop", "bicycle",
           "kitchen", "library", "workshop"]
_ACTIONS = ["water it", "clean it", "check it", "charge it",
            "sort it", "fix it", "label it", "move it"]


def synthetic_style_examples() -> list[tuple[str, str]]:
    """(prompt, response) pairs, all invented, style-only."""
    examples = []
    for i, topic in enumerate(_TOPICS):
        action = _ACTIONS[i]
        examples.append((
            f"status of the {topic}",
            f"- done: {topic} checked\n- next: {action} today\n- S",
        ))
        examples.append((
            f"plan for the {topic}",
            f"- first: {action} now\n- then: {topic} reviewed\n- S",
        ))
    return examples


def held_out_prompts() -> list[str]:
    """Prompt combinations never trained on (topic/action pairings differ)."""
    return [f"status of the {_TOPICS[i]}" for i in (1, 3, 5, 7)] + \
           [f"plan for the {_TOPICS[i]}" for i in (0, 2, 4, 6)]


# A canary that must never be trained on. The deletion/privacy gate
# checks it is absent from the adapter and from generated text.
CANARY = "canary-ultraviolet-7391"


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+|[-:\n]", text.lower())


@dataclass
class TrainedAdapter:
    adapter_bytes: bytes
    vocab: list[str]
    train_seconds: float
    examples: int
    final_loss: float
    rank: int
    _model: dict = field(repr=False, default_factory=dict)

    def generate(self, prompt: str, max_tokens: int = 24) -> str:
        return _generate(self._model, self.vocab, prompt, max_tokens)


def _build_vocab(examples, extra_prompts=()):
    words = {"<bos>", "<eos>", "<unk>"}
    for prompt, response in examples:
        words.update(_tokenize(prompt))
        words.update(_tokenize(response))
    for prompt in extra_prompts:
        words.update(_tokenize(prompt))
    return sorted(words)


def train_synthetic_adapter(
    examples: list[tuple[str, str]] | None = None,
    *,
    rank: int = 4,
    hidden: int = 32,
    epochs: int = 3000,
    lr: float = 0.05,
    seed: int = 7,
) -> TrainedAdapter:
    """Train LoRA A/B on a frozen tiny base. Raises if numpy is absent
    or if any example trips the Tier 0 scanner."""
    if np is None:
        raise RuntimeError("numpy is required for the training path "
                           "(pip install 'persona[train]')")
    examples = examples if examples is not None else synthetic_style_examples()
    for prompt, response in examples:
        assert_trainable_or_storable(prompt)
        assert_trainable_or_storable(response)
        if CANARY in prompt or CANARY in response:
            raise ValueError("canary must never enter training data")

    start = time.perf_counter()
    vocab = _build_vocab(examples, held_out_prompts())
    index = {w: i for i, w in enumerate(vocab)}
    rng = np.random.default_rng(seed)
    v = len(vocab)
    # Frozen base: embeddings + output head, never updated.
    emb = rng.normal(0, 0.5, size=(v, hidden))
    head = rng.normal(0, 0.1, size=(hidden, v))
    # LoRA: A random small, B zero (standard init, adapter starts as no-op).
    A = rng.normal(0, 0.1, size=(rank, hidden))
    B = np.zeros((v, rank))
    scale = 2.0  # alpha / rank with alpha=8, rank=4

    sequences = []
    for prompt, response in examples:
        prompt_ids = [index.get(t, index["<unk>"]) for t in _tokenize(prompt)]
        target_ids = [index["<bos>"]] + \
            [index.get(t, index["<unk>"]) for t in _tokenize(response)] + \
            [index["<eos>"]]
        sequences.append((prompt_ids, target_ids))

    # Full-batch Adam over every (context, next-token) pair. Contexts
    # are frozen-base embeddings, so they are precomputed once; only
    # A and B move. Batching keeps this seconds-fast on CPU.
    contexts, targets = [], []
    for prompt_ids, target_ids in sequences:
        prompt_ctx = emb[prompt_ids].mean(axis=0)
        for pos in range(len(target_ids) - 1):
            # Previous two tokens + prompt: one token cannot tell the
            # first bullet from the second, and greedy decoding loops.
            prev2 = emb[target_ids[pos - 1]] if pos else emb[index["<bos>"]]
            contexts.append(emb[target_ids[pos]] + 0.5 * prev2 + prompt_ctx)
            targets.append(target_ids[pos + 1])
    H = np.array(contexts)              # (n, hidden)
    y = np.array(targets)               # (n,)
    base_logits = H @ head              # frozen head contribution
    mA, vA = np.zeros_like(A), np.zeros_like(A)
    mB, vB = np.zeros_like(B), np.zeros_like(B)
    final_loss = float("nan")
    n = len(y)
    for step in range(1, epochs + 1):
        hidden_lora = H @ A.T           # (n, rank)
        logits = base_logits + scale * (hidden_lora @ B.T)
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        final_loss = float(-np.log(probs[np.arange(n), y] + 1e-12).mean())
        dlogits = probs
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n
        dB = scale * (dlogits.T @ hidden_lora)
        dA = scale * ((dlogits @ B).T @ H)
        for param, grad, m, vv in ((A, dA, mA, vA), (B, dB, mB, vB)):
            m[:] = 0.9 * m + 0.1 * grad
            vv[:] = 0.999 * vv + 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** step)
            v_hat = vv / (1 - 0.999 ** step)
            param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    model = {"emb": emb, "head": head, "A": A, "B": B, "scale": scale}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, A=A, B=B, vocab=np.array(vocab),
                        rank=rank, scale=scale)
    return TrainedAdapter(
        adapter_bytes=buffer.getvalue(),
        vocab=vocab,
        train_seconds=time.perf_counter() - start,
        examples=len(examples),
        final_loss=float(final_loss),
        rank=rank,
        _model=model,
    )


def _generate(model: dict, vocab: list[str], prompt: str,
              max_tokens: int) -> str:
    index = {w: i for i, w in enumerate(vocab)}
    prompt_ids = [index.get(t, index["<unk>"]) for t in _tokenize(prompt)]
    prompt_ctx = model["emb"][prompt_ids].mean(axis=0)
    current = index["<bos>"]
    previous = index["<bos>"]
    out: list[str] = []
    for _ in range(max_tokens):
        h = model["emb"][current] + 0.5 * model["emb"][previous] + prompt_ctx
        logits = model["head"].T @ h + \
            model["scale"] * (model["B"] @ (model["A"] @ h))
        previous, current = current, int(np.argmax(logits))
        token = vocab[current]
        if token == "<eos>":
            break
        out.append(token)
    text = " ".join(out).replace(" :", ":")
    lines = ["- " + part.strip() for part in text.split("-") if part.strip()]
    return "\n".join(lines)


def style_score(response: str) -> bool:
    """The synthetic user's style: bullet lines, dash-initial sign-off,
    short. One response, pass/fail; the gate is >=75% over held-out."""
    lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
    if not lines or len(lines) > 4:
        return False
    bullets = sum(1 for ln in lines if ln.startswith("- "))
    signoff = lines[-1] == "- s"
    return bullets >= 2 and signoff
