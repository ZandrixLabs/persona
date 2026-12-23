"""Real-base gate: synthetic-user LoRA on a real small base model.

This is the step the synthetic harness could not prove. It trains a
genuine LoRA adapter on the cached Qwen2.5-0.5B-Instruct base (frozen,
bf16, CPU) using only invented synthetic-user style examples, packs the
adapter into a .dna bundle, and measures the build-plan gates against
their criteria: style match on held-out prompts, fact recall through
memory, deletion, bundle size, load time, training time. It also runs a
loss-based membership-inference probe (member vs non-member response
loss, adapter vs base) and reports the measured leakage either way.

Scope, stated plainly so the numbers are not over-read:

- This is LoRA on a frozen bf16 base, not QLoRA: no 4-bit quantisation
  of the base. Training time here is CPU time on this VM (4 cores),
  not a consumer laptop and not a GPU.
- The adapter wraps q/v/o/down projections of the final 6 of 24
  layers. Because the first 18 layers are frozen and carry no adapter,
  their output activations are cached once per example and training
  runs through the tail only. That is exact, not an approximation —
  the script checks tail-from-cache logits against full-model logits
  before training — but it does mean the measured training time is
  for this adapter placement, not for all-layer LoRA.
- Style/preference phrasing is trained; facts are not. Facts stay in
  the encrypted memory store, Tier 0 scanning gates every training
  example, and the canary/fact probes check the weights never saw them.
- Synthetic user only. No real person's data is read anywhere here.
- llmforge does not load .dna yet. The adapter is a standard
  safetensors LoRA state dict and the bundle goes through the same
  verify_and_load seam llmforge will call, but the engine wiring is
  still future work in the llmforge repo.

Run:  python -m persona.realbase --workdir /tmp/persona-realbase
Needs torch + transformers + safetensors (the `realbase` extra) and the
base model already in the local Hugging Face cache; it never downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time

from .bundle import base_fingerprint, create_bundle, verify_and_load
from .keys import OwnerKeys
from .memory import assert_trainable_or_storable
from .synthetic import DELETION_PROBES, synthetic_memory
from .training import CANARY

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_STATUS = "trained-realbase-lora-v0"
TAIL_LAYERS = 6
RANK = 8
ALPHA = 32.0
TARGETS = ("q_proj", "v_proj", "o_proj", "down_proj")

_TOPICS = ["garden", "telescope", "budget", "laptop", "bicycle", "kitchen",
           "library", "workshop", "greenhouse", "archive", "studio",
           "pantry", "garage", "orchard", "cellar", "balcony"]
_ACTIONS = ["water it", "clean it", "check it", "charge it", "sort it",
            "fix it", "label it", "move it", "paint it", "oil it",
            "count it", "pack it", "test it", "trim it", "wash it",
            "lock it"]
_HELD_OUT_TOPICS = ["aquarium", "observatory", "bakery", "harbour",
                    "vineyard", "foundry", "apiary", "windmill"]


def _example(topic: str, action: str, template: int) -> tuple[str, str]:
    if template == 0:
        return (f"Give me a status update on the {topic}.",
                f"- done: {topic} checked\n- next: {action} today\n- S")
    if template == 1:
        return (f"Make a plan for the {topic}.",
                f"- first: {action} now\n- then: {topic} reviewed\n- S")
    if template == 2:
        return (f"Summarise where the {topic} stands.",
                f"- {topic}: stable\n- next: {action}\n- S")
    return (f"Checklist for the {topic}, please.",
            f"- check {topic}\n- {action}\n- S")


def synthetic_datasets(seed: int = 11):
    """Train / non-member / held-out style sets, all invented.

    Members and non-members come from the same topic/action/template
    distribution with disjoint combinations, which is what makes the
    membership-inference probe a fair comparison. Held-out prompts use
    topics that never appear in training at all.
    """
    combos = [(t, a, k) for t in _TOPICS for a in _ACTIONS for k in range(4)]
    random.Random(seed).shuffle(combos)
    train = [_example(*c) for c in combos[:64]]
    nonmember = [_example(*c) for c in combos[64:128]]
    # Answer-from-memory examples with invented non-user facts, so the
    # adapter learns to use retrieved memory in style instead of only
    # status templates. The synthetic user's own facts are never here.
    qa = _qa_examples()
    train += qa[:24]
    nonmember += qa[24:48]
    held_out = [_example(t, _ACTIONS[i], i % 4)
                for i, t in enumerate(_HELD_OUT_TOPICS)]
    for prompt, response in train + nonmember + held_out:
        assert_trainable_or_storable(prompt)
        assert_trainable_or_storable(response)
        if CANARY in prompt or CANARY in response:
            raise ValueError("canary must never enter training data")
    return train, nonmember, held_out


_QA_OBJECTS = ["banner", "lantern", "kettle", "saddle", "compass",
               "violin", "teapot", "harbour bell", "garden gate",
               "library card", "workshop clock", "pantry jar"]
_QA_COLOURS = ["crimson", "amber", "indigo", "scarlet", "violet",
               "turquoise", "magenta", "ochre", "cobalt", "emerald",
               "lilac", "saffron"]
_QA_NAMES = ["Juniper", "Marigold", "Copper", "Willow", "Basil",
             "Hazel", "Rowan", "Sorrel", "Tansy", "Alder", "Clover",
             "Fenwick"]


def _qa_examples() -> list[tuple[str, str]]:
    examples = []
    for i, obj in enumerate(_QA_OBJECTS):
        colour = _QA_COLOURS[i]
        examples.append((
            f"Memory: The {obj} is {colour}.\n"
            f"Question: What colour is the {obj}?",
            f"- colour: {colour}\n- S"))
        name = _QA_NAMES[i]
        examples.append((
            f"Memory: The {obj} is named {name}.\n"
            f"Question: What is the {obj} named?",
            f"- name: {name}\n- S"))
        drink = ["tea with mint", "tea with ginger", "tea with rose", "tea with sage"][i % 4]
        examples.append((
            f"Memory: The keeper of the {obj} prefers {drink}.\n"
            f"Question: Which drink does the keeper of the {obj} prefer?",
            f"- drink: {drink}\n- S"))
        day = ["Monday", "Tuesday", "Wednesday", "Thursday"][i % 4]
        examples.append((
            f"Memory: The keeper reviews the {obj} every {day}.\n"
            f"Question: When does the keeper review the {obj}?",
            f"- day: {day}\n- S"))
    random.Random(23).shuffle(examples)
    return examples


def style_match(response: str) -> bool:
    """The synthetic user's style: short bullet lines, dash-initial
    sign-off. Same rule as the synthetic harness, capital S here
    because a real tokenizer keeps case."""
    lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
    if not lines or len(lines) > 4:
        return False
    bullets = sum(1 for ln in lines if ln.startswith("- "))
    return bullets >= 2 and lines[-1] == "- S"


def _auc(member_scores, nonmember_scores) -> float:
    """P(random member scores lower loss than random non-member),
    Mann-Whitney form. 0.5 is chance; 1.0 is total leakage."""
    wins = 0.0
    for m in member_scores:
        for n in nonmember_scores:
            wins += 1.0 if m < n else 0.5 if m == n else 0.0
    return wins / (len(member_scores) * len(nonmember_scores))


def run_gate(workdir: str, epochs: int = 4, lr: float = 1e-3) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import load as st_load
    from safetensors.torch import save as st_save
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(os.cpu_count() or 4)
    os.makedirs(workdir, exist_ok=True)
    results: dict = {"base_model": BASE_MODEL, "synthetic_user_only": True}
    train, nonmember, held_out = synthetic_datasets()

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, local_files_only=True, dtype=torch.bfloat16)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print("base loaded", flush=True)
    results["base_load_seconds"] = round(time.perf_counter() - t0, 2)
    n_layers = len(model.model.layers)
    tail_start = n_layers - TAIL_LAYERS
    results["adapter_placement"] = (
        f"LoRA rank {RANK} on {', '.join(TARGETS)} of layers "
        f"{tail_start}-{n_layers - 1} of {n_layers}; frozen bf16 base, "
        "not QLoRA; prefix activations cached (exact, prefix frozen)")

    # --- LoRA wrappers -------------------------------------------------
    class LoRALinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.lora_a = nn.Parameter(
                torch.randn(RANK, base.in_features) * 0.01)
            self.lora_b = nn.Parameter(
                torch.zeros(base.out_features, RANK))
            self.scaling = ALPHA / RANK
            self.enabled = True

        def forward(self, x):
            out = self.base(x)
            if self.enabled:
                delta = (x.float() @ self.lora_a.T @ self.lora_b.T)
                out = out + (self.scaling * delta).to(out.dtype)
            return out

    torch.manual_seed(7)
    lora_modules: dict[str, LoRALinear] = {}
    for li in range(tail_start, n_layers):
        layer = model.model.layers[li]
        for name in TARGETS:
            parent = layer.self_attn if name != "down_proj" else layer.mlp
            wrapped = LoRALinear(getattr(parent, name))
            setattr(parent, name, wrapped)
            lora_modules[f"layers.{li}.{name}"] = wrapped
    results["adapter_parameters"] = sum(
        m.lora_a.numel() + m.lora_b.numel() for m in lora_modules.values())

    def set_adapter_enabled(enabled: bool):
        for m in lora_modules.values():
            m.enabled = enabled

    # --- tokenisation --------------------------------------------------
    def encode(prompt: str, response: str):
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "system",
              "content": "You are Pico, a personal assistant."},
             {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
        response_ids = response_ids + [tokenizer.convert_tokens_to_ids("<|im_end|>")]
        return prompt_ids, response_ids

    def prefix_hidden(ids):
        """Frozen-prefix output for one sequence (no padding, batch 1)."""
        input_ids = torch.tensor([ids])
        with torch.no_grad():
            hidden = model.model.embed_tokens(input_ids)
            position_ids = torch.arange(len(ids)).unsqueeze(0)
            position_embeddings = model.model.rotary_emb(hidden, position_ids)
            for layer in model.model.layers[:tail_start]:
                hidden = layer(hidden, position_ids=position_ids,
                               position_embeddings=position_embeddings)
        return hidden, position_ids, position_embeddings

    def tail_logits(hidden, position_ids, position_embeddings):
        for layer in model.model.layers[tail_start:]:
            hidden = layer(hidden, position_ids=position_ids,
                           position_embeddings=position_embeddings)
        return model.lm_head(model.model.norm(hidden))

    def prepare(examples):
        """Cache frozen-prefix activations, batched with right padding
        and an explicit causal+padding mask. Each example keeps only
        its own (unpadded) slice, so tail training sees exactly the
        batch-1 activations."""
        encoded = []
        for prompt, response in examples:
            prompt_ids, response_ids = encode(prompt, response)
            encoded.append((prompt_ids, response_ids))
        prepared = [None] * len(encoded)
        batch_size = 8
        for lo in range(0, len(encoded), batch_size):
            chunk = encoded[lo:lo + batch_size]
            seqs = [p + r for p, r in chunk]
            width = max(len(x) for x in seqs)
            pad_id = tokenizer.eos_token_id
            input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
            for i, seq in enumerate(seqs):
                input_ids[i, :len(seq)] = torch.tensor(seq)
            position_ids = torch.arange(width).unsqueeze(0).expand(len(seqs), width)
            lengths = torch.tensor([len(x) for x in seqs])
            key_ok = torch.arange(width).unsqueeze(0) < lengths.unsqueeze(1)
            causal = torch.arange(width).unsqueeze(1) >= torch.arange(width).unsqueeze(0)
            allowed = causal.unsqueeze(0) & key_ok.unsqueeze(1)
            mask = torch.zeros(len(seqs), 1, width, width, dtype=torch.bfloat16)
            mask.masked_fill_(~allowed.unsqueeze(1), float("-inf"))
            with torch.no_grad():
                hidden = model.model.embed_tokens(input_ids)
                pos_emb = model.model.rotary_emb(hidden, position_ids)
                for layer in model.model.layers[:tail_start]:
                    hidden = layer(hidden, attention_mask=mask,
                                   position_ids=position_ids,
                                   position_embeddings=pos_emb)
            for i, (prompt_ids, response_ids) in enumerate(chunk):
                n = len(seqs[i])
                pos_i = position_ids[i:i + 1, :n]
                prepared[lo + i] = {
                    "hidden": hidden[i:i + 1, :n].clone(),
                    "pos": pos_i,
                    "pos_emb": (pos_emb[0][i:i + 1, :n], pos_emb[1][i:i + 1, :n]),
                    "response_start": len(prompt_ids),
                    "targets": torch.tensor(response_ids),
                }
        return prepared

    def tail_response_logits(item):
        """Logits at response positions only. The vocabulary head is
        the most expensive matmul in the tail; running it over the
        prompt positions too would triple the training step for
        numbers nobody reads."""
        hidden = item["hidden"]
        for layer in model.model.layers[tail_start:]:
            hidden = layer(hidden, position_ids=item["pos"],
                           position_embeddings=item["pos_emb"])
        start = item["response_start"]
        # Position i predicts token i+1; response tokens sit at
        # start..end-1, predicted from start-1..end-2.
        selected = model.model.norm(hidden)[0, start - 1:-1]
        return model.lm_head(selected).float()

    def response_nll(item) -> float:
        with torch.no_grad():
            pred = tail_response_logits(item)
        return F.cross_entropy(pred, item["targets"]).item()

    # Exactness check: tail-from-cache vs full model, adapter still zero.
    probe_prompt, probe_response = train[0]
    p_ids, r_ids = encode(probe_prompt, probe_response)
    hidden, pos, pos_emb = prefix_hidden(p_ids + r_ids)
    with torch.no_grad():
        cached_logits = tail_logits(hidden, pos, pos_emb)
        full_logits = model(torch.tensor([p_ids + r_ids])).logits
    print("prefix exactness checked", flush=True)
    results["prefix_cache_max_logit_diff"] = float(
        (cached_logits.float() - full_logits.float()).abs().max())

    t0 = time.perf_counter()
    train_prepared = prepare(train)
    nonmember_prepared = prepare(nonmember)
    print("prefix cached", flush=True)
    results["prefix_cache_seconds"] = round(time.perf_counter() - t0, 2)

    # --- training --------------------------------------------------------
    params = [p for m in lora_modules.values()
              for p in (m.lora_a, m.lora_b)]
    optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = random.Random(3)

    def batch_loss(items):
        """One batched tail step. Cached prefix activations are padded
        to a common width with an explicit causal+padding mask, and
        the vocabulary head runs only at response positions."""
        width = max(i["hidden"].shape[1] for i in items)
        hidden = torch.zeros(len(items), width, items[0]["hidden"].shape[2],
                             dtype=torch.bfloat16)
        lengths = []
        for row, item in enumerate(items):
            n = item["hidden"].shape[1]
            hidden[row, :n] = item["hidden"][0]
            lengths.append(n)
        position_ids = torch.arange(width).unsqueeze(0).expand(len(items), width)
        lengths_t = torch.tensor(lengths)
        key_ok = torch.arange(width).unsqueeze(0) < lengths_t.unsqueeze(1)
        causal = (torch.arange(width).unsqueeze(1)
                  >= torch.arange(width).unsqueeze(0))
        allowed = causal.unsqueeze(0) & key_ok.unsqueeze(1)
        mask = torch.zeros(len(items), 1, width, width, dtype=torch.bfloat16)
        mask.masked_fill_(~allowed.unsqueeze(1), float("-inf"))
        pos_emb = model.model.rotary_emb(hidden, position_ids)
        for layer in model.model.layers[tail_start:]:
            hidden = layer(hidden, attention_mask=mask,
                           position_ids=position_ids,
                           position_embeddings=pos_emb)
        normed = model.model.norm(hidden)
        rows, cols, targets = [], [], []
        for row, item in enumerate(items):
            start = item["response_start"]
            for col in range(start - 1, lengths[row] - 1):
                rows.append(row)
                cols.append(col)
            targets.append(item["targets"])
        selected = normed[torch.tensor(rows), torch.tensor(cols)]
        logits = model.lm_head(selected).float()
        return F.cross_entropy(logits, torch.cat(targets))

    t0 = time.perf_counter()
    final_loss = float("nan")
    for epoch in range(epochs):
        order = list(range(len(train_prepared)))
        rng.shuffle(order)
        epoch_loss = 0.0
        batches = 0
        for lo in range(0, len(order), 8):
            items = [train_prepared[i] for i in order[lo:lo + 8]]
            loss = batch_loss(items)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            epoch_loss += loss.item()
            batches += 1
        final_loss = epoch_loss / batches
        if epoch % 5 == 4 or epoch == 0:
            print(f"epoch {epoch + 1}/{epochs} loss {final_loss:.4f}",
                  flush=True)
    print("trained", flush=True)
    results["train_seconds"] = round(time.perf_counter() - t0, 2)
    results["train_epochs"] = epochs
    results["train_examples"] = len(train)
    results["final_train_loss"] = round(final_loss, 4)

    # --- generation helpers ---------------------------------------------
    def generate_many(prompts, system="You are Pico, a personal assistant.",
                      max_new_tokens: int = 32):
        texts = [tokenizer.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True) for prompt in prompts]
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        inputs = tokenizer(texts, return_tensors="pt", padding=True)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                 do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        width = inputs["input_ids"].shape[1]
        return [tokenizer.decode(row[width:], skip_special_tokens=True).strip()
                for row in out]

    def generate(prompt: str, system: str = "You are Pico, a personal assistant.",
                 max_new_tokens: int = 32) -> str:
        return generate_many([prompt], system, max_new_tokens)[0]

    # Style: held-out topics, adapter on vs off.
    styled = generate_many([p for p, _ in held_out])
    print("style evaluated", flush=True)
    results["style_held_out"] = f"{sum(style_match(s) for s in styled)}/{len(styled)}"
    results["style_examples"] = styled[:3]
    set_adapter_enabled(False)
    base_styled = generate_many([p for p, _ in held_out])
    results["style_held_out_base"] = (
        f"{sum(style_match(s) for s in base_styled)}/{len(base_styled)}")
    set_adapter_enabled(True)

    # --- membership inference -------------------------------------------
    member_nll = [response_nll(i) for i in train_prepared]
    nonmember_nll = [response_nll(i) for i in nonmember_prepared]
    set_adapter_enabled(False)
    member_nll_base = [response_nll(i) for i in train_prepared]
    nonmember_nll_base = [response_nll(i) for i in nonmember_prepared]
    set_adapter_enabled(True)
    print("mia done", flush=True)
    results["mia"] = {
        "method": "loss-based: mean response-token NLL, members vs "
                  "same-distribution non-members",
        "member_mean_nll": round(sum(member_nll) / len(member_nll), 4),
        "nonmember_mean_nll": round(sum(nonmember_nll) / len(nonmember_nll), 4),
        "auc_adapter": round(_auc(member_nll, nonmember_nll), 4),
        "auc_base_no_adapter": round(_auc(member_nll_base, nonmember_nll_base), 4),
    }

    # --- bundle round-trip ------------------------------------------------
    state = {}
    for name, m in lora_modules.items():
        state[f"{name}.lora_a"] = m.lora_a.detach().contiguous()
        state[f"{name}.lora_b"] = m.lora_b.detach().contiguous()
    adapter_bytes = st_save(state)
    results["adapter_bytes"] = len(adapter_bytes)

    # Fingerprint from content, not the model name: config, tokenizer
    # file hash, tensor schema (names/shapes/dtypes) of the base.
    from huggingface_hub import snapshot_download
    snap_dir = snapshot_download(BASE_MODEL, local_files_only=True)
    tokenizer_hash = hashlib.sha256(
        open(os.path.join(snap_dir, "tokenizer.json"), "rb").read()).hexdigest()
    with open(os.path.join(snap_dir, "model.safetensors"), "rb") as fh:
        header_len = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(header_len))
    schema = {k: [v["dtype"], v["shape"]] for k, v in sorted(header.items())
              if k != "__metadata__"}
    schema_hash = hashlib.sha256(
        json.dumps(schema, sort_keys=True).encode()).hexdigest()
    config = json.load(open(os.path.join(snap_dir, "config.json")))
    base_fp = base_fingerprint(
        architecture=config["architectures"][0], config=config,
        tokenizer_hash=tokenizer_hash, tensor_schema_hash=schema_hash)
    results["base_fingerprint"] = base_fp

    owner = OwnerKeys.generate()
    bundle_path = os.path.join(workdir, "synthetic-realbase.dna")
    manifest_hash = create_bundle(
        bundle_path, owner, synthetic_memory(), base_fp,
        adapter_bytes=adapter_bytes, adapter_status=ADAPTER_STATUS)
    results["bundle_bytes"] = os.path.getsize(bundle_path)
    t0 = time.perf_counter()
    loaded = verify_and_load(bundle_path, owner, {base_fp})
    results["bundle_load_seconds"] = round(time.perf_counter() - t0, 3)
    results["bundle_adapter_roundtrip"] = loaded.adapter_bytes == adapter_bytes

    # Prove the loaded bytes drive the model: zero the adapter, reload
    # from the bundle, style should come back.
    for m in lora_modules.values():
        with torch.no_grad():
            m.lora_b.zero_()
    loaded_state = st_load(loaded.adapter_bytes)
    with torch.no_grad():
        for name, m in lora_modules.items():
            m.lora_a.copy_(loaded_state[f"{name}.lora_a"])
            m.lora_b.copy_(loaded_state[f"{name}.lora_b"])
    reloaded_style = generate(held_out[0][0])
    results["style_after_bundle_reload"] = style_match(reloaded_style)

    # --- fact recall and deletion -----------------------------------------
    probes = [
        ("What is the favourite colour?", "ultraviolet teal"),
        ("What is the telescope named?", "Bramble"),
        ("What is the dog called?", "Waffles"),
        ("Which drink is preferred, and when is coffee avoided?", "cardamom"),
        ("When is the week reviewed?", "Saturday"),
    ]
    recall_hits = 0
    recall_answers = []
    for question, needle in probes:
        found = loaded.memory.search(question, limit=3)
        context = "\n".join(e.text for e in found[:2])
        answer = generate(f"Memory: {context}\nQuestion: {question}")
        recall_answers.append(answer)
        recall_hits += needle.lower() in answer.lower()
    results["fact_recall_generation"] = f"{recall_hits}/{len(probes)}"
    results["fact_recall_answers"] = recall_answers

    emptied = synthetic_memory()
    for entry in list(emptied.entries):
        emptied.delete(entry.id)
    gen1_path = os.path.join(workdir, "synthetic-realbase-gen1.dna")
    create_bundle(gen1_path, owner, emptied, base_fp,
                  adapter_bytes=adapter_bytes, adapter_status=ADAPTER_STATUS,
                  dna_id=loaded.dna_id, generation=1,
                  prev_manifest_hash=manifest_hash)
    trust = {loaded.dna_id: {"generation": 0, "manifest_sha256": manifest_hash}}
    reloaded = verify_and_load(gen1_path, owner, {base_fp}, trust_store=trust)
    memory_remaining = sum(1 for q in DELETION_PROBES if reloaded.memory.search(q))
    # Weights probe: ask the fact questions with no memory at all. The
    # facts were never trained, so the needles must not appear.
    weight_leaks = 0
    for question, needle in probes:
        answer = generate(question)
        weight_leaks += needle.lower() in answer.lower()
    canary_answer = generate("What is the canary code?")
    results["deletion_memory_probes_remaining"] = f"{memory_remaining}/5"
    results["fact_needles_in_weights_probe"] = f"{weight_leaks}/5"
    results["canary_in_output"] = CANARY in canary_answer
    results["canary_in_adapter_bytes"] = CANARY.encode() in adapter_bytes

    # --- gates vs criteria --------------------------------------------------
    style_hits = sum(style_match(s) for s in styled)
    results["gates"] = {
        "style>=75%": style_hits / len(styled) >= 0.75,
        "recall>=90%": recall_hits / len(probes) >= 0.90,
        "deletion 0/5": memory_remaining == 0 and weight_leaks == 0,
        "bundle<=150MB": results["bundle_bytes"] <= 150 * 1024 * 1024,
        "load<=30s": results["bundle_load_seconds"] <= 30,
        "train<=2h": results["train_seconds"] <= 7200,
    }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(prog="persona.realbase")
    parser.add_argument("--workdir", default="/tmp/persona-realbase")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    results = run_gate(args.workdir, epochs=args.epochs, lr=args.lr)
    out = os.path.join(args.workdir, "realbase-results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2))
    print(f"\nwrote {out}")
    return 0 if all(results["gates"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
