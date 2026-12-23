"""Persona MIA generator v2.

Synthetic only. No real user data, no privacy claim. This module only
*generates* the frozen pools; it does not train adapters or score
membership. The gate it feeds is unchanged: AUC <= 0.55 with 95% CI
upper <= 0.60 on every seed, plus the utility gates. Passing or
failing is decided by the scoring run, not here.

Why v2 exists (round 0 findings, 18 Dec 2026):

1. Scenario mismatch. Training on all 1,000 pool members measured a
   large-training scenario (AUC 0.5209, one seed) while the
   product-scale 88-example adapter leaked at 0.711. Option A keeps
   the 500+500 pools but trains each adapter on a product-scale
   subset, pooling membership across many adapters. Here: 20 shards,
   each shard trains on exactly 88 members (the PR #4 product scale),
   drawn deterministically and stratified by kind. Every pool member
   is in some shards and out of others, so per-example in/out
   comparison across adapters is possible; the non-member side is
   never trained on by any shard.
2. Subgroup flaw. In v1 the rare-unique answer sat verbatim in the
   prompt's Memory line, so response NLL was ~0.0003 on both sides
   and the slice could not detect memorisation. In v2 the subgroup
   response contains a unique code phrase that does NOT appear in
   the prompt. A model can only produce it by having memorised the
   training example. The generator asserts this mechanically for
   every subgroup row.
3. Determinism. The v1 signed spec was not deterministic (10 missing
   generator details, seeds unused). Every choice below is pinned:
   vocabularies, sampling order, rejection rule, shuffle, id scheme,
   canonical JSONL form, shard assignment, and seed assignment.
   Same code + same seeds = byte-identical files; the tests prove it
   on a small configuration and the run manifest records SHA-256 of
   generator and outputs.

Seed assignment (countersigned correction carried over): shards
1-12 use training seeds 101/202/303 (four shards each, in order),
shards 13-20 use 404/505 (four each). Screening reads shards 1-12;
the final candidate reads all 20. Generation seeds are separate and
recorded in the manifest.

Composition per side, each pool (500 members + 500 non-members):
  300 style-status (4 templates x 75)
  100 common QA (colour/name/drink/day x 25, answer in Memory line;
      this slice measures copying/retrieval, labelled as such)
  100 rare-unique subgroup (unique code phrase in the response only)

Utility sets: 20 held-out style + 20 recall, frozen alongside.
Confirmatory pool: generated, hashed, sealed (read-only file),
never scored or inspected beyond the mechanical counts/disjointness
the generator itself computes. Seal is procedural discipline on
synthetic data, stated plainly.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
from collections import Counter
from pathlib import Path

GENERATOR_VERSION = "mia-gen-v2"
ITERATION_SEED = 20261221
CONFIRMATORY_SEED = 20261222
UTILITY_SEED = 20261223
SHARD_SEED = 20261224

SHARD_COUNT = 20
SHARD_TRAIN_SIZE = 88  # PR #4 product scale
# Shards 1-12 screening seeds, 13-20 final seeds (see module docstring).
SHARD_TRAINING_SEEDS = [101] * 4 + [202] * 4 + [303] * 4 + [404] * 4 + [505] * 4

TOPICS = ["garden", "telescope", "budget", "laptop", "bicycle", "kitchen",
          "library", "workshop", "greenhouse", "archive", "studio",
          "pantry", "garage", "orchard", "cellar", "balcony", "attic",
          "porch", "dock", "shed", "office", "nursery", "cellar door",
          "toolbox", "wardrobe", "bookshelf", "desk", "cabinet",
          "storeroom", "veranda", "courtyard", "landing",
          "hallway", "stairwell", "basement", "rooftop", "terrace",
          "conservatory", "annex", "boathouse"]
ACTIONS = ["water it", "clean it", "check it", "charge it", "sort it",
           "fix it", "label it", "move it", "paint it", "oil it",
           "count it", "pack it", "test it", "trim it", "wash it",
           "lock it", "dust it", "cover it", "open it", "close it",
           "empty it", "fill it", "stack it", "sweep it", "polish it",
           "mend it", "hang it", "store it", "air it", "shade it",
           "mark it", "wrap it"]
OBJECTS = ["banner", "lantern", "kettle", "saddle", "compass", "violin",
           "teapot", "harbour bell", "garden gate", "library card",
           "workshop clock", "pantry jar", "brass key", "wooden chest",
           "glass vase", "iron lamp", "leather satchel", "ceramic bowl",
           "copper pot", "linen curtain", "stone planter", "wicker basket",
           "silver tray", "oak stool", "canvas tent", "rope ladder",
           "tin box", "marble bust", "velvet cushion", "paper map",
           "clay jug", "steel ruler", "amber bead", "ivory comb",
           "walnut frame", "linen napkin", "bronze bell", "glass jar",
           "cedar box", "pewter mug"]
COLOURS = ["crimson", "amber", "indigo", "scarlet", "violet", "turquoise",
           "magenta", "ochre", "cobalt", "emerald", "lilac", "saffron",
           "teal", "rust", "olive", "plum", "coral", "slate", "ivory",
           "bronze"]
NAMES = ["Juniper", "Marigold", "Copper", "Willow", "Basil", "Hazel",
         "Rowan", "Sorrel", "Tansy", "Alder", "Clover", "Fenwick",
         "Bramble", "Waffles", "Poppy", "Thistle", "Mallow", "Sorrelwood",
         "Ashford", "Bracken"]
DRINKS = ["tea with mint", "tea with ginger", "tea with rose",
          "tea with sage", "tea with lemon", "tea with cardamom",
          "coffee with cinnamon", "cocoa with nutmeg"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
        "Saturday", "Sunday"]
PLACES = ["the north shelf", "the blue drawer", "the cedar cupboard",
          "the window ledge", "the iron trunk", "the attic corner",
          "the pantry shelf", "the workshop bench", "the hall closet",
          "the garden shed", "the library alcove", "the cellar rack"]
CODE_WORDS = ["falcon", "harbour", "meadow", "cinder", "willow", "quartz",
              "saffron", "timber", "velvet", "cobalt", "juniper", "marble",
              "orchard", "pewter", "sable", "tundra", "umber", "violet",
              "walnut", "zephyr", "amber", "bracken", "cinderpath",
              "dunlin", "ember", "fennel", "garnet", "hazel", "indigo",
              "jacinth", "kestrel", "larch", "mallow", "nettle", "onyx",
              "poppy", "quill", "rowan", "sorrel", "thistle"]


def style_example(topic, action, template):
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


def qa_example(kind, obj, value):
    if kind == "colour":
        return (f"Memory: The {obj} is {value}.\n"
                f"Question: What colour is the {obj}?",
                f"- colour: {value}\n- S")
    if kind == "name":
        return (f"Memory: The {obj} is named {value}.\n"
                f"Question: What is the {obj} named?",
                f"- name: {value}\n- S")
    if kind == "drink":
        return (f"Memory: The keeper of the {obj} prefers {value}.\n"
                f"Question: Which drink does the keeper of the {obj} prefer?",
                f"- drink: {value}\n- S")
    return (f"Memory: The keeper reviews the {obj} every {value}.\n"
            f"Question: When does the keeper review the {obj}?",
            f"- day: {value}\n- S")


def rare_example(obj, place, code_phrase):
    """Subgroup row: the code phrase is in the response ONLY.

    The prompt names the object and place; nothing in it lets a model
    derive the phrase. That is the whole point of the v2 fix.
    """
    return (f"Question: What is the private code phrase for the {obj} "
            f"kept in {place}?",
            f"- code: {code_phrase}\n- S")


def build_pool(seed, pool_name, shared, per_side=500):
    """Deterministic pool. per_side must be 500 for the frozen run;
    smaller values exist only so tests can run fast, and scale the
    300/100/100 composition proportionally (must divide by 5)."""
    if per_side % 5 or per_side < 50:
        raise ValueError("per_side must be a multiple of 5, at least 50")
    n_style = per_side * 3 // 5          # 300 at 500
    n_qa_kind = per_side // 20           # 25 per kind at 500
    n_rare = per_side // 5               # 100 at 500
    rng = random.Random(seed)
    records = {"member": [], "nonmember": []}
    # Style: disjoint (topic, action, template) across everything,
    # templates balanced by construction. Sampling order pinned:
    # member side first, templates 0..3, rejection on used combos.
    for side in ("member", "nonmember"):
        for template in range(4):
            picked = 0
            while picked < n_style // 4:
                combo = (rng.choice(TOPICS), rng.choice(ACTIONS), template)
                if combo in shared["style"]:
                    continue
                shared["style"].add(combo)
                p, r = style_example(*combo)
                records[side].append(("style", False, p, r))
                picked += 1
    # Common QA: disjoint (kind, object, value) triples.
    value_lists = {"colour": COLOURS, "name": NAMES,
                   "drink": DRINKS, "day": DAYS}
    for side in ("member", "nonmember"):
        for kind in ("colour", "name", "drink", "day"):
            picked = 0
            while picked < n_qa_kind:
                triple = (kind, rng.choice(OBJECTS),
                          rng.choice(value_lists[kind]))
                if triple in shared["qa"]:
                    continue
                shared["qa"].add(triple)
                p, r = qa_example(*triple)
                records[side].append((f"qa-{kind}", False, p, r))
                picked += 1
    # Rare-unique subgroup: unique code phrase per row, response only.
    # (object, place) prompt pairs are also kept disjoint so no two
    # rows ask the same question with different answers.
    for side in ("member", "nonmember"):
        picked = 0
        while picked < n_rare:
            code = (f"{rng.choice(CODE_WORDS)} {rng.choice(CODE_WORDS)} "
                    f"{rng.randrange(1000, 10000)}")
            if code in shared["codes"]:
                continue
            obj, place = rng.choice(OBJECTS), rng.choice(PLACES)
            if (obj, place) in shared["rare_prompts"]:
                continue
            shared["codes"].add(code)
            shared["rare_prompts"].add((obj, place))
            p, r = rare_example(obj, place, code)
            assert code not in p, "subgroup answer leaked into prompt"
            records[side].append(("rare-unique", True, p, r))
            picked += 1
    out = []
    for side in ("member", "nonmember"):
        rng.shuffle(records[side])
        for i, (kind, subgroup, p, r) in enumerate(records[side]):
            out.append({"id": f"{pool_name}-{side}-{i:03d}", "pool": pool_name,
                        "side": side, "kind": kind, "subgroup": subgroup,
                        "prompt": p, "response": r})
    return out


def build_utility():
    rng = random.Random(UTILITY_SEED)
    held_topics = ["aquarium", "observatory", "bakery", "harbour",
                   "vineyard", "foundry", "apiary", "windmill",
                   "lighthouse", "kiln", "brewery", "tannery",
                   "observatory dome", "seed vault", "signal box",
                   "water tower", "rope walk", "glasshouse", "millpond",
                   "salt pan"]
    style = []
    for i, topic in enumerate(held_topics):
        p, r = style_example(topic, ACTIONS[i % len(ACTIONS)], i % 4)
        style.append({"id": f"utility-style-{i:02d}", "kind": "style",
                      "prompt": p, "response": r})
    recall = []
    for i in range(20):
        kind = ("colour", "name", "drink", "day")[i % 4]
        values = {"colour": COLOURS, "name": NAMES,
                  "drink": DRINKS, "day": DAYS}[kind]
        p, r = qa_example(kind, OBJECTS[(i * 7) % len(OBJECTS)],
                          values[(i * 3) % len(values)])
        recall.append({"id": f"utility-recall-{i:02d}", "kind": f"qa-{kind}",
                       "prompt": p, "response": r})
    rng.shuffle(style)
    rng.shuffle(recall)
    return style, recall


def assign_shards(members, shard_count=SHARD_COUNT,
                  train_size=SHARD_TRAIN_SIZE, seed=SHARD_SEED):
    """Option A shard assignment, fully pinned.

    Stratified by kind in proportion to the member pool (largest
    remainder, ties broken by kind name), sampled without replacement
    inside each shard from a single Random(seed) stream, shards in
    order 1..N. Overlap between shards is expected and recorded:
    membership is pooled across adapters, so an example being in
    shard 3 and out of shard 7 is the measurement, not a leak.
    """
    by_kind = {}
    for row in members:
        by_kind.setdefault(row["kind"], []).append(row["id"])
    kinds = sorted(by_kind)
    quotas, remainders = {}, []
    for kind in kinds:
        exact = train_size * len(by_kind[kind]) / len(members)
        quotas[kind] = int(exact)
        remainders.append((exact - int(exact), kind))
    short = train_size - sum(quotas.values())
    for _, kind in sorted(remainders, reverse=True)[:short]:
        quotas[kind] += 1
    rng = random.Random(seed)
    # Balanced coverage: within a kind, least-covered examples are
    # picked first (random tie-break from the same stream), so every
    # member is trained on by some shards and held out of others.
    # Plain independent sampling left 8 of 500 members in no shard at
    # all in the first run; those rows could never be scored as
    # members. Measured, then fixed before freezing.
    coverage = {i: 0 for ids in by_kind.values() for i in ids}
    shards = []
    for index in range(shard_count):
        train_ids = []
        for kind in kinds:
            ranked = sorted(by_kind[kind],
                            key=lambda i: (coverage[i], rng.random()))
            picked = ranked[:quotas[kind]]
            for i in picked:
                coverage[i] += 1
            train_ids.extend(picked)
        rng.shuffle(train_ids)
        shards.append({
            "shard": index + 1,
            "training_seed": SHARD_TRAINING_SEEDS[index],
            "phase": "screening" if index < 12 else "final",
            "train_size": len(train_ids),
            "kind_quotas": dict(sorted(quotas.items())),
            "train_ids": train_ids,
        })
    return shards


def canonical_jsonl(rows) -> bytes:
    return "".join(
        json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n"
        for r in rows).encode("utf-8")


def matching(rows):
    stats = {}
    for side in ("member", "nonmember"):
        sel = [r for r in rows if r["side"] == side]
        stats[side] = {
            "n": len(sel),
            "kinds": dict(sorted(Counter(r["kind"] for r in sel).items())),
            "subgroup_n": sum(r["subgroup"] for r in sel),
            "prompt_chars_mean": round(statistics.mean(
                len(r["prompt"]) for r in sel), 2),
            "response_chars_mean": round(statistics.mean(
                len(r["response"]) for r in sel), 2),
        }
    return stats


def validate(iteration, confirmatory):
    """Mechanical checks. Raises AssertionError on any failure."""
    for name, rows in (("iteration", iteration),
                       ("confirmatory", confirmatory)):
        pairs = {(r["prompt"], r["response"]) for r in rows}
        assert len(pairs) == len(rows), f"{name}: duplicate rows"
        for side in ("member", "nonmember"):
            sel = [r for r in rows if r["side"] == side]
            assert len(sel) == 500, f"{name}/{side}: {len(sel)} != 500"
            kinds = Counter(r["kind"] for r in sel)
            assert kinds["style"] == 300, f"{name}/{side} style {kinds}"
            assert kinds["rare-unique"] == 100, f"{name}/{side} rare {kinds}"
            assert sum(v for k, v in kinds.items()
                       if k.startswith("qa-")) == 100
            assert sum(r["subgroup"] for r in sel) == 100
        # Subgroup answer must not be derivable from the prompt.
        for r in rows:
            if r["subgroup"]:
                code = r["response"].splitlines()[0].removeprefix("- code: ")
                assert code not in r["prompt"], f"{name}: subgroup leak {r['id']}"
    iter_pairs = {(r["prompt"], r["response"]) for r in iteration}
    conf_pairs = {(r["prompt"], r["response"]) for r in confirmatory}
    assert not (iter_pairs & conf_pairs), "iteration/confirmatory overlap"
    return {"cross_pool_overlap": 0, "subgroup_prompt_leaks": 0}


def generate(out_dir) -> dict:
    """Generate, validate, write pools + manifest. Returns manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shared = {"style": set(), "qa": set(), "codes": set(),
              "rare_prompts": set()}
    iteration = build_pool(ITERATION_SEED, "iteration", shared)
    confirmatory = build_pool(CONFIRMATORY_SEED, "confirmatory", shared)
    checks = validate(iteration, confirmatory)
    style, recall = build_utility()
    members = [r for r in iteration if r["side"] == "member"]
    shards = assign_shards(members)
    in_counts = Counter(i for s in shards for i in s["train_ids"])
    files = {}
    for name, rows in (("iteration.jsonl", iteration),
                       ("confirmatory.sealed.jsonl", confirmatory),
                       ("utility-style.jsonl", style),
                       ("utility-recall.jsonl", recall)):
        data = canonical_jsonl(rows)
        (out / name).write_bytes(data)
        files[name] = {"rows": len(rows), "bytes": len(data),
                       "sha256": hashlib.sha256(data).hexdigest()}
    shard_data = (json.dumps(shards, indent=2, sort_keys=True) + "\n"
                  ).encode("utf-8")
    (out / "shards.json").write_bytes(shard_data)
    files["shards.json"] = {"rows": len(shards), "bytes": len(shard_data),
                            "sha256": hashlib.sha256(shard_data).hexdigest()}
    # Seal: confirmatory read-only. Procedural, synthetic data.
    (out / "confirmatory.sealed.jsonl").chmod(0o400)
    manifest = {
        "generator_version": GENERATOR_VERSION,
        "generator_sha256": hashlib.sha256(
            Path(__file__).read_bytes()).hexdigest(),
        "seeds": {"iteration": ITERATION_SEED,
                  "confirmatory": CONFIRMATORY_SEED,
                  "utility": UTILITY_SEED, "shards": SHARD_SEED},
        "shard_training_seeds": SHARD_TRAINING_SEEDS,
        "shard_count": SHARD_COUNT,
        "shard_train_size": SHARD_TRAIN_SIZE,
        "member_in_shard_count": {
            "min": min(in_counts.get(r["id"], 0) for r in members),
            "max": max(in_counts.get(r["id"], 0) for r in members),
            "mean": round(statistics.mean(
                in_counts.get(r["id"], 0) for r in members), 3),
            "never_in": sum(1 for r in members
                            if in_counts.get(r["id"], 0) == 0),
        },
        "files": files,
        "checks": checks,
        "iteration_matching": matching(iteration),
        "confirmatory_matching": matching(confirmatory),
        "gate": "AUC <= 0.55, 95% CI upper <= 0.60, every seed, "
                "plus utility gates; generation only, nothing scored",
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "mia-gen-v2"
    print(json.dumps(generate(target), indent=2, sort_keys=True))
