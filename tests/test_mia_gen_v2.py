"""Gen-v2 generator tests. Small pools for speed; frozen run is 500."""
import json
import unittest
from collections import Counter

from persona import mia_gen_v2 as gen


def small_pools():
    shared = {"style": set(), "qa": set(), "codes": set(),
              "rare_prompts": set()}
    iteration = gen.build_pool(gen.ITERATION_SEED, "iteration", shared,
                               per_side=100)
    confirmatory = gen.build_pool(gen.CONFIRMATORY_SEED, "confirmatory",
                                  shared, per_side=100)
    return iteration, confirmatory


class TestGenV2(unittest.TestCase):
    def test_deterministic_bytes(self):
        a, _ = small_pools()
        b, _ = small_pools()
        self.assertEqual(gen.canonical_jsonl(a), gen.canonical_jsonl(b))

    def test_composition_and_disjoint(self):
        iteration, confirmatory = small_pools()
        for rows in (iteration, confirmatory):
            for side in ("member", "nonmember"):
                sel = [r for r in rows if r["side"] == side]
                self.assertEqual(len(sel), 100)
                kinds = Counter(r["kind"] for r in sel)
                self.assertEqual(kinds["style"], 60)
                self.assertEqual(kinds["rare-unique"], 20)
                self.assertEqual(sum(r["subgroup"] for r in sel), 20)
        pairs_a = {(r["prompt"], r["response"]) for r in iteration}
        pairs_b = {(r["prompt"], r["response"]) for r in confirmatory}
        self.assertFalse(pairs_a & pairs_b)

    def test_subgroup_answer_not_in_prompt(self):
        iteration, confirmatory = small_pools()
        for rows in (iteration, confirmatory):
            for r in rows:
                if r["subgroup"]:
                    code = r["response"].splitlines()[0][8:]
                    self.assertNotIn(code, r["prompt"])
                    # No code word-number fragment leaks either.
                    self.assertNotIn(code.split()[-1], r["prompt"])

    def test_shards_product_scale_and_seeds(self):
        members = [{"id": f"m{i}", "kind": "style" if i < 300 else
                    "qa-colour" if i < 400 else "rare-unique"}
                   for i in range(500)]
        shards = gen.assign_shards(members)
        self.assertEqual(len(shards), 20)
        self.assertTrue(all(s["train_size"] == 88 for s in shards))
        self.assertTrue(all(len(set(s["train_ids"])) == 88
                            for s in shards))
        self.assertEqual([s["training_seed"] for s in shards],
                         [101] * 4 + [202] * 4 + [303] * 4 +
                         [404] * 4 + [505] * 4)
        self.assertEqual([s["phase"] for s in shards],
                         ["screening"] * 12 + ["final"] * 8)
        # Deterministic: same input, same shards.
        self.assertEqual(json.dumps(shards, sort_keys=True),
                         json.dumps(gen.assign_shards(members),
                                    sort_keys=True))

    def test_shard_kind_quotas_stratified(self):
        members = [{"id": f"m{i}", "kind": "style" if i < 300 else
                    "qa-colour" if i < 400 else "rare-unique"}
                   for i in range(500)]
        quotas = gen.assign_shards(members)[0]["kind_quotas"]
        self.assertEqual(sum(quotas.values()), 88)
        self.assertGreater(quotas["style"], quotas["rare-unique"])


if __name__ == "__main__":
    unittest.main()
