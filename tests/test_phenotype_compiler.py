"""Synthetic tests only. Run: python3 -m unittest tests.test_phenotype_compiler -v"""
import unittest

from persona.phenotype_compiler import (
    BudgetAccountant, BudgetExceeded, CompileRefused, Gene,
    PhenotypeCompiler, count_tokens, estimate_tokens,
)

POLICY = {"effort_tier": 2, "max_output_tokens": 512, "retrieval_top_k": 5,
          "memory_token_cap": 1024, "self_check_threshold": 0.8,
          "temperature_hint": 0.7, "top_p_hint": 0.9}


def sample_genes():
    return [
        Gene("warmth", 0.8, "assistant", "identity"),
        Gene("directness", 0.9, "assistant", "locked"),
        Gene("humour", 0.3, "assistant", "style"),
        Gene("formality", 0.4, "user", "style"),
        Gene("caution", 0.7, "user", "identity"),
        Gene("precision", 1.0, "assistant", "task"),
    ]


class CompilerTests(unittest.TestCase):
    def test_byte_identical_same_genome(self):
        a = PhenotypeCompiler().compile(sample_genes(), POLICY)
        b = PhenotypeCompiler().compile(sample_genes(), POLICY)
        self.assertEqual(a.text.encode(), b.text.encode())
        self.assertEqual(a.genome_hash, b.genome_hash)

    def test_input_order_invariance(self):
        genes = sample_genes()
        a = PhenotypeCompiler().compile(genes, POLICY)
        b = PhenotypeCompiler().compile(list(reversed(genes)), POLICY)
        self.assertEqual(a.text, b.text)

    def test_volatile_task_last_and_prefix_stable(self):
        base = [g for g in sample_genes() if g.layer != "task"]
        a = PhenotypeCompiler().compile(base + [Gene("precision", 1.0, "assistant", "task")], POLICY)
        b = PhenotypeCompiler().compile(base + [Gene("initiative", 0.5, "assistant", "task")], POLICY)
        self.assertEqual(a.core_prefix, b.core_prefix)   # prefix cache reusable
        self.assertTrue(a.text.startswith(a.core_prefix + "|task:"))
        self.assertIn("precision=100", a.text.split("|task:")[1])

    def test_policy_object_numbers_not_prose(self):
        p = PhenotypeCompiler().compile(sample_genes(), POLICY)
        self.assertEqual(p.policy["max_output_tokens"], 512)
        self.assertEqual(p.policy["retrieval_top_k"], 5)
        self.assertNotIn("512", p.text)

    def test_ceiling_sheds_deterministically_with_log(self):
        genes = [Gene(n, 0.5, "assistant", "style") for n in
                 ("warmth", "humour", "curiosity", "playfulness", "initiative")]
        genes.append(Gene("directness", 0.9, "assistant", "locked"))
        p1 = PhenotypeCompiler(ceiling_tokens=30).compile(genes, {})
        p2 = PhenotypeCompiler(ceiling_tokens=30).compile(list(reversed(genes)), {})
        self.assertLessEqual(p1.tokens, 30)
        self.assertTrue(p1.tokens_are_estimate)
        self.assertTrue(p1.shed)
        self.assertEqual(p1.shed, p2.shed)               # deterministic order
        self.assertNotIn("directness", p1.shed)          # locked never shed
        self.assertIn("directness=90", p1.text)

    def test_task_shed_before_style(self):
        genes = [Gene("warmth", 0.5, "assistant", "style"),
                 Gene("precision", 0.5, "assistant", "task"),
                 Gene("initiative", 0.5, "assistant", "task")]
        p = PhenotypeCompiler(ceiling_tokens=25).compile(genes, {})
        self.assertEqual(p.shed[0], "precision")  # task layer, name-desc first

    def test_unsheddable_core_refused_not_truncated(self):
        genes = [Gene("directness", 0.9, "assistant", "locked"),
                 Gene("warmth", 0.8, "assistant", "identity")]
        with self.assertRaises(BudgetExceeded):
            PhenotypeCompiler(ceiling_tokens=3).compile(genes, {})

    def test_fail_closed_user_fact_gene_refused(self):
        for bad in ("email", "home_address", "date_of_birth", "full_name"):
            with self.assertRaises(CompileRefused):
                PhenotypeCompiler().compile([Gene(bad, 0.5, "user", "style")], {})

    def test_fail_closed_free_text_and_bool_and_range(self):
        with self.assertRaises(CompileRefused):
            PhenotypeCompiler().compile([Gene("warmth", "very", "user", "style")], {})
        with self.assertRaises(CompileRefused):
            PhenotypeCompiler().compile([Gene("warmth", True, "user", "style")], {})
        with self.assertRaises(CompileRefused):
            PhenotypeCompiler().compile([Gene("warmth", 1.5, "user", "style")], {})

    def test_policy_validation(self):
        for bad in ({"effort_tier": 9}, {"max_output_tokens": 1.5},
                    {"unknown_gene": 1}, {"top_p_hint": 2.0}):
            with self.assertRaises(CompileRefused):
                PhenotypeCompiler().compile(sample_genes(), bad)

    def test_conflict_precedence_locked_wins(self):
        genes = [Gene("warmth", 0.2, "assistant", "style"),
                 Gene("warmth", 0.9, "assistant", "locked")]
        p = PhenotypeCompiler().compile(genes, {})
        self.assertIn("warmth=90", p.text)
        self.assertNotIn("warmth=20", p.text)

    def test_same_layer_duplicate_refused(self):
        genes = [Gene("warmth", 0.2, "assistant", "style"),
                 Gene("warmth", 0.9, "assistant", "style")]
        with self.assertRaises(CompileRefused):
            PhenotypeCompiler().compile(genes, {})

    def test_expression_cache_hit(self):
        c = PhenotypeCompiler()
        a = c.compile(sample_genes(), POLICY)
        b = c.compile(sample_genes(), POLICY)
        self.assertFalse(a.cache_hit)
        self.assertTrue(b.cache_hit)
        self.assertEqual(a.text, b.text)

    def test_synthetic_trait_adherence_no_regression(self):
        # Every non-shed gene's quantised value appears exactly once;
        # high traits stay high in the compiled output.
        p = PhenotypeCompiler().compile(sample_genes(), POLICY)  # default 96
        self.assertEqual(p.shed, [])
        for frag in ("directness=90", "warmth=80", "caution=70",
                     "humour=30", "formality=40"):
            self.assertEqual(p.text.count(frag), 1, frag)


class BudgetTests(unittest.TestCase):
    def test_charge_and_remaining(self):
        acct = BudgetAccountant(ceiling_tokens=20)
        cost = acct.charge("core", "x" * 16)
        self.assertEqual(cost, 9)  # ceil(0.55 * 16), fallback estimate
        self.assertTrue(acct.counts_are_estimates)
        self.assertEqual(acct.remaining, 11)
        self.assertEqual(acct.log, [("core", 9, 9)])

    def test_over_budget_charge_refused_and_not_spent(self):
        acct = BudgetAccountant(ceiling_tokens=12)
        acct.charge("core", "x" * 16)
        with self.assertRaises(BudgetExceeded):
            acct.charge("memory", "y" * 16)
        self.assertEqual(acct.spent_tokens, 9)  # refusal spends nothing

    def test_bad_ceiling_refused(self):
        for bad in (0, -1, True, 2.5):
            with self.assertRaises(CompileRefused):
                BudgetAccountant(ceiling_tokens=bad)

    def test_estimate_is_labelled_estimate(self):
        # Calibrated fallback ceil(0.55 * chars), record 132. chars/4
        # undercounted ~2.1x (file 185) and must not come back.
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abcd"), 3)
        self.assertEqual(estimate_tokens("x" * 100), 55)
        self.assertEqual(count_tokens("abcd"), (3, True))

    def test_tokenizer_callable_is_a_real_count(self):
        fake = lambda text: len(text.split(";"))  # synthetic tokenizer
        self.assertEqual(count_tokens("a;b;c", fake), (3, False))
        self.assertEqual(count_tokens("a;b", lambda t: [1, 2, 3, 4]), (4, False))
        acct = BudgetAccountant(ceiling_tokens=96, tokenizer=fake)
        self.assertFalse(acct.counts_are_estimates)
        self.assertEqual(acct.charge("core", "a;b;c"), 3)
        with self.assertRaises(CompileRefused):
            count_tokens("x", lambda t: -1)
        with self.assertRaises(CompileRefused):
            BudgetAccountant(tokenizer="not-callable")

    def test_compiler_with_tokenizer_and_default_ceiling(self):
        # A tokenizer that counts 1 per gene-ish segment: full sample
        # fits the default 96 ceiling, count is real, not an estimate.
        p = PhenotypeCompiler(tokenizer=lambda t: t.count("=")).compile(
            sample_genes(), POLICY)
        self.assertEqual(p.tokens, 6)
        self.assertFalse(p.tokens_are_estimate)
        self.assertEqual(p.shed, [])
        self.assertIn("directness=90", p.text)
        with self.assertRaises(CompileRefused):
            PhenotypeCompiler(ceiling_tokens=0)
        with self.assertRaises(CompileRefused):
            PhenotypeCompiler(tokenizer=42)

    def test_integer_percent_edges(self):
        genes = [Gene("warmth", 0.0, "assistant", "style"),
                 Gene("caution", 1.0, "assistant", "style"),
                 Gene("humour", 0.005, "assistant", "style")]
        p = PhenotypeCompiler().compile(genes, {})
        self.assertIn("warmth=0", p.text)
        self.assertIn("caution=100", p.text)
        self.assertNotIn(".", p.text.split("|", 1)[1].replace("verbosity_pref", ""))


if __name__ == "__main__":
    unittest.main()
