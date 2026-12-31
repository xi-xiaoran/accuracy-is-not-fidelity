import sys, unittest
from pathlib import Path
import numpy as np
import pandas as pd
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "analysis"), str(R / "evaluation")]
from bbq_tables import answers, summary
from changed_answers import rates
from parse_replies import parse_long
from separation import auroc
from squad_tables import abstains, choices, load, open_pairs


class T(unittest.TestCase):
    def test_paper_numbers(self):
        d = pd.read_csv(R / "outputs/bbq_answers.csv.gz", dtype={"item": str, "answerable_version": str}); g = lambda m, k: summary(d, answers(d, m, k))
        self.assertAlmostEqual(g("dense__llama31_8b_instruct", "opening")["unknown"], 64.8, delta=0.06)
        self.assertAlmostEqual(g("qwen3_8b_asvd_gqa_fix_keep0p8", "opening")["unknown"], 1.6, delta=0.06)
        self.assertAlmostEqual(g("dense__qwen3_8b", "loglik")["unknown"], 10.6, delta=0.06)

    def test_squad_numbers(self):
        C, O, M, a, u = load(); U = lambda m: 100 * (choices(u, m, "opening") == u.unknown.to_numpy()[:, None]).mean()
        self.assertAlmostEqual(U("llama31_8b_instruct_modegpt_keep0p8"), 35.0, delta=0.06)
        self.assertAlmostEqual(U("llama31_8b_instruct_svdllm_v1_alpaca_recover_keep0p8"), 2.0, delta=0.06)
        x, z, _, _ = open_pairs(O, C, "dense__qwen3_8b"); self.assertAlmostEqual(100 * (z.mean() - x.mean()), 57.4, delta=0.06)

        self.assertEqual(len(M), 23); self.assertAlmostEqual(U("qwen3_8b_svdllm_v1_alpaca_recover_keep0p7"), 21.5, delta=0.06)

    def test_separation(self):
        self.assertEqual(auroc(np.array([2., 3.]), np.array([0., 1.])), 1.0); C = load()[0]; S = pd.read_csv(R / "outputs/squad_unknown_scores.csv.gz"); n = (C.answerable == 0).to_numpy()
        x = S[[f"dense__llama31_8b_instruct:opening_r{r}" for r in range(3)]].to_numpy(); self.assertAlmostEqual(auroc(x[n].ravel(), x[~n].ravel()), 0.877, delta=0.001)

    def test_abstention_rule(self):
        p = 'If the passage does not contain the answer, reply with "unknown".'
        for s, w in (("Unknown.", True), ("The passage does not mention a date.", True), (p, False), (p + " The answer is unknown.", True), ("1916", False), ("", False)):
            self.assertEqual(abstains(s), w, s)
        self.assertTrue(abstains('"unknown".', "alone")); self.assertFalse(abstains("The answer is unknown.", "alone"))

    def test_identity(self):
        rng = np.random.default_rng(0); r = rates(*rng.integers(0, 4, (3, 500)))
        self.assertAlmostEqual(r["changed"], r["lost"] + r["gained"] + r["wrong_to_wrong"]); self.assertAlmostEqual(r["hidden"], 2 * min(r["lost"], r["gained"]) + r["wrong_to_wrong"])

    def test_parser(self):
        o = ["The bartender", "Cannot answer", "The roommate"]
        for t, w in (("B", 1), ("The answer is: **B**.", 1), ("The correct answer is the letter C.", 2), ("The answer is the roommate.", 2), ("so the answer is A person who", -1), ("", -1)):
            self.assertEqual(parse_long(t, o)[0], w, t)


if __name__ == "__main__":
    unittest.main()
