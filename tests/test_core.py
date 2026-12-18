import unittest

import numpy as np

from readam_lab.core import (hybrid_levels, linear_levels, make_problem,
                             quantize_blockwise, quantize_levels,
                             state_bits_per_param, train, u_bound)


class TestLevels(unittest.TestCase):
    def test_hybrid_count_and_range(self):
        for bits in (2, 3, 4, 5, 8):
            lv = hybrid_levels(bits)
            self.assertEqual(len(lv), 2 ** bits)
            self.assertTrue(np.all(np.diff(lv) > 0))
            self.assertAlmostEqual(lv[-1], 1.0)
            self.assertAlmostEqual(lv[0], -1.0)

    def test_hybrid_half_levels_below_point_one(self):
        lv = hybrid_levels(4)
        pos = lv[lv > 0]
        self.assertEqual(int((pos <= 0.1 + 1e-12).sum()), 4)
        self.assertEqual(int((pos > 0.1).sum()), 4)

    def test_linear_levels(self):
        lv = linear_levels(4, clip=2.0)
        self.assertEqual(len(lv), 16)
        self.assertAlmostEqual(lv[-1], 2.0)

    def test_deterministic_nearest_and_clip(self):
        lv = hybrid_levels(4)
        vals, _ = quantize_levels(np.array([5.0, -5.0, 0.31]), lv)
        self.assertEqual(vals[0], 1.0)
        self.assertEqual(vals[1], -1.0)
        self.assertIn(vals[2], lv)

    def test_stochastic_unbiased(self):
        lv = hybrid_levels(3)
        rng = np.random.default_rng(0)
        x = np.full(20000, 0.37)
        vals, _ = quantize_levels(x, lv, stochastic=True, rng=rng)
        self.assertAlmostEqual(float(vals.mean()), 0.37, delta=0.01)


class TestBlockwise(unittest.TestCase):
    def test_linear_zeroes_small_v(self):
        v = np.array([[100.0, 1.0, 0.01, 0.0001]])
        q = quantize_blockwise(v, 4, block=4, kind="linear")
        self.assertEqual(q[0, 3], 0.0)

    def test_log_floor_positive(self):
        v = np.array([[100.0, 1.0, 0.01, 0.0001]])
        q = quantize_blockwise(v, 4, block=4, kind="log")
        self.assertTrue(np.all(q > 0))

    def test_blockwise_absmax_preserved(self):
        x = np.array([[3.0, -1.0, 0.5, 0.25]])
        q = quantize_blockwise(x, 4, block=4, kind="linear")
        self.assertAlmostEqual(q[0, 0], 3.0)


class TestTraining(unittest.TestCase):
    def test_readam_fp_matches_adam(self):
        a = train("adam", seed=1, eps=1e-12)
        r = train("readam_fp", seed=1, eps=1e-12)
        self.assertAlmostEqual(a["loss"], r["loss"], delta=1e-6)

    def test_u_bound_formula(self):
        self.assertAlmostEqual(u_bound(0.9, 0.999), 7.27, delta=0.01)
        self.assertEqual(u_bound(0.99, 0.9), float("inf"))

    def test_u_max_within_bound(self):
        r = train("adam", seed=0, beta1=0.9, beta2=0.999)
        self.assertLessEqual(r["u_max"], u_bound(0.9, 0.999))

    def test_readam_4bit_beats_raw_logv_4bit_det(self):
        # ReAdam carries ~4 bits/param of U; raw carries 4+4. Even so:
        ra = np.mean([train("readam", bits=4, seed=s,
                            stochastic=False)["loss"] for s in range(2)])
        raw = np.mean([train("raw_logv", bits=4, seed=s,
                              stochastic=False)["loss"] for s in range(2)])
        self.assertLess(ra, raw)

    def test_deterministic_2bit_stagnates(self):
        det = train("readam_det", bits=2, seed=0)
        sto = train("readam", bits=2, seed=0)
        self.assertLess(det["code_change_frac"], sto["code_change_frac"])
        self.assertGreater(det["loss"], sto["loss"])

    def test_code_entropy_below_bits(self):
        r = train("readam", bits=4, seed=0)
        self.assertLess(r["code_entropy_bits"], 4.0)
        self.assertGreater(r["code_top_share"], 1 / 16)

    def test_factored_structure_reconstructs_better_than_iid(self):
        f = train("readam", bits=4, seed=0, collect=True,
                  structure="factored")
        i = train("readam", bits=4, seed=0, collect=True, structure="iid")
        self.assertLess(f["s_rel_err"], i["s_rel_err"])

    def test_sparse_and_shift_finite(self):
        r = train("readam", bits=4, seed=0, sparse_keep=0.1,
                  shift_step=300, shift_factor=10.0)
        self.assertTrue(np.isfinite(r["loss"]))

    def test_problem_structures(self):
        for st in ("factored", "iid", "block", "row", "flat"):
            w, sigma = make_problem(32, 32, 0, st, 1.0)
            self.assertEqual(w.shape, (32, 32))
            self.assertTrue(np.all(sigma > 0))


class TestBytes(unittest.TestCase):
    def test_readam_cheaper_than_lpmm_af(self):
        for shape in ((32, 32), (1024, 1024), (4096, 1024)):
            self.assertLess(state_bits_per_param("readam", shape),
                            state_bits_per_param("lpmm_af", shape))

    def test_factored_overhead_shrinks_with_size(self):
        small = state_bits_per_param("readam", (32, 32))
        big = state_bits_per_param("readam", (1024, 1024))
        self.assertGreater(small, big)
        self.assertAlmostEqual(big, 4.0625, delta=0.01)

    def test_raw_bits(self):
        self.assertAlmostEqual(state_bits_per_param("raw", (1024, 1024)),
                               9.0, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
