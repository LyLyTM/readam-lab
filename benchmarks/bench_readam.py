"""Benchmark tables for readam-lab. Run: python3 benchmarks/bench_readam.py"""
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from readam_lab.core import state_bits_per_param, train, u_bound

SEEDS = range(3)


def avg(**kw):
    vals = [train(seed=s, **kw) for s in SEEDS]
    return {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}


def row(label, r, extra=""):
    print(f"  {label:<38} loss={r['loss']:.5f}  umax={r['u_max']:.2f} "
          f"f>1={r['u_frac_gt1']:.4f}{extra}")


def main():
    t0 = time.time()
    print("== T1 equivalence + U bound (beta1,beta2) ==")
    for b1, b2 in [(0.9, 0.999), (0.9, 0.99), (0.95, 0.999), (0.99, 0.999),
                   (0.99, 0.9)]:
        a = avg(method="adam", beta1=b1, beta2=b2)
        r = avg(method="readam_fp", beta1=b1, beta2=b2)
        print(f"  b1={b1} b2={b2}: adam={a['loss']:.5f} readam_fp="
              f"{r['loss']:.5f} umax={a['u_max']:.2f} f>1={a['u_frac_gt1']:.4f}"
              f" bound={u_bound(b1, b2):.2f}")

    print("== T2 main: bits sweep (stochastic rounding) ==")
    for method in ["adam", "readam", "readam_det", "readam_linear",
                   "lpmm_af", "raw_logv", "raw_dyn", "raw_linear"]:
        for bits in [2, 3, 4, 8]:
            row(f"{method} b={bits}", avg(method=method, bits=bits))

    print("== T3 ablation at 4 bits (det rounding for raw/lpmm) ==")
    for method, kw in [("adam", {}), ("readam_uexact", {}),
                       ("readam_sexact", {}), ("readam", {}),
                       ("readam_det", {}), ("readam_linear", {}),
                       ("lpmm_af", {"stochastic": False}),
                       ("raw_logv", {"stochastic": False})]:
        row(method, avg(method=method, bits=4, **kw))

    print("== T4 sigma structure (4 bits) ==")
    for st in ["flat", "row", "factored", "block", "iid"]:
        for method in ["adam", "readam", "lpmm_af", "raw_logv"]:
            kw = {"stochastic": False} if method in ("lpmm_af", "raw_logv") \
                else {}
            r = avg(method=method, bits=4, structure=st, collect=True, **kw)
            row(f"{st} {method}", r,
                f"  slogerr={r['s_rel_err']:.3f}" if method == "readam"
                else "")

    print("== T5 spread sweep (factored, 4 bits) ==")
    for spread in [0.0, 0.3, 0.5, 0.7, 1.0, 1.4]:
        for method in ["adam", "readam", "raw_logv"]:
            kw = {"stochastic": False} if method == "raw_logv" else {}
            row(f"spread={spread} {method}",
                avg(method=method, bits=4, spread=spread, **kw))

    print("== T6 U clip range x bits ==")
    for clip in [0.5, 1.0, 1.5, 2.0, 4.0]:
        for bits in [3, 4]:
            row(f"clip={clip} b={bits}",
                avg(method="readam", bits=bits, clip=clip))

    print("== T7 beta sweep, readam 4-bit vs adam ==")
    for b1, b2 in [(0.8, 0.999), (0.9, 0.999), (0.95, 0.999), (0.9, 0.99),
                   (0.9, 0.9), (0.99, 0.9)]:
        row(f"adam b1={b1} b2={b2}", avg(method="adam", beta1=b1, beta2=b2))
        row(f"readam b1={b1} b2={b2}",
            avg(method="readam", bits=4, beta1=b1, beta2=b2))

    print("== T8 stagnation: rounding x bits ==")
    for bits in [2, 3, 4, 5]:
        for method in ["readam", "readam_det"]:
            r = avg(method=method, bits=bits)
            row(f"{method} b={bits}", r,
                f"  codechg={r['code_change_frac']:.3f}")

    print("== T9 sparse gradients (keep prob) ==")
    for keep in [1.0, 0.5, 0.1, 0.02]:
        for method in ["adam", "readam", "raw_logv"]:
            kw = {"stochastic": False} if method == "raw_logv" else {}
            row(f"keep={keep} {method}",
                avg(method=method, bits=4, sparse_keep=keep, **kw))

    print("== T10 scale shift at step 300 ==")
    for factor in [0.1, 10.0, 100.0]:
        for method in ["adam", "readam", "readam_sexact", "raw_logv"]:
            kw = {"stochastic": False} if method == "raw_logv" else {}
            row(f"x{factor} {method}",
                avg(method=method, bits=4, shift_step=300,
                    shift_factor=factor, **kw))

    print("== T11 block size (raw/lpmm, 4 bits, det) ==")
    for blk in [8, 32, 64, 256, 1024]:
        for method in ["raw_logv", "lpmm_af"]:
            row(f"block={blk} {method}",
                avg(method=method, bits=4, block=blk, stochastic=False))

    print("== T12 state bits/param by shape ==")
    for shape in [(32, 32), (256, 256), (1024, 1024), (4096, 1024)]:
        cells = "  ".join(
            f"{m}={state_bits_per_param(m, shape):.2f}"
            for m in ["adam_fp32", "raw", "lpmm_af", "readam"])
        print(f"  {shape}: {cells}")
    print(f"  readam 1-D fallback (U4+S8): "
          f"{state_bits_per_param('readam_1d', (4096, 1)):.2f}")

    print("== T13 U code occupancy (entropy / top level) ==")
    for bits in [3, 4, 5]:
        r = avg(method="readam", bits=bits)
        print(f"  b={bits}: entropy={r['code_entropy_bits']:.2f} bits "
              f"top_share={r['code_top_share']:.3f} "
              f"codechg={r['code_change_frac']:.3f}")

    print("== T14 global gradient scale x eps ==")
    for gs, eps in [(1.0, 1e-8), (1e-4, 1e-8), (1e-6, 1e-8), (1e-6, 1e-4),
                    (1e4, 1e-8)]:
        for method in ["adam", "readam"]:
            row(f"gscale={gs:g} eps={eps:g} {method}",
                avg(method=method, bits=4, grad_scale=gs, eps=eps))

    print(f"\nTotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
