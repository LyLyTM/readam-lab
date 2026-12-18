"""Toy simulation of ReAdam (arXiv:2612.29311): scale-normalized Adam state.

Adam keeps raw moments (M, V). ReAdam keeps instead
  S_t = sqrt(Vhat_t)            (gradient scale)
  U_t = Mhat_t / S_t            (effective update, bounded, scale-invariant)
with the exact recurrence (paper eq. 4, eps omitted)
  Z_t = G_t / S_{t-1}
  U_t = ((1-a_t) U_{t-1} + a_t Z_t) / sqrt((1-b_t) + b_t Z_t^2)
  S_t = S_{t-1} * sqrt((1-b_t) + b_t Z_t^2)
  a_t = (1-beta1)/(1-beta1^t),  b_t = (1-beta2)/(1-beta2^t)

Compression in the paper: U is quantized to b bits on fixed levels in
[-1, 1] (half the magnitude levels log-spaced in [eps, 0.1], half linear
in [0.1, 1]) with stochastic rounding; S^2 = Vhat is compressed with
Adafactor-style row/column EMAs (rank-1 reconstruction). The parameter
update uses U_t *before* quantization; the quantized U is what is carried
to the next step (paper Algorithm 1, lines 18-19).

Baselines here: raw blockwise-quantized (M, V) (linear / log-V /
companded), and an LPMM-Adafactor-like hybrid (blockwise-quantized M,
factored V). All methods see identical gradient streams per seed.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- quantizers
def hybrid_levels(bits: int, clip: float = 1.0, eps: float = 1e-8) -> np.ndarray:
    """Paper eq. (6): sign bit + magnitude levels, half log in [eps, .1*clip],
    half linear in [.1*clip, clip]. Returns sorted signed levels."""
    if bits < 2:
        raise ValueError("bits >= 2")
    n = 2 ** (bits - 2)  # levels per half, per sign
    lo = eps * clip
    log_part = lo * (0.1 * clip / lo) ** (np.arange(n) / max(n - 1, 1))
    lin_part = 0.1 * clip + 0.9 * clip * np.arange(1, n + 1) / n
    mag = np.concatenate([log_part, lin_part])
    return np.concatenate([-mag[::-1], mag])


def linear_levels(bits: int, clip: float = 1.0) -> np.ndarray:
    """Uniform signed levels on [-clip, clip] with the same count as hybrid."""
    mag = clip * np.arange(1, 2 ** (bits - 1) + 1) / 2 ** (bits - 1)
    return np.concatenate([-mag[::-1], mag])


def quantize_levels(x, levels, stochastic=False, rng=None):
    """Round each entry of x to a level; stochastic = unbiased between the
    two neighbouring levels (paper eq. 7). Returns (values, codes)."""
    x = np.asarray(x, dtype=float)
    idx = np.searchsorted(levels, x)
    idx = np.clip(idx, 1, len(levels) - 1)
    lo, hi = levels[idx - 1], levels[idx]
    if stochastic:
        rng = rng or np.random.default_rng(0)
        span = np.maximum(hi - lo, 1e-300)
        p_hi = np.clip((x - lo) / span, 0.0, 1.0)
        choose_hi = rng.random(x.shape) < p_hi
        codes = np.where(choose_hi, idx, idx - 1)
    else:
        codes = np.where(x - lo <= hi - x, idx - 1, idx)
    # exact hits / out-of-range clamp
    codes = np.where(x <= levels[0], 0, codes)
    codes = np.where(x >= levels[-1], len(levels) - 1, codes)
    return levels[codes], codes


def _blocks(x, block):
    flat = x.ravel()
    for i in range(0, flat.size, block):
        yield i, flat[i:i + block]


def quantize_blockwise(x, bits, block=64, kind="linear", stochastic=False,
                       rng=None):
    """Blockwise absmax quantization. kind: linear | log (positive only) |
    compand (signed sqrt companding; for positive x this is quantizing
    sqrt(x) linearly). Stochastic rounding optional."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    of = out.ravel()
    for i, blk in _blocks(x, block):
        if kind == "hybrid":
            mx = np.abs(blk).max()
            if mx <= 0:
                continue
            if (blk >= 0).all():
                lv = np.concatenate([[0.0],
                                     hybrid_levels(bits)[2 ** (bits - 1):]])
                vals, _ = quantize_levels(blk / mx, lv,
                                          stochastic=stochastic, rng=rng)
                of[i:i + blk.size] = vals * mx
            else:
                vals, _ = quantize_levels(blk / mx, hybrid_levels(bits),
                                          stochastic=stochastic, rng=rng)
                of[i:i + blk.size] = vals * mx
        elif kind == "log":
            mx = blk.max()
            if mx <= 0:
                continue
            lo = mx * 1e-4
            levels_n = 2 ** bits
            t = (np.log(np.maximum(blk, lo)) - np.log(lo)) / (
                np.log(mx) - np.log(lo)) * (levels_n - 1)
            q = _round(t, stochastic, rng)
            q = np.clip(q, 0, levels_n - 1)
            vals = np.exp(np.log(lo) + q / (levels_n - 1)
                          * (np.log(mx) - np.log(lo)))
            of[i:i + blk.size] = np.where(blk <= 0, 0.0, vals)
        elif kind == "compand":
            mx = np.abs(blk).max()
            if mx <= 0:
                continue
            if (blk >= 0).all():
                levels_n = 2 ** bits - 1
                t = np.sqrt(blk / mx) * levels_n
                q = np.clip(_round(t, stochastic, rng), 0, levels_n)
                of[i:i + blk.size] = (q / levels_n) ** 2 * mx
            else:
                levels_n = 2 ** (bits - 1) - 1
                t = np.sign(blk) * np.sqrt(np.abs(blk) / mx) * levels_n
                q = np.clip(_round(t, stochastic, rng), -levels_n, levels_n)
                of[i:i + blk.size] = np.sign(q) * (q / levels_n) ** 2 * mx
        else:  # linear
            mx = np.abs(blk).max()
            if mx <= 0:
                continue
            if (blk >= 0).all():
                levels_n = 2 ** bits - 1
                t = blk / mx * levels_n
                q = np.clip(_round(t, stochastic, rng), 0, levels_n)
                of[i:i + blk.size] = q / levels_n * mx
            else:
                levels_n = 2 ** (bits - 1) - 1
                t = blk / mx * levels_n
                q = np.clip(_round(t, stochastic, rng), -levels_n, levels_n)
                of[i:i + blk.size] = q / levels_n * mx
    return out


def _round(t, stochastic, rng):
    if stochastic:
        rng = rng or np.random.default_rng(0)
        return np.floor(t + rng.random(t.shape))
    return np.round(t)


# ------------------------------------------------------------------- problem
def make_problem(n=32, m=32, seed=0, structure="factored", spread=1.0,
                 outlier_frac=0.0, outlier_scale=50.0):
    """Quadratic 0.5*mean((W-W*)^2); gradient noise std sigma_ij with a
    chosen structure: factored (row x col), iid, block (8x8 blocks),
    row (row scale only). Returns (W*, sigma)."""
    rng = np.random.default_rng(seed)
    w_star = rng.normal(0, 1, (n, m))
    if structure == "factored":
        sigma = np.exp(rng.normal(0, spread, (n, 1))
                       + rng.normal(0, spread, (1, m)))
    elif structure == "iid":
        sigma = np.exp(rng.normal(0, spread * np.sqrt(2), (n, m)))
    elif structure == "block":
        bs = 8
        small = np.exp(rng.normal(0, spread * np.sqrt(2),
                                   (n // bs, m // bs)))
        sigma = np.kron(small, np.ones((bs, bs)))
    elif structure == "row":
        sigma = np.exp(rng.normal(0, spread * np.sqrt(2), (n, 1))) \
            * np.ones((1, m))
    elif structure == "flat":
        sigma = np.ones((n, m))
    else:
        raise ValueError(structure)
    if outlier_frac > 0:
        k = max(1, int(outlier_frac * n * m))
        idx = rng.choice(n * m, k, replace=False)
        sigma.ravel()[idx] *= outlier_scale
    return w_star, sigma


# ------------------------------------------------------------------ training
def train(method="adam", bits=4, block=64, steps=600, lr=0.03,
          beta1=0.9, beta2=0.999, eps=1e-8, seed=0, structure="factored",
          spread=1.0, noise=0.5, clip=1.0, stochastic=True,
          sparse_keep=1.0, shift_step=None, shift_factor=10.0,
          outlier_frac=0.0, outlier_scale=50.0, n=32, m=32,
          grad_scale=1.0, collect=False):
    """Methods:
      adam            full-precision Adam
      readam_fp       exact (U, S) recurrence, no compression
      readam          paper: U quantized (hybrid levels), S Adafactor-factored
      readam_uexact   S factored only
      readam_sexact   U quantized only, S exact
      readam_det      like readam but deterministic rounding of U
      readam_linear   like readam but uniform U levels
      raw_linear / raw_logv / raw_compand / raw_dyn (hybrid levels, DTQ-like)
                                            blockwise-quantized (M, V)
      lpmm_af         blockwise-quantized M + factored V (LPMM-Adafactor-like)
    Returns dict with final loss (mean of last 50), U statistics,
    stagnation fraction, code entropy, S reconstruction error.
    """
    rng = np.random.default_rng(seed + 10_000)
    qrng = np.random.default_rng(seed + 20_000)
    w_star, sigma = make_problem(n, m, seed, structure, spread,
                                 outlier_frac, outlier_scale)
    w = np.zeros((n, m))
    # state
    M = np.zeros((n, m)); V = np.zeros((n, m))
    U = np.zeros((n, m)); S = np.zeros((n, m))
    r_ema = np.zeros(n); c_ema = np.zeros(m)
    levels = (linear_levels(bits, clip) if method == "readam_linear"
              else hybrid_levels(bits, clip))
    losses, u_max, u_frac1, code_hist = [], 0.0, [], np.zeros(len(levels))
    prev_codes, code_changes, code_total = None, 0, 0
    s_rel_err = []
    stoch = stochastic and method != "readam_det"

    for t in range(1, steps + 1):
        sig = sigma * (shift_factor if shift_step and t >= shift_step else 1.0)
        g = (w - w_star) + noise * sig * rng.normal(0, 1, (n, m))
        if sparse_keep < 1.0:
            mask = (rng.random((n, m)) < sparse_keep).astype(float)
            g = g * mask / sparse_keep
        g = g * grad_scale
        losses.append(0.5 * np.mean((w - w_star) ** 2))

        if method in ("adam", "raw_linear", "raw_logv", "raw_compand",
                      "raw_dyn", "lpmm_af"):
            M = beta1 * M + (1 - beta1) * g
            if method == "lpmm_af":
                r_ema = beta2 * r_ema + (1 - beta2) * (g ** 2).sum(axis=1)
                c_ema = beta2 * c_ema + (1 - beta2) * (g ** 2).sum(axis=0)
                rh = r_ema / (1 - beta2 ** t)
                ch = c_ema / (1 - beta2 ** t)
                vhat = np.outer(rh, ch) / max(rh.sum(), 1e-300)
            else:
                V = beta2 * V + (1 - beta2) * g ** 2
                vhat = V / (1 - beta2 ** t)
            mhat = M / (1 - beta1 ** t)
            u = mhat / (np.sqrt(vhat) + eps)
            w = w - lr * u
            if method.startswith("raw") or method == "lpmm_af":
                kind_m = {"raw_compand": "compand",
                          "raw_dyn": "hybrid"}.get(method, "linear")
                M = quantize_blockwise(M, bits, block, kind_m,
                                       stochastic=stoch, rng=qrng)
            if method.startswith("raw"):
                kind_v = {"raw_linear": "linear", "raw_logv": "log",
                          "raw_compand": "compand",
                          "raw_dyn": "hybrid"}[method]
                V = quantize_blockwise(V, bits, block, kind_v,
                                       stochastic=stoch, rng=qrng)
        else:  # ReAdam family
            a_t = (1 - beta1) / (1 - beta1 ** t)
            b_t = (1 - beta2) / (1 - beta2 ** t)
            if method in ("readam", "readam_uexact", "readam_det",
                          "readam_linear"):
                if t == 1:
                    s_prev = np.abs(g)
                    u = np.sign(g)
                else:
                    rh = r_ema / (1 - beta2 ** (t - 1))
                    ch = c_ema / (1 - beta2 ** (t - 1))
                    s_prev = np.sqrt(np.outer(rh, ch)
                                     / max(rh.sum(), 1e-300))
                    z = g / (s_prev + eps)
                    u = ((1 - a_t) * U + a_t * z) / (
                        np.sqrt((1 - b_t) + b_t * z ** 2) + eps)
                r_ema = beta2 * r_ema + (1 - beta2) * (g ** 2).sum(axis=1)
                c_ema = beta2 * c_ema + (1 - beta2) * (g ** 2).sum(axis=0)
                if collect and t % 100 == 0:
                    rh = r_ema / (1 - beta2 ** t)
                    ch = c_ema / (1 - beta2 ** t)
                    s_fact = np.sqrt(np.outer(rh, ch)
                                     / max(rh.sum(), 1e-300))
                    # exact S for reference, tracked in parallel below
                    s_rel_err.append(float(np.mean(np.abs(
                        np.log(np.maximum(s_fact, 1e-300)
                               / np.maximum(S_exact, 1e-300))))))
            else:  # readam_fp / readam_sexact: exact S recurrence
                if t == 1:
                    S = np.abs(g)
                    u = np.sign(g)
                else:
                    z = g / (S + eps)
                    denom = np.sqrt((1 - b_t) + b_t * z ** 2)
                    u = ((1 - a_t) * U + a_t * z) / (denom + eps)
                    S = S * denom
                    S = np.where(S == 0, np.sqrt(b_t) * np.abs(g), S)
            if collect:  # parallel exact-S tracker for reconstruction error
                if t == 1:
                    S_exact = np.abs(g)
                else:
                    z_e = g / (S_exact + eps)
                    S_exact = S_exact * np.sqrt((1 - b_t) + b_t * z_e ** 2)
            w = w - lr * u
            if method == "readam_uexact" or method == "readam_fp":
                U = u
            else:
                U, codes = quantize_levels(u, levels, stochastic=stoch,
                                           rng=qrng)
                if prev_codes is not None:
                    code_changes += int((codes != prev_codes).sum())
                    code_total += codes.size
                prev_codes = codes
                if t > steps // 2:
                    code_hist += np.bincount(codes.ravel(),
                                             minlength=len(levels))
        u_max = max(u_max, float(np.abs(u).max()))
        if t > steps // 2:
            u_frac1.append(float((np.abs(u) > 1).mean()))

    p = code_hist / max(code_hist.sum(), 1)
    entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum()) \
        if code_hist.sum() else 0.0
    return {
        "loss": float(np.mean(losses[-50:])),
        "u_max": u_max,
        "u_frac_gt1": float(np.mean(u_frac1)) if u_frac1 else 0.0,
        "code_change_frac": code_changes / max(code_total, 1),
        "code_entropy_bits": entropy,
        "code_top_share": float(p.max()) if code_hist.sum() else 0.0,
        "s_rel_err": float(np.mean(s_rel_err)) if s_rel_err else 0.0,
    }


def u_bound(beta1, beta2):
    """Cauchy bound on |U| (eps=0) when beta1^2 < beta2:
    (1-beta1)/sqrt(1-beta2) / sqrt(1-beta1^2/beta2) adjusted for the
    bias-corrected weights; here the standard asymptotic form."""
    if beta1 ** 2 >= beta2:
        return float("inf")
    return (1 - beta1) / np.sqrt(1 - beta2) / np.sqrt(1 - beta1 ** 2 / beta2)


def state_bits_per_param(method, shape, bits=4, block=64):
    """Analytic optimizer-state bits per parameter.
    Blockwise methods store one fp32 scale per block per tensor;
    factored methods store fp32 row+column vectors; ReAdam stores only
    the b-bit U codes plus factored scale."""
    n, m = shape
    total = n * m
    scale_overhead = 32 / block  # per tensor
    if method == "adam_fp32":
        return 64.0
    if method == "raw":      # M and V both blockwise b-bit
        return 2 * bits + 2 * scale_overhead
    if method == "lpmm_af":  # M blockwise b-bit, V factored
        return bits + scale_overhead + 32 * (n + m) / total
    if method == "readam":   # U b-bit, S factored
        return bits + 32 * (n + m) / total
    if method == "readam_1d":  # U b-bit, S 8-bit DTQ-like blockwise
        return bits + 8 + scale_overhead
    raise ValueError(method)
