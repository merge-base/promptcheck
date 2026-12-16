"""Stdlib-only statistics: LLM output is stochastic, so compare rates, not single runs."""
import math
import random


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k passes out of n. Sane at p=0/1, unlike the normal approx."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def regression_pvalue(k_base: int, n_base: int, k_head: int, n_head: int) -> float:
    """One-sided pooled two-proportion z-test. H1: head pass rate < base pass rate.

    Small p => head is significantly worse.
    ponytail: treats every sample as independent; samples of one case are correlated,
    so this is optimistic. Upgrade to a paired/clustered bootstrap if it flags noise.
    """
    if n_base == 0 or n_head == 0:
        return 1.0
    pooled = (k_base + k_head) / (n_base + n_head)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_base + 1 / n_head))
    if se == 0:  # both all-pass or all-fail: no difference to detect
        return 1.0
    z = (k_head / n_head - k_base / n_base) / se
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def paired_bootstrap(
    base: list[tuple[int, int]],
    head: list[tuple[int, int]],
    iters: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float, float]:
    """Case-clustered, paired bootstrap of the pass-rate change (head - base).

    base/head are aligned lists of (passed, n) per case. Two-stage resampling:
    1) draw cases with replacement (the real unit of independence: samples of one case
       are correlated, which the pooled z-test ignores), keeping base/head paired;
    2) redraw each case's samples ~ Binomial(n, observed rate) to keep sampling noise.
    Returns (delta, ci_lo, ci_hi, p) with p = one-sided P(delta* >= 0): small => head worse.
    ponytail: O(iters * cases * samples) pure Python; fine for hundreds of cases, add numpy if not.
    """
    m = len(base)
    if m == 0 or m != len(head):
        return 0.0, 0.0, 0.0, 1.0
    rng = random.Random(seed)

    def draw(k: int, n: int) -> int:
        p = k / n
        return sum(rng.random() < p for _ in range(n))

    deltas = []
    for _ in range(iters):
        kb = nb = kh = nh = 0
        for _ in range(m):
            (bk, bn), (hk, hn) = base[(i := rng.randrange(m))], head[i]
            kb, nb, kh, nh = kb + draw(bk, bn), nb + bn, kh + draw(hk, hn), nh + hn
        deltas.append(kh / nh - kb / nb)
    deltas.sort()
    observed = sum(k for k, _ in head) / sum(n for _, n in head) - sum(k for k, _ in base) / sum(n for _, n in base)
    lo, hi = deltas[int(0.025 * iters)], deltas[min(iters - 1, int(0.975 * iters))]
    p = (sum(d >= 0 for d in deltas) + 1) / (iters + 1)
    return observed, lo, hi, p
