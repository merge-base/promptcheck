"""Stdlib-only statistics: LLM output is stochastic, so compare rates, not single runs."""
import math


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
