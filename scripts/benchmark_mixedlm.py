"""Benchmark: inferust's MixedLinear vs. statsmodels' MixedLM.

Fits the same random-intercept linear mixed model on synthetic grouped data
of increasing size, in both libraries, and reports wall-clock fit time.

statsmodels' MixedLM being much slower than R's lme4 is a known, open
community complaint (e.g. statsmodels#2733-style reports of multi-second
fits on data lme4 handles in milliseconds); this script quantifies the gap
to inferust directly, on the same machine and the same data, rather than
relying on cross-library anecdotes.

Run from the `python/` directory with its venv active:
    python3 ../scripts/benchmark_mixedlm.py
"""

from __future__ import annotations

import sys
import time

import numpy as np
import statsmodels.api as sm

sys.path.insert(0, "..")
import inferust  # noqa: E402


def make_data(n_groups: int, n_per_group: int, seed: int):
    rng = np.random.default_rng(seed)
    n = n_groups * n_per_group
    x = rng.normal(size=(n, 2))
    groups = np.repeat(np.arange(n_groups), n_per_group)
    true_beta = np.array([1.5, -0.8])
    true_sigma_b = 0.7
    b = rng.normal(scale=true_sigma_b, size=n_groups)
    noise = rng.normal(scale=1.0, size=n)
    y = 0.5 + x @ true_beta + b[groups] + noise
    return x, y, groups


def bench_inferust(x, y, groups) -> float:
    xl = x.tolist()
    yl = y.tolist()
    gl = groups.tolist()
    model = inferust.MixedLinear()
    start = time.perf_counter()
    model.fit_random_intercept(xl, yl, gl)
    return time.perf_counter() - start


def bench_statsmodels(x, y, groups) -> float:
    xc = sm.add_constant(x, has_constant="add")
    start = time.perf_counter()
    sm.MixedLM(y, xc, groups=groups).fit(reml=True)
    return time.perf_counter() - start


def main() -> None:
    configs = [
        (20, 10, "200 obs / 20 groups"),
        (100, 20, "2,000 obs / 100 groups"),
        (400, 25, "10,000 obs / 400 groups"),
    ]
    print(f"{'config':<26}{'inferust':>12}{'statsmodels':>14}{'speedup':>10}")
    for n_groups, n_per_group, label in configs:
        x, y, groups = make_data(n_groups, n_per_group, seed=7)
        t_rs = bench_inferust(x, y, groups)
        t_sm = bench_statsmodels(x, y, groups)
        speedup = t_sm / t_rs if t_rs > 0 else float("inf")
        print(f"{label:<26}{t_rs * 1000:>10.1f}ms{t_sm * 1000:>12.1f}ms{speedup:>9.1f}x")


if __name__ == "__main__":
    main()
