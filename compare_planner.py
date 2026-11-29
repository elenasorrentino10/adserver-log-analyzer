"""compare_planner: frequency measured on the logs vs frequency estimated by ctv-planner-it.

The planner (third_party/planner.py, a pinned copy of ctv-planner-it) estimates reach and the
frequency distribution from three inputs: impressions, device universe and frequency cap,
plus a model assumption (Poisson, or negative binomial with shape k).

Here we feed it the same inputs measured on the logs and compare. Three planner settings:
    - Poisson
    - NBD with k = 1 (the planner's default assumption)
    - NBD with k fitted on the logs: the k for which the planner's reach equals the measured reach

Planner input: impressions that carry a device ID, the same base as the measured reach.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party"))
import planner  # noqa: E402  (ctv-planner-it, pinned copy)

K_DEFAULT = 1.0
K_RANGE = (0.02, 200.0)


def planner_pmf(imp_per_device: float, cap: int | None, model: str, k: float = K_DEFAULT) -> list[float]:
    """Exposure distribution P(0), P(1), ... estimated by the planner."""
    if cap is None:
        return planner.exposure_pmf(imp_per_device, model, k)
    mean = planner.solve_capped_mean(imp_per_device, cap, model, k)
    return planner.capped_pmf(mean, cap, model, k)


def fit_k(imp_per_device: float, cap: int | None, measured_reach: float) -> float | None:
    """k such that the planner's NBD reach equals the measured reach (bisection on log k).
    Returns None if no k in K_RANGE can reproduce it."""
    reach = lambda k: 1 - planner_pmf(imp_per_device, cap, "nbd", k)[0]
    lo, hi = math.log(K_RANGE[0]), math.log(K_RANGE[1])
    while True:  # with a cap, a very small k can make the plan undeliverable: move the lower bound up
        try:
            r_lo = reach(math.exp(lo))
            break
        except ValueError:
            lo += 0.25
            if lo >= hi:
                return None
    r_hi = reach(math.exp(hi))  # reach grows with k
    if not (r_lo <= measured_reach <= r_hi):
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        if reach(math.exp(mid)) < measured_reach:
            lo = mid
        else:
            hi = mid
    return math.exp((lo + hi) / 2)


def bucket(pmf_or_counts: dict[int, float], cap: int | None, top: int = 5) -> dict[str, float]:
    """Group a distribution n -> share into 1..last and 'last+' (last = cap, or `top` without a cap)."""
    last = cap if cap else top
    out = {str(n): pmf_or_counts.get(n, 0.0) for n in range(1, last)}
    out[f"{last}+"] = sum(v for n, v in pmf_or_counts.items() if n >= last)
    return out


def compare(result: dict, config: dict) -> dict:
    """`result` is the output of analyze.analyze()."""
    universe = config["universe_devices"]
    out = {}
    for c in config["campaigns"]:
        cid, cap = c["id"], c["cap"]
        f = result["frequency"][cid]
        ipd = f["impressions_with_id"] / universe
        measured_counts = {}
        for key, v in f["distribution"].items():
            n = int(key.rstrip("+"))
            measured_counts[n] = measured_counts.get(n, 0) + v / universe
        rows = {"measured": {"k": None, "reach": f["reach"], "avg_frequency": f["avg_frequency"],
                             "distribution": bucket(measured_counts, cap)}}
        k_fit = fit_k(ipd, cap, f["reach"])
        settings = [("Poisson", "poisson", K_DEFAULT), (f"NBD k={K_DEFAULT:g}", "nbd", K_DEFAULT)]
        if k_fit is not None:
            settings.append(("NBD k fitted", "nbd", k_fit))
        for name, model, k in settings:
            pmf = planner_pmf(ipd, cap, model, k)
            reach = 1 - pmf[0]
            rows[name] = {"k": None if model == "poisson" else k, "reach": reach,
                          "avg_frequency": ipd / reach if reach else None,
                          "distribution": bucket(dict(enumerate(pmf)), cap)}
        out[cid] = {"cap": cap, "impressions_per_device": ipd, "k_fitted": k_fit, "rows": rows}
    return out
