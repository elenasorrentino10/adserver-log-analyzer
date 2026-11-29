"""ctv-planner-it: a small CTV campaign calculator (FCP-Asso TV style metrics).

All numbers in this project are either user inputs or invented demo data
generated with a fixed seed. Nothing here is an official Auditel or FCP figure.

Metrics:
    co-viewing      AMR individuals / AMR households (connected smart TV), per publisher and
                    semester; reference value = mean of the last rolling year (2 semesters)
    gross contacts  impressions x co-viewing factor
    reach / freq    estimated with a declared model: negative binomial (NBD) or Poisson
    frequency cap   impressions per device capped at `cap`, same impressions served to more devices
    CPM vs CPMC     cost per thousand impressions vs cost per thousand gross contacts
    duplication     combined reach across publishers with Sainsbury's formula (independence)

Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, asdict, field

__version__ = "0.1.0"

MAX_N = 60  # frequency levels computed explicitly; the tail beyond is collected in "MAX_N+"


# ---------------------------------------------------------------------------
# Co-viewing and gross contacts
# ---------------------------------------------------------------------------

def coviewing_factor(amr_individuals: float, amr_households: float) -> float:
    """Co-viewing factor = average audience of individuals / average audience of households,
    both restricted to homes with a connected smart TV (FCP-Asso TV definition)."""
    if amr_individuals <= 0 or amr_households <= 0:
        raise ValueError("average audiences must be > 0")
    if amr_individuals < amr_households:
        raise ValueError("individuals audience must be >= households audience")
    return amr_individuals / amr_households


def coviewing_rolling(series: list[float], window: int = 2) -> list[float | None]:
    """Rolling mean of a co-viewing series (default: 2 semesters = 1 rolling year).
    The first `window - 1` values are None."""
    if window < 1:
        raise ValueError("window must be >= 1")
    for v in series:
        if v < 1:
            raise ValueError("a co-viewing factor is persons per impression, so it must be >= 1")
    out: list[float | None] = []
    for i in range(len(series)):
        if i + 1 < window:
            out.append(None)
        else:
            chunk = series[i + 1 - window: i + 1]
            out.append(sum(chunk) / window)
    return out


def coviewing_current(series: list[float], window: int = 2) -> float:
    """Latest rolling co-viewing value (the one to use for the next campaign)."""
    if len(series) < window:
        raise ValueError(f"need at least {window} periods, got {len(series)}")
    return coviewing_rolling(series, window)[-1]  # type: ignore[return-value]


def gross_contacts(impressions: float, coviewing: float) -> float:
    """Gross contacts = impressions x co-viewing factor."""
    if impressions < 0:
        raise ValueError("impressions must be >= 0")
    if coviewing < 1:
        raise ValueError("co-viewing must be >= 1")
    return impressions * coviewing


# ---------------------------------------------------------------------------
# Exposure distribution: Poisson and negative binomial
# ---------------------------------------------------------------------------

def exposure_pmf(mean: float, model: str = "nbd", k: float = 1.0, n_max: int = MAX_N) -> list[float]:
    """P(N = n) for n = 0..n_max, where N is the number of exposures of one device/person.

    model="poisson": N ~ Poisson(mean).
    model="nbd":     N ~ NegBin with mean `mean` and shape `k` (variance = mean + mean^2 / k).
                     Large k tends to Poisson; small k means exposure is concentrated on few people.
    """
    if mean < 0:
        raise ValueError("mean must be >= 0")
    if model == "poisson":
        p = [math.exp(-mean)]
        for n in range(1, n_max + 1):
            p.append(p[-1] * mean / n)
        return p
    if model == "nbd":
        if k <= 0:
            raise ValueError("k must be > 0")
        q = mean / (k + mean)
        p = [(k / (k + mean)) ** k]
        for n in range(1, n_max + 1):
            p.append(p[-1] * (n + k - 1) / n * q)
        return p
    raise ValueError("model must be 'nbd' or 'poisson'")


def reach_share(mean: float, model: str = "nbd", k: float = 1.0) -> float:
    """Share of the universe reached at least once: 1 - P(N = 0)."""
    return 1.0 - exposure_pmf(mean, model, k, n_max=0)[0]


def expected_capped(mean: float, cap: int, model: str = "nbd", k: float = 1.0) -> float:
    """E[min(N, cap)]: average exposures per unit once each unit is capped at `cap`."""
    p = exposure_pmf(mean, model, k, n_max=cap)
    below = sum(n * p[n] for n in range(cap))
    return below + cap * (1.0 - sum(p[:cap]))


def solve_capped_mean(target: float, cap: int, model: str = "nbd", k: float = 1.0) -> float:
    """Find the uncapped mean m' such that E[min(N(m'), cap)] = target.

    Meaning: the ad server delivers the same impressions, but stops at `cap` per device,
    so the impressions that would have gone over the cap are served to other devices.
    """
    if cap < 1:
        raise ValueError("cap must be >= 1")
    if target >= cap:
        raise ValueError("impressions per device >= cap: the plan cannot be delivered with this cap")
    lo, hi = target, target * 2 + 1.0
    while expected_capped(hi, cap, model, k) < target:
        hi *= 2
        if hi > 1e7:
            raise ValueError("cap too tight for this plan")
    for _ in range(200):
        mid = (lo + hi) / 2
        if expected_capped(mid, cap, model, k) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def capped_pmf(mean: float, cap: int, model: str = "nbd", k: float = 1.0) -> list[float]:
    """Distribution of min(N, cap): P(n) for n = 0..cap."""
    p = exposure_pmf(mean, model, k, n_max=cap)
    return p[:cap] + [1.0 - sum(p[:cap])]


def reach_plus(pmf: list[float], up_to: int = 10) -> list[float]:
    """Share reached at least n times, for n = 1..up_to (the "n+ reach" curve)."""
    out = []
    for n in range(1, up_to + 1):
        out.append(max(0.0, 1.0 - sum(pmf[:n])))
    return out


# ---------------------------------------------------------------------------
# Publisher plan and campaign
# ---------------------------------------------------------------------------

@dataclass
class Publisher:
    name: str
    impressions: float
    cpm: float                         # euro per 1000 impressions
    coviewing_series: list[float]      # co-viewing factor per semester, oldest first
    cap: int | None = None             # max impressions per device, None = no cap


@dataclass
class PublisherResult:
    name: str
    impressions: float
    coviewing: float
    gross_contacts: float
    cost: float
    cpm: float
    cpmc: float                        # euro per 1000 gross contacts
    device_mean: float                 # impressions per device in the CTV universe
    device_reach: float                # share of CTV devices reached at least once
    device_frequency: float            # average impressions per reached device
    person_reach: float                # share of individuals reached at least once
    person_frequency: float            # average contacts per reached individual
    reach_plus: list[float] = field(default_factory=list)


def cpm_vs_cpmc(cost: float, impressions: float, contacts: float) -> tuple[float, float]:
    """Return (CPM, CPMC): cost per 1000 impressions and per 1000 gross contacts."""
    if impressions <= 0 or contacts <= 0:
        raise ValueError("impressions and contacts must be > 0")
    return cost / impressions * 1000, cost / contacts * 1000


def plan_publisher(pub: Publisher, universe_devices: float, universe_persons: float,
                   model: str = "nbd", k: float = 1.0, window: int = 2) -> PublisherResult:
    """Compute all metrics for one publisher."""
    if universe_devices <= 0 or universe_persons <= 0:
        raise ValueError("universes must be > 0")
    cov = coviewing_current(pub.coviewing_series, window)
    contacts = gross_contacts(pub.impressions, cov)
    cost = pub.impressions / 1000 * pub.cpm
    cpm, cpmc = cpm_vs_cpmc(cost, pub.impressions, contacts)

    # Device level (where the ad server applies the frequency cap)
    m_dev = pub.impressions / universe_devices
    if pub.cap:
        m_unc = solve_capped_mean(m_dev, pub.cap, model, k)
        pmf = capped_pmf(m_unc, pub.cap, model, k)
    else:
        pmf = exposure_pmf(m_dev, model, k)
    dev_reach = 1.0 - pmf[0]
    dev_freq = m_dev / dev_reach if dev_reach > 0 else 0.0

    # Person level: gross contacts spread over the individuals universe (no cap, see README limits)
    m_per = contacts / universe_persons
    per_reach = reach_share(m_per, model, k)
    per_freq = m_per / per_reach if per_reach > 0 else 0.0

    return PublisherResult(
        name=pub.name, impressions=pub.impressions, coviewing=cov, gross_contacts=contacts,
        cost=cost, cpm=cpm, cpmc=cpmc, device_mean=m_dev, device_reach=dev_reach,
        device_frequency=dev_freq, person_reach=per_reach, person_frequency=per_freq,
        reach_plus=reach_plus(pmf, 10),
    )


def combined_reach(reaches: list[float]) -> float:
    """Sainsbury's formula: reach of the union assuming publishers are independent.

    R = 1 - prod(1 - r_i). Real audiences are usually positively correlated,
    so this tends to overestimate the combined reach.
    """
    prod = 1.0
    for r in reaches:
        if not 0 <= r <= 1:
            raise ValueError("each reach must be between 0 and 1")
        prod *= 1 - r
    return 1 - prod


def plan_campaign(publishers: list[Publisher], universe_devices: float, universe_persons: float,
                  model: str = "nbd", k: float = 1.0, window: int = 2) -> dict:
    """Per-publisher results plus campaign totals with Sainsbury duplication."""
    results = [plan_publisher(p, universe_devices, universe_persons, model, k, window)
               for p in publishers]
    imps = sum(r.impressions for r in results)
    contacts = sum(r.gross_contacts for r in results)
    cost = sum(r.cost for r in results)
    cpm, cpmc = cpm_vs_cpmc(cost, imps, contacts)
    dev_reach = combined_reach([r.device_reach for r in results])
    per_reach = combined_reach([r.person_reach for r in results])
    total = {
        "impressions": imps,
        "gross_contacts": contacts,
        "cost": cost,
        "cpm": cpm,
        "cpmc": cpmc,
        "device_reach": dev_reach,
        "device_frequency": imps / universe_devices / dev_reach if dev_reach else 0.0,
        "person_reach": per_reach,
        "person_frequency": contacts / universe_persons / per_reach if per_reach else 0.0,
        "sum_of_person_reach": sum(r.person_reach for r in results),
    }
    return {
        "model": model, "k": k, "window": window,
        "universe_devices": universe_devices, "universe_persons": universe_persons,
        "publishers": [asdict(r) for r in results],
        "total": total,
    }


# ---------------------------------------------------------------------------
# Invented demo data (fixed seed)
# ---------------------------------------------------------------------------

def demo_data(seed: int = 42) -> dict:
    """Invented plan: 3 fictional publishers, 6 semesters of co-viewing each.

    Universe sizes are round illustrative numbers, not official estimates.
    """
    rng = random.Random(seed)
    pubs = []
    for name, base, imps, cpm, cap in [
        ("Editore A", 1.45, 6_000_000, 28.0, 4),
        ("Editore B", 1.30, 4_000_000, 22.0, 3),
        ("Editore C", 1.60, 2_500_000, 35.0, None),
    ]:
        series = [round(max(1.0, base + rng.gauss(0, 0.05)), 3) for _ in range(6)]
        pubs.append({"name": name, "impressions": imps, "cpm": cpm,
                     "coviewing_series": series, "cap": cap})
    return {
        "seed": seed,
        "universe_devices": 10_000_000,
        "universe_persons": 20_000_000,
        "model": "nbd",
        "k": 1.0,
        "window": 2,
        "publishers": pubs,
    }


def campaign_from_dict(d: dict) -> dict:
    pubs = [Publisher(**p) for p in d["publishers"]]
    return plan_campaign(pubs, d["universe_devices"], d["universe_persons"],
                         d.get("model", "nbd"), d.get("k", 1.0), d.get("window", 2))


def _print_report(res: dict) -> None:
    print(f"Model: {res['model']} (k={res['k']}), co-viewing window: {res['window']} periods")
    hdr = f"{'Publisher':<12}{'Impr.':>12}{'Cov.':>7}{'Contacts':>13}{'CPM':>8}{'CPMC':>8}{'Reach dev':>11}{'Reach pers':>12}{'Freq pers':>11}"
    print(hdr)
    for r in res["publishers"]:
        print(f"{r['name']:<12}{r['impressions']:>12,.0f}{r['coviewing']:>7.3f}{r['gross_contacts']:>13,.0f}"
              f"{r['cpm']:>8.2f}{r['cpmc']:>8.2f}{r['device_reach']:>10.1%} {r['person_reach']:>11.1%}{r['person_frequency']:>11.2f}")
    t = res["total"]
    print(f"{'TOTAL':<12}{t['impressions']:>12,.0f}{'':>7}{t['gross_contacts']:>13,.0f}"
          f"{t['cpm']:>8.2f}{t['cpmc']:>8.2f}{t['device_reach']:>10.1%} {t['person_reach']:>11.1%}{t['person_frequency']:>11.2f}")
    print("(total reach with Sainsbury duplication, publishers assumed independent)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="CTV campaign calculator (invented demo data by default)")
    ap.add_argument("--input", help="JSON plan file (same shape as --dump-demo)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dump-demo", action="store_true", help="print the demo plan as JSON")
    ap.add_argument("--json", action="store_true", help="print results as JSON")
    a = ap.parse_args()
    if a.dump_demo:
        print(json.dumps(demo_data(a.seed), indent=2))
    else:
        data = json.load(open(a.input, encoding="utf-8")) if a.input else demo_data(a.seed)
        res = campaign_from_dict(data)
        print(json.dumps(res, indent=2)) if a.json else _print_report(res)
