"""loggen: synthetic ad server logs for video campaigns (CTV, mobile, desktop).

Everything this script writes is invented and reproducible with a fixed seed.
It is not modelled on any real ad server, publisher or rate card.

Output (inside --out, default ./data):
    logs/day=YYYY-MM-DD/part-0.parquet   one row per event, partitioned by arrival day
    campaigns.json                       what the ad server knows: caps, publishers, flight, universe
    truth.json                           what only a generator knows (true reach, injected errors)

Event types: request, impression, firstQuartile, midpoint, thirdQuartile, complete, error.

How exposure is generated: each device has a latent number of ad opportunities per campaign,
drawn from a gamma-Poisson mixture (= negative binomial, NBD). The ad server then applies the
frequency cap. On top of that the logs are made "dirty" on purpose (see `Dirt`).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

__version__ = "0.1.0"

EVENTS = ["request", "impression", "firstQuartile", "midpoint", "thirdQuartile", "complete", "error"]
DEVICE_TYPES = ["ctv", "mobile", "desktop"]
DEVICE_MIX = [0.50, 0.30, 0.20]
REGIONS = ["north-west", "north-east", "centre", "south", "islands"]
REGION_MIX = [0.27, 0.19, 0.20, 0.23, 0.11]
PUBLISHERS = ["Publisher A", "Publisher B", "Publisher C", "Publisher D", "Publisher E"]

# Conditional probability of passing each quartile (start->25%, 25->50, 50->75, 75->100), invented.
QUARTILE_PASS = {
    "ctv": [0.97, 0.98, 0.98, 0.98],
    "mobile": [0.86, 0.88, 0.90, 0.92],
    "desktop": [0.82, 0.86, 0.89, 0.91],
}
# Share of won requests that end in a VAST error instead of an impression, invented.
ERROR_RATE = {"ctv": 0.040, "mobile": 0.025, "desktop": 0.015}
# Error codes from the public IAB VAST specification; the mix between them is invented.
ERROR_CODES = [301, 303, 402, 405, 900]
ERROR_MIX = [0.15, 0.30, 0.25, 0.20, 0.10]
NO_FILL_RATE = 0.15  # extra requests that get no ad at all
AD_SECONDS = 30
# Hour-of-day weights: low at night, peak in the evening (invented shape).
HOUR_WEIGHTS = np.array([2, 1, 1, 1, 1, 1, 2, 3, 4, 4, 4, 5, 6, 5, 5, 5, 5, 6, 7, 9, 11, 12, 10, 6], float)
HOUR_WEIGHTS /= HOUR_WEIGHTS.sum()


@dataclass
class Campaign:
    id: str
    cap: int | None      # max impressions per device ID over the flight; None = no cap
    mean: float          # latent opportunities per device over the flight (generator only)
    k: float             # NBD shape of the latent opportunities (generator only)
    publishers: list[str] = field(default_factory=list)


CAMPAIGNS = [
    Campaign("C1", cap=3, mean=1.2, k=0.8, publishers=["Publisher A", "Publisher B", "Publisher C"]),
    Campaign("C2", cap=5, mean=2.0, k=1.5, publishers=["Publisher B", "Publisher D"]),
    Campaign("C3", cap=None, mean=0.6, k=0.5, publishers=["Publisher C", "Publisher E"]),
]


@dataclass
class Dirt:
    """Problems injected on purpose. All shares are invented."""
    duplicate_share: float = 0.015    # rows sent twice (tracking pixel fired twice)
    bad_ts_share: float = 0.003       # rows with a broken device clock (1970 or one year ahead)
    missing_id_share: float = 0.02    # requests without a device ID (tracking limited)
    reset_share_ctv: float = 0.12     # CTV devices whose ID changes every day -> server cannot cap them
    leak_share: float = 0.03          # devices where the cap counter lags and lets one extra impression through
    bots_per_million_rows: float = 25.0   # non-human devices (about 125 at 5 million rows)
    bot_mean_impressions: float = 600.0


CLEAN = Dirt(0, 0, 0, 0, 0, 0, 0.0)

_MIX = np.uint64(0x9E3779B97F4A7C15)


def _pseudo_id(base: np.ndarray) -> np.ndarray:
    """Turn a sequential integer into a hash-looking positive int64 (bijective multiply, top bit dropped)."""
    with np.errstate(over="ignore"):
        return ((base.astype(np.uint64) * _MIX) >> np.uint64(1)).astype(np.int64)


def _latent(rng: np.random.Generator, n: int, c: Campaign) -> np.ndarray:
    return rng.poisson(rng.gamma(c.k, c.mean / c.k, n))


def _deliver(n: np.ndarray, c: Campaign, leak: np.ndarray, reset: np.ndarray) -> np.ndarray:
    """Impressions the ad server delivers to each physical device."""
    if c.cap is None:
        return n
    d = np.minimum(n, c.cap)
    d = np.where(leak, np.minimum(n, c.cap + 1), d)  # counter latency: one extra impression
    return np.where(reset, n, d)                      # a new ID every day escapes the cap


def _n_bots(rows: int, dirt: Dirt) -> int:
    return int(round(rows * dirt.bots_per_million_rows / 1e6))


def _rows_per_impression() -> float:
    """Expected event rows per impression (request + impression + quartiles + extra requests + errors)."""
    out = 0.0
    for t, share in zip(DEVICE_TYPES, DEVICE_MIX):
        p, q = 1.0, 0.0
        for step in QUARTILE_PASS[t]:
            p *= step
            q += p
        err = ERROR_RATE[t]
        out += share * (2 + q + NO_FILL_RATE + 2 * err)
    return out


def _calibrate_devices(rows: int, seed: int, campaigns: list[Campaign], dirt: Dirt) -> int:
    """Number of physical devices that gives about `rows` event rows."""
    rng = np.random.default_rng(seed + 1)
    n = 200_000
    is_ctv = rng.random(n) < DEVICE_MIX[0]
    reset = is_ctv & (rng.random(n) < dirt.reset_share_ctv)
    leak = rng.random(n) < dirt.leak_share
    imp_per_dev = sum(_deliver(_latent(rng, n, c), c, leak, reset).mean() for c in campaigns)
    rpi = _rows_per_impression()
    bot_rows = _n_bots(rows, dirt) * dirt.bot_mean_impressions * rpi
    human_rows = rows / (1 + dirt.duplicate_share) - bot_rows
    return max(1000, int(human_rows / (imp_per_dev * rpi)))


def generate(rows: int = 5_000_000, seed: int = 42, out: str | Path = "data",
             start: str = "2026-11-01", days: int = 14,
             campaigns: list[Campaign] | None = None, dirt: Dirt | None = None,
             verbose: bool = False) -> dict:
    """Write synthetic logs, campaigns.json and truth.json under `out`. Returns the truth dict."""
    campaigns = campaigns or CAMPAIGNS
    dirt = dirt if dirt is not None else Dirt()
    out = Path(out)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    n_dev = _calibrate_devices(rows, seed, campaigns, dirt)
    dev_type = rng.choice(3, n_dev, p=DEVICE_MIX).astype(np.int8)
    dev_region = rng.choice(5, n_dev, p=REGION_MIX).astype(np.int8)
    reset = (dev_type == 0) & (rng.random(n_dev) < dirt.reset_share_ctv)
    leak = rng.random(n_dev) < dirt.leak_share

    # --- impressions of human devices -------------------------------------------------------
    imp_dev, imp_camp = [], []
    gen_truth = {}
    for ci, c in enumerate(campaigns):
        d = _deliver(_latent(rng, n_dev, c), c, leak, reset)
        imp_dev.append(np.repeat(np.arange(n_dev), d))
        imp_camp.append(np.full(int(d.sum()), ci, np.int8))
        gen_truth[c.id] = {
            "physical_devices_reached": int((d > 0).sum()),
            "physical_reach": float((d > 0).mean()),
            "impressions_generated": int(d.sum()),
            "generator_mean": c.mean,
            "generator_k": c.k,
        }
    dev = np.concatenate(imp_dev)
    camp = np.concatenate(imp_camp)
    n_h = dev.size
    day = rng.integers(0, days, n_h).astype(np.int16)
    hour = rng.choice(24, n_h, p=HOUR_WEIGHTS)
    dtype = dev_type[dev]
    region = dev_region[dev]
    base = np.where(reset[dev], 1_000_000_000 + dev.astype(np.int64) * days + day, dev.astype(np.int64) + 1)
    dev_id = _pseudo_id(base)
    is_bot = np.zeros(n_h, bool)

    # --- bots: many impressions, any hour, no cap ---------------------------------------------
    n_bots = _n_bots(rows, dirt)
    if n_bots:
        per_bot = rng.poisson(dirt.bot_mean_impressions, n_bots)
        b = np.repeat(np.arange(n_bots), per_bot)
        nb = b.size
        bot_ids = _pseudo_id(2_000_000_000 + np.arange(n_bots, dtype=np.int64))
        dev_id = np.concatenate([dev_id, bot_ids[b]])
        camp = np.concatenate([camp, rng.integers(0, len(campaigns), nb).astype(np.int8)])
        day = np.concatenate([day, rng.integers(0, days, nb).astype(np.int16)])
        hour = np.concatenate([hour, rng.integers(0, 24, nb)])
        dtype = np.concatenate([dtype, np.full(nb, 2, np.int8)])
        region = np.concatenate([region, rng.integers(0, 5, nb).astype(np.int8)])
        is_bot = np.concatenate([is_bot, np.ones(nb, bool)])
    else:
        bot_ids = np.array([], np.int64)
    n_imp = dev_id.size

    start_dt = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    start_ms = int(start_dt.timestamp() * 1000)
    ts = start_ms + day.astype(np.int64) * 86_400_000 + hour.astype(np.int64) * 3_600_000 \
        + rng.integers(0, 3_600_000 - (AD_SECONDS + 5) * 1000, n_imp)

    pub = np.empty(n_imp, np.int8)
    creative = np.empty(n_imp, np.int16)
    creative_names = []
    for ci, c in enumerate(campaigns):
        m = camp == ci
        idx = np.array([PUBLISHERS.index(p) for p in c.publishers], np.int8)
        pub[m] = idx[rng.integers(0, len(idx), int(m.sum()))]
        creative[m] = len(creative_names) + rng.integers(0, 2, int(m.sum()))
        creative_names += [f"{c.id}-cr1", f"{c.id}-cr2"]
    missing = (~is_bot) & (rng.random(n_imp) < dirt.missing_id_share)

    # --- extra requests: no fill and VAST errors ----------------------------------------------
    nofill = rng.random(n_imp) < NO_FILL_RATE
    err_p = np.array([ERROR_RATE[t] for t in DEVICE_TYPES])[dtype]
    err = rng.random(n_imp) < err_p
    n_nf, n_err = int(nofill.sum()), int(err.sum())
    n_req = n_imp + n_nf + n_err
    req_id = rng.permutation(n_req).astype(np.int64) + 10_000_000_000
    rid_imp, rid_nf, rid_err = req_id[:n_imp], req_id[n_imp:n_imp + n_nf], req_id[n_imp + n_nf:]

    def attrs(mask=None):
        sel = slice(None) if mask is None else mask
        return dict(device_id=dev_id[sel], missing=missing[sel], campaign=camp[sel], creative=creative[sel],
                    publisher=pub[sel], device_type=dtype[sel], region=region[sel], day=day[sel], ts=ts[sel])

    blocks = []

    def add(base_attrs, event, rid, ts_offset_ms, error_code=None):
        n = rid.size
        blocks.append(dict(
            ts=base_attrs["ts"] + ts_offset_ms, event=np.full(n, EVENTS.index(event), np.int8), request_id=rid,
            device_id=base_attrs["device_id"], missing=base_attrs["missing"], campaign=base_attrs["campaign"],
            creative=base_attrs["creative"], publisher=base_attrs["publisher"],
            device_type=base_attrs["device_type"], region=base_attrs["region"], day=base_attrs["day"],
            error_code=np.zeros(n, np.int16) if error_code is None else error_code,
        ))

    a_all = attrs()
    add(a_all, "request", rid_imp, 0)
    a_all = {**a_all, "ts": a_all["ts"] + 200}
    add(a_all, "impression", rid_imp, 0)
    level = np.zeros(n_imp, np.int8)
    alive = np.ones(n_imp, bool)
    for q in range(4):
        p = np.array([QUARTILE_PASS[t][q] for t in DEVICE_TYPES])[dtype]
        alive &= rng.random(n_imp) < p
        level += alive
    for q, name in enumerate(["firstQuartile", "midpoint", "thirdQuartile", "complete"], start=1):
        m = level >= q
        add(attrs(m), name, rid_imp[m], int(q * AD_SECONDS * 1000 / 4))
    a_nf = attrs(nofill)
    a_nf["ts"] = np.maximum(a_nf["ts"] - rng.integers(1_000, 600_000, n_nf), start_ms)
    add(a_nf, "request", rid_nf, 0)
    a_err = attrs(err)
    a_err["ts"] = np.maximum(a_err["ts"] - rng.integers(1_000, 600_000, n_err), start_ms)
    codes = np.array(ERROR_CODES, np.int16)[rng.choice(len(ERROR_CODES), n_err, p=ERROR_MIX)]
    add(a_err, "request", rid_err, 0)
    add(a_err, "error", rid_err, 2_000, codes)

    cols = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    n_rows = cols["ts"].size

    # --- duplicates and broken clocks ---------------------------------------------------------
    n_dup = int(round(n_rows * dirt.duplicate_share))
    if n_dup:
        dup_idx = rng.choice(n_rows, n_dup, replace=False)
        cols = {k: np.concatenate([v, v[dup_idx]]) for k, v in cols.items()}
        n_rows += n_dup
    n_bad = int(round(n_rows * dirt.bad_ts_share))
    bad = np.zeros(n_rows, bool)
    if n_bad:
        bad_idx = rng.choice(n_rows, n_bad, replace=False)
        bad[bad_idx] = True
        to_epoch = rng.random(n_bad) < 0.5
        cols["ts"][bad_idx] = np.where(to_epoch, rng.integers(0, 86_400_000, n_bad),
                                       cols["ts"][bad_idx] + 365 * 86_400_000)

    order = np.lexsort((cols["ts"], cols["day"]))
    cols = {k: v[order] for k, v in cols.items()}
    bad = bad[order]

    # --- write Parquet, one file per arrival day ----------------------------------------------
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    dict_cols = {"event": EVENTS, "campaign": [c.id for c in campaigns], "creative": creative_names,
                 "publisher": PUBLISHERS, "device_type": DEVICE_TYPES, "region": REGIONS}
    bounds = np.searchsorted(cols["day"], np.arange(days + 1))
    for d in range(days):
        lo, hi = bounds[d], bounds[d + 1]
        sl = {k: v[lo:hi] for k, v in cols.items()}
        code = sl["error_code"]
        table = pa.table({
            "ts": pa.array(sl["ts"], pa.timestamp("ms", tz="UTC")),
            "event": pa.DictionaryArray.from_arrays(pa.array(sl["event"]), pa.array(dict_cols["event"])),
            "request_id": pa.array(sl["request_id"]),
            "device_id": pa.array(sl["device_id"], mask=sl["missing"]),
            "campaign_id": pa.DictionaryArray.from_arrays(pa.array(sl["campaign"]), pa.array(dict_cols["campaign"])),
            "creative_id": pa.DictionaryArray.from_arrays(pa.array(sl["creative"]), pa.array(dict_cols["creative"])),
            "publisher": pa.DictionaryArray.from_arrays(pa.array(sl["publisher"]), pa.array(dict_cols["publisher"])),
            "device_type": pa.DictionaryArray.from_arrays(pa.array(sl["device_type"]), pa.array(dict_cols["device_type"])),
            "region": pa.DictionaryArray.from_arrays(pa.array(sl["region"]), pa.array(dict_cols["region"])),
            "error_code": pa.array(code, mask=code == 0),
        })
        folder = logs / f"day={(date.fromisoformat(start) + timedelta(days=d)).isoformat()}"
        folder.mkdir(exist_ok=True)
        pq.write_table(table, folder / "part-0.parquet", compression="zstd")

    # --- truth, computed with numpy (independent of the SQL in analyze.py) --------------------
    end_ms = start_ms + days * 86_400_000
    valid = ~bad & (cols["ts"] >= start_ms) & (cols["ts"] < end_ms)
    bot_set = np.isin(cols["device_id"], bot_ids) & ~cols["missing"]
    ev = cols["event"]
    truth_c = {}
    for ci, c in enumerate(campaigns):
        base_m = valid & ~bot_set & (cols["campaign"] == ci)
        imp_m = base_m & (ev == EVENTS.index("impression"))
        imp_rid = np.unique(cols["request_id"][imp_m])
        id_m = imp_m & ~cols["missing"]
        # one row per (request, device) so duplicated rows do not count twice
        pairs = np.unique(np.stack([cols["request_id"][id_m], cols["device_id"][id_m]]), axis=1)
        ids, counts = np.unique(pairs[1], return_counts=True)
        truth_c[c.id] = {
            **gen_truth[c.id],
            "requests": int(np.unique(cols["request_id"][base_m & (ev == 0)]).size),
            "impressions": int(imp_rid.size),
            "impressions_with_id": int(pairs.shape[1]),
            "unique_ids": int(ids.size),
            "ids_over_cap": int((counts > c.cap).sum()) if c.cap else 0,
            "errors": int(np.unique(cols["request_id"][base_m & (ev == EVENTS.index("error"))]).size),
            "completes": int(np.unique(cols["request_id"][base_m & (ev == EVENTS.index("complete"))]).size),
        }
    truth = {
        "note": "Ground truth known only because the data is synthetic. A real analyst never has this file.",
        "seed": seed, "rows": int(n_rows), "duplicates_injected": n_dup, "bad_timestamps_injected": n_bad,
        "bots": n_bots, "bot_ids": [int(x) for x in bot_ids],
        "physical_devices": int(n_dev), "reset_devices": int(reset.sum()), "dirt": asdict(dirt),
        "campaigns": truth_c,
    }
    end_day = date.fromisoformat(start) + timedelta(days=days - 1)
    config = {
        "note": "What the ad server knows. All values are invented.",
        "flight_start": start, "flight_end": end_day.isoformat(),
        "universe_devices": int(n_dev),
        "campaigns": [{"id": c.id, "cap": c.cap, "publishers": c.publishers} for c in campaigns],
    }
    (out / "truth.json").write_text(json.dumps(truth, indent=2))
    (out / "campaigns.json").write_text(json.dumps(config, indent=2))
    if verbose:
        print(f"{n_rows:,} rows, {n_dev:,} devices, {days} days -> {logs} ({time.perf_counter() - t0:.1f} s)")
    return truth


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic ad server logs (invented data).")
    ap.add_argument("--rows", type=int, default=5_000_000, help="approximate number of event rows")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--clean", action="store_true", help="no duplicates, bots, resets or other dirt")
    a = ap.parse_args(argv)
    generate(a.rows, a.seed, a.out, days=a.days, dirt=CLEAN if a.clean else None, verbose=True)


if __name__ == "__main__":
    main()
