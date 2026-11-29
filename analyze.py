"""analyze: clean raw ad server logs and compute delivery metrics with DuckDB (SQL).

Input: the folder written by loggen.py (logs/day=*/part-0.parquet + campaigns.json).
truth.json is never read here: the analysis only uses what a real analyst would have.

Cleaning, in order:
    1. exact duplicate rows are removed
    2. rows with a timestamp outside the flight are removed (broken device clocks)
    3. bot devices are removed: more than BOT_DAILY_IMPRESSIONS impressions on one day
    4. rows without a device ID are kept for delivery counts, but excluded from reach and frequency

Metrics per campaign: requests, impressions, fill rate, VAST error rate, completion rate,
unique device IDs (exact and HyperLogLog estimate), average frequency, frequency distribution,
device IDs over the frequency cap, reach on the device universe.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date, timedelta
from pathlib import Path

import duckdb

BOT_DAILY_IMPRESSIONS = 20
FREQ_BUCKETS = 10  # frequencies 1..10, then "10+"


def connect(data_dir: str | Path) -> tuple[duckdb.DuckDBPyConnection, dict]:
    data_dir = Path(data_dir)
    config = json.loads((data_dir / "campaigns.json").read_text())
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    pattern = (data_dir / "logs" / "*" / "*.parquet").as_posix()
    con.execute(f"CREATE VIEW raw AS SELECT * FROM read_parquet('{pattern}', hive_partitioning = true)")
    return con, config


def clean(con: duckdb.DuckDBPyConnection, config: dict) -> dict:
    """Build the `clean` table and return how many rows each step removed."""
    start = config["flight_start"]
    end_excl = (date.fromisoformat(config["flight_end"]) + timedelta(days=1)).isoformat()
    con.execute("CREATE OR REPLACE TABLE dedup AS SELECT DISTINCT * FROM raw")
    con.execute(f"""
        CREATE OR REPLACE TABLE in_window AS
        SELECT * FROM dedup
        WHERE ts >= TIMESTAMPTZ '{start} 00:00:00+00' AND ts < TIMESTAMPTZ '{end_excl} 00:00:00+00'
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE bots AS
        SELECT DISTINCT device_id FROM (
            SELECT device_id, CAST(ts AS DATE) AS d, count(DISTINCT request_id) AS n
            FROM in_window
            WHERE event = 'impression' AND device_id IS NOT NULL
            GROUP BY ALL
        ) WHERE n > {BOT_DAILY_IMPRESSIONS}
    """)
    con.execute("""
        CREATE OR REPLACE TABLE clean AS
        SELECT w.* FROM in_window w ANTI JOIN bots b ON w.device_id = b.device_id
    """)
    n = lambda t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
    raw, dedup, win, cln = n("raw"), n("dedup"), n("in_window"), n("clean")
    missing = con.execute("""
        SELECT count(DISTINCT request_id) FILTER (WHERE device_id IS NULL) / count(DISTINCT request_id)
        FROM clean WHERE event = 'request'
    """).fetchone()[0]
    return {
        "raw_rows": raw,
        "duplicates_removed": raw - dedup,
        "bad_timestamps_removed": dedup - win,
        "bot_devices": n("bots"),
        "bot_rows_removed": win - cln,
        "clean_rows": cln,
        "requests_without_device_id_share": float(missing or 0),
    }


def delivery(con: duckdb.DuckDBPyConnection) -> dict:
    rows = con.execute("""
        SELECT campaign_id,
               count(DISTINCT request_id) FILTER (WHERE event = 'request')       AS requests,
               count(DISTINCT request_id) FILTER (WHERE event = 'impression')    AS impressions,
               count(DISTINCT request_id) FILTER (WHERE event = 'error')         AS errors,
               count(DISTINCT request_id) FILTER (WHERE event = 'firstQuartile') AS q25,
               count(DISTINCT request_id) FILTER (WHERE event = 'midpoint')      AS q50,
               count(DISTINCT request_id) FILTER (WHERE event = 'thirdQuartile') AS q75,
               count(DISTINCT request_id) FILTER (WHERE event = 'complete')      AS completes
        FROM clean GROUP BY campaign_id ORDER BY campaign_id
    """).fetchall()
    out = {}
    for c, req, imp, err, q25, q50, q75, comp in rows:
        out[c] = {
            "requests": req, "impressions": imp, "errors": err, "completes": comp,
            "fill_rate": imp / req if req else None,
            "error_rate": err / req if req else None,
            "completion_rate": comp / imp if imp else None,
            "quartiles": {"25%": q25 / imp, "50%": q50 / imp, "75%": q75 / imp, "100%": comp / imp} if imp else {},
        }
    return out


def frequency(con: duckdb.DuckDBPyConnection, config: dict) -> dict:
    """Unique device IDs, average frequency, distribution and cap overruns per campaign."""
    caps = {c["id"]: c["cap"] for c in config["campaigns"]}
    universe = config["universe_devices"]
    con.execute("""
        CREATE OR REPLACE TABLE freq AS
        SELECT campaign_id, device_id, count(DISTINCT request_id) AS n
        FROM clean WHERE event = 'impression' AND device_id IS NOT NULL
        GROUP BY ALL
    """)
    out = {}
    for cid, cap in caps.items():
        uniq, imps, approx = con.execute(f"""
            SELECT count(*), sum(n),
                   (SELECT approx_count_distinct(device_id) FROM clean
                    WHERE event = 'impression' AND campaign_id = '{cid}')
            FROM freq WHERE campaign_id = '{cid}'
        """).fetchone()
        dist = dict(con.execute(f"""
            SELECT least(n, {FREQ_BUCKETS + 1}) AS b, count(*) FROM freq
            WHERE campaign_id = '{cid}' GROUP BY b ORDER BY b
        """).fetchall())
        over = con.execute(f"SELECT count(*) FROM freq WHERE campaign_id = '{cid}' AND n > {cap}").fetchone()[0] \
            if cap else 0
        uniq = uniq or 0
        out[cid] = {
            "cap": cap,
            "unique_ids": uniq,
            "unique_ids_hll": approx,
            "impressions_with_id": int(imps or 0),
            "avg_frequency": (imps / uniq) if uniq else None,
            "reach": uniq / universe,
            "distribution": {(f"{b}" if b <= FREQ_BUCKETS else f"{FREQ_BUCKETS}+"): v for b, v in dist.items()},
            "ids_over_cap": over,
        }
    return out


def errors(con: duckdb.DuckDBPyConnection) -> dict:
    by_code = con.execute("""
        SELECT error_code, count(DISTINCT request_id) FROM clean
        WHERE event = 'error' GROUP BY error_code ORDER BY error_code
    """).fetchall()
    by = {}
    for dim in ("device_type", "publisher"):
        by[dim] = {k: {"requests": r, "errors": e, "error_rate": e / r} for k, r, e in con.execute(f"""
            SELECT {dim},
                   count(DISTINCT request_id) FILTER (WHERE event = 'request'),
                   count(DISTINCT request_id) FILTER (WHERE event = 'error')
            FROM clean GROUP BY {dim} ORDER BY {dim}
        """).fetchall()}
    total = sum(n for _, n in by_code)
    return {"by_code": {str(c): {"errors": n, "share": n / total} for c, n in by_code}, **by}


def completion_by_device(con: duckdb.DuckDBPyConnection) -> dict:
    return {d: c / i for d, i, c in con.execute("""
        SELECT device_type,
               count(DISTINCT request_id) FILTER (WHERE event = 'impression'),
               count(DISTINCT request_id) FILTER (WHERE event = 'complete')
        FROM clean GROUP BY device_type ORDER BY device_type
    """).fetchall()}


def analyze(data_dir: str | Path) -> dict:
    t0 = time.perf_counter()
    con, config = connect(data_dir)
    result = {
        "flight": [config["flight_start"], config["flight_end"]],
        "universe_devices": config["universe_devices"],
        "cleaning": clean(con, config),
    }
    result["delivery"] = delivery(con)
    result["frequency"] = frequency(con, config)
    result["errors"] = errors(con)
    result["completion_by_device"] = completion_by_device(con)
    result["seconds"] = time.perf_counter() - t0
    con.close()
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Clean ad server logs and compute delivery metrics.")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    print(json.dumps(analyze(a.data), indent=2))


if __name__ == "__main__":
    main()
