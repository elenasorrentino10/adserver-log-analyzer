# adserver-log-analyzer

[![status: v0.1 under review](https://img.shields.io/badge/status-v0.1%20under%20review-yellow))](#future-work)
[![tests](https://github.com/elenasorrentino10/adserver-log-analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/elenasorrentino10/adserver-log-analyzer/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> **Status: v0.1, under review.** Code, tests and docs are complete for this version; a final review of sources and assumptions is in progress.

> Turns millions of raw, messy ad server log rows into the numbers a media team needs (impressions, unique devices, frequency, errors) and checks them against a planning model.

![Frequency measured on the logs vs estimated by ctv-planner-it](docs/frequency.png)

*Frequency measured on 5 million synthetic log rows vs the estimate of [ctv-planner-it](https://github.com/elenasorrentino10/ctv-planner-it). All data is invented (seed 42). Full example: [docs/report.md](docs/report.md).*

## The problem

An ad server writes one row for every event: request, impression, quartile, error. Log-level data is the most detailed source a publisher or an advertiser has, but it is raw. It has duplicates, broken clocks, bots and missing IDs. Device IDs are not people: one TV can show up under several IDs. The way you clean the logs changes the numbers you report. This project makes that cleaning explicit and tested, and then asks a second question: does the frequency measured on the logs match what a planning model expected?

## How it works

| Step | What happens | Where |
|---|---|---|
| 1. Generate | ~5 million event rows over 14 days, 3 video campaigns, 5 publishers, CTV / mobile / desktop. Exposure per device follows a gamma-Poisson (negative binomial) model; the ad server applies a frequency cap. Parquet files, one per day. | `loggen.py` |
| 2. Make it dirty | duplicated rows, broken device clocks, requests without a device ID, bots, CTV devices whose ID changes every day, a cap counter that sometimes lets one extra impression through | `loggen.py` (`Dirt`) |
| 3. Clean | remove exact duplicates â†’ remove timestamps outside the flight â†’ remove bots (> 20 impressions on one day) â†’ keep rows without ID for delivery, exclude them from reach and frequency | `analyze.clean` |
| 4. Measure | requests, impressions, fill rate, VAST error rate, quartile completion, unique device IDs (exact `COUNT DISTINCT` and the HyperLogLog estimate), average frequency, frequency distribution, IDs over the cap | `analyze.py` (DuckDB SQL) |
| 5. Compare | the measured impressions, device universe and cap go into the [ctv-planner-it](https://github.com/elenasorrentino10/ctv-planner-it) model (Poisson, NBD with k = 1, NBD with k fitted so that the planner reproduces the measured reach) | `compare_planner.py` |
| 6. Report | Markdown report with tables and two charts | `report.py` â†’ `docs/` |

Everything runs on a laptop: DuckDB reads the Parquet files directly, with no database server. On the machine that produced `docs/report.md`, generating 5 million rows took about 14 s and the whole analysis about 9 s.

**Ground truth.** Because the logs are synthetic, the generator also writes `truth.json`: the real devices behind the IDs and every injected problem. A real analyst never has this file. Here it does two jobs: the tests check every SQL result against numbers computed independently with numpy, and the report shows what the cleaning cannot see.

### What the example report shows

These are results of the code on invented data, not market facts:

- Cleaning removes duplicates, broken clocks and bots, but **ID resets stay invisible**: unique device IDs are about 3â€“8% higher than the real devices reached, depending on the campaign.
- Fitting *k* on the logs makes the planner reproduce the measured reach, but the fitted *k* is higher than the one used by the generator (for example 3.6 instead of 1.5 on C2), and the shape of the distribution is still different. Reset IDs look like many light viewers. **A k calibrated on raw device IDs absorbs this error.**
- On clean logs (`loggen.py --clean`) the planner with the true *k* matches the measured reach within one percentage point (this is a test). It confirms that the link between the two projects works; it does not prove the model is right for real audiences.

## Declared limits

- **Invented data.** Campaigns, publishers ("Publisher Aâ€“E"), rates, quartile drop-off, error mix, caps and universe are invented. Only the VAST error codes come from the public IAB specification. Nothing comes from a real ad server or a real company.
- **Model-shaped data.** Exposure is generated with the same family of models (NBD) that the planner uses. On real logs the fit would be worse.
- **Devices, not people.** Reach and frequency are per device ID. There is no co-viewing step here (ctv-planner-it does that) and no cross-device identity.
- **Simple bot rule.** One fixed threshold (> 20 impressions on one day). Real invalid-traffic detection uses many more signals (IP, user agent, timing, lists).
- **ID resets are only measured, not fixed.** Without other signals (IP, household graph) they cannot be undone from the logs.
- **HyperLogLog is an estimate.** DuckDB's `approx_count_distinct` is shown next to the exact count; it is off by 1–5% in the example report and by up to about 15% on the small test data in CI. It is faster on huge tables, but not a number to bill on.
- **Simplified schema.** No auction or price fields, no user agent or IP, no viewability, one flight with fixed dates.

## Run it

Requires Python 3.10+ (tested on 3.10, 3.13 and 3.14).

```bash
pip install -r requirements.txt
python loggen.py                        # ~5 million rows in ./data (about 45 MB of Parquet)
python loggen.py --rows 500000 --clean  # smaller, without injected problems
python analyze.py --data data           # metrics as JSON
python report.py --data data --out docs # Markdown report + charts
python -m pytest -v                     # tests (about 10 s)
```

Files written by `loggen.py`:

```
data/
â”œâ”€â”€ logs/day=2026-11-01/part-0.parquet   one row per event, partitioned by arrival day
â”œâ”€â”€ ...
â”œâ”€â”€ campaigns.json                       what the ad server knows (caps, publishers, flight, universe)
â””â”€â”€ truth.json                           what only the generator knows
```

Log schema: `ts`, `event`, `request_id`, `device_id`, `campaign_id`, `creative_id`, `publisher`, `device_type`, `region`, `error_code`.

## Future work

- Viewability and invalid-traffic signals (IP, user agent, timing) for a better bot rule.
- A household graph to estimate how many IDs belong to the same TV.
- Price fields and win rate, to connect delivery with cost (CPM) as in ctv-planner-it.
- A streaming version (one day at a time) to show memory use on larger volumes.

## Sources

All sources are public and were consulted on 29 November 2026.

1. IAB Tech Lab, *VAST â€” Video Ad Serving Template* (version 4.x), section on error codes: 301 (timeout of the VAST URI in a wrapper), 303 (no VAST response after one or more wrappers), 402 (timeout of the media file), 405 (problem displaying the media file), 900 (undefined error). Also the tracking events used here (impression, firstQuartile, midpoint, thirdQuartile, complete, error). [page](https://iabtechlab.com/standards/vast/)
2. FCP-Asso TV, *Linee guida Programmatic Connected TV* (2022): impressions, unique browsers, frequency and gross contacts as standard CTV metrics. [PDF](https://www.fcponline.it/wp-content/uploads/2021/10/PROGRAMMATIC-GUIDELINES_-FCP-ASSOTV_14072022b.pdf)
3. [ctv-planner-it](https://github.com/elenasorrentino10/ctv-planner-it), the planning model used for the comparison, with its own sources (FCP-Asso TV, Auditel).
4. DuckDB documentation: `approx_count_distinct` (HyperLogLog) and reading Hive-partitioned Parquet. [docs](https://duckdb.org/docs/)

## License

[MIT](LICENSE) for the code. `third_party/planner.py` comes from ctv-planner-it (same author, MIT).
