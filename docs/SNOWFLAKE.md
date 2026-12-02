# Snowflake data source (opt-in)

OrgPulse's default data source is the deterministic in-process generator: keyless, offline and
reproducible. This extension adds **Snowflake as an optional source** for the same three pharma
streams (clinical, QC, supply). The engine, the validators, the dashboard and the committed demo
runs are unchanged. Nothing here runs unless you pass `--source snowflake`.

## Run it

```bash
uv sync --extra snowflake
export ORGPULSE_SF_ACCOUNT=<ORGNAME-ACCOUNTNAME>          # key-pair auth, see "Setup" below

uv run orgpulse snowflake-load                              # generate (seed 42, 260 days) and load
uv run orgpulse run --source snowflake                      # -> runs/snowflake-latest/

# Demonstrate fail-safe behaviour against the real warehouse:
uv run orgpulse snowflake-load --scenario duplicate-qc-load      # table loaded twice
uv run orgpulse snowflake-load --scenario drop-site-row          # partial load lost one site-day
uv run orgpulse snowflake-load --scenario negative-enrollment    # impossible value inside a plausible sum
uv run orgpulse snowflake-load --scenario missing-supply-table   # table absent
uv run orgpulse run --source snowflake
```

Measured against a live trial account (AWS eu-central-2, Zurich):

| Scenario | Affected KPI(s) | Overall | Forecast | Exit code |
|---|---|---|---|---|
| clean | none | CRITICAL (same as the generated path) | published | 0 |
| duplicate-qc-load | pass_rate, calibration_offset → DATA_QUALITY | DATA_QUALITY | published (hero unaffected) | 0 |
| drop-site-row | daily_enrollment → DATA_QUALITY | DATA_QUALITY | **withheld** (hero unusable) | 0 |
| negative-enrollment | daily_enrollment → DATA_QUALITY | DATA_QUALITY | **withheld** | 0 |
| missing-supply-table | lead_time_days → DATA_QUALITY | DATA_QUALITY | published | **2** (source error) |

On clean data the Snowflake run is **identical** to the generated run: the same findings,
forecast, recommendations and `input_data_hash`. Floats, ints and dates round-trip through the
warehouse bit-exactly.

Exit code 2 means "the source itself failed" (connection, missing table or column). The
governed DATA_QUALITY record is still written, and the non-zero exit lets a scheduler alert.
Bad *data* that the source delivered successfully is a DATA_QUALITY finding with exit code 0,
the same as on the generated path.

## Design decisions and trade-offs

**1. The loader normalizes; it does not clean.** It lower-cases column names (Snowflake
returns UPPERCASE) and parses the date column. Values pass through untouched. Whether data is
usable is decided only at the engine's shared chokepoints (`PHARMA.extract` →
`validated_daily_stream` / `validated_clinical_daily` → `kpi_series_reason`). A loader that
"fixed" data would be a second validator that drifts from the first, and this codebase has
already paid for that failure mode in earlier review rounds.

**2. The warehouse exposed gaps in the engine, so they were fixed in the engine.** The synthetic
generators always produce ordered, gap-free, one-row-per-key data, so those properties were
never checked. A warehouse breaks all of them. Before this change:
- a QC table loaded twice was scored normally;
- rows returned out of order were scored in arrival order, producing a spurious **CRITICAL**;
- a partial load that dropped one site's row for one day summed to a smaller, valid-looking total.

These checks now live at the shared extraction point, so **every** path (the run CLI, the
autonomous tick, any source) is protected, not only the Snowflake path:
- QC/supply: parseable dates, exactly one row per day, a contiguous calendar, rows put in date order;
- clinical: a contiguous calendar and a complete date × site grid.

Row order is treated as non-data (it's sorted), while duplicates, gaps and missing dimension
rows are DATA_QUALITY. On generator data these checks change nothing: the existing tests pass
and the committed `runs/` regenerate byte-identically.

**3. One consistent snapshot.** The session's `CURRENT_TIMESTAMP` is read once, and every
table is read with Time Travel `AT(TIMESTAMP => …)` at that instant. The three streams therefore
cannot come from different moments of a concurrent load.

**4. Fail closed, per stream.**
- A connection failure yields no streams, so every KPI is DATA_QUALITY.
- A missing table or column drops only that stream.
- The error (type plus message, truncated to 300 characters) goes into the audit lineage block.

A source failure is never a crash and never an all-clear.

**5. Explicit columns and ORDER BY.** `SELECT *` would silently accept schema drift. Ordering is
also enforced downstream, so correctness never depends on the SQL alone.

**6. Lineage in the audit log.** The hash-chained `run` entry gains a `source` block with the
account, snapshot timestamp, and per table: the fully qualified name, row count, Snowflake query
id, SHA-256 of the SQL text, and `LAST_ALTERED`. `seed` and `days` are recorded as `null`
because they did not produce the data. The generated path's audit payload is unchanged.

**7. Security.**
- Authentication is key-pair only: a `TYPE = SERVICE` user with no password.
- The private key lives outside the repository (`~/.snowflake/orgpulse_rsa_key.p8`, mode 600).
- A least-privilege role can use only the `ORGPULSE` database and the `ORGPULSE_WH` warehouse.
- The warehouse is XSMALL, auto-suspends after 60 s, and has a 20-credit monthly resource monitor.
- Identifiers interpolated into SQL are validated as plain identifiers when the config is built;
  values (the snapshot timestamp) are bind parameters.

**8. Split-plane preserved.** The dashboard imports no Snowflake code, and Snowflake runs write
to `runs/snowflake-latest` by default, never to the committed `runs/latest` the dashboard serves.
`snowflake-connector-python` is an optional extra (`[snowflake]`) imported lazily.

## Limitations (stated plainly)

- **Re-reading a snapshot is time-limited.** The audit records *what* was analysed (the snapshot
  timestamp, query ids, and the hash of the exact frames). The warehouse can serve that snapshot
  again only within the table's Time Travel retention (1 day by default). After that, the hash
  still proves what was analysed, but the data cannot be re-fetched from Snowflake.
- **`LAST_ALTERED` is current metadata, not snapshot metadata.** It's informational.
- **The data is synthetic.** The warehouse holds the same generated streams as the default path.
  This extension demonstrates the integration and its failure handling, not real operational data.
- **Only `run` supports Snowflake.** The autonomous `tick` still uses the generator. The tick
  goes through the same strengthened extraction contract, but it has no Snowflake loader yet.

## Setup (one time)

1. Create a Snowflake trial account (AWS, a European region).
2. Generate a key pair locally:
   `openssl genrsa 2048 | openssl pkcs8 -topk8 -nocrypt -out ~/.snowflake/orgpulse_rsa_key.p8`
3. As `ACCOUNTADMIN`, create:
   - warehouse `ORGPULSE_WH` (XSMALL, `AUTO_SUSPEND = 60`) with a resource monitor;
   - database `ORGPULSE` and schema `PHARMA_OPS`;
   - role `ORGPULSE_ROLE`, granted usage on the warehouse and database and `ALL` on the schema;
   - user `ORGPULSE_SVC` (`TYPE = SERVICE`, `RSA_PUBLIC_KEY = '<public key>'`), granted that role.

Defaults can be overridden with the `ORGPULSE_SF_USER`, `_ROLE`, `_WAREHOUSE`, `_DATABASE`,
`_SCHEMA` and `_PRIVATE_KEY_FILE` environment variables.

## Tests

The tests are offline and keyless (a fake DB-API connection; no network):
- `tests/sources/test_snowflake_source.py`: round-trip identity, single snapshot, per-stream
  failure, values not cleaned, Decimal handling, identifier validation.
- `tests/sources/test_cli_snowflake.py`: verifiable audit with source lineage, parity with the
  generated path, exit codes, unchanged generated-path payload.
- `tests/sources/test_snowflake_load.py`: table writer and every corruption scenario.
- `tests/domains/test_stream_contract.py`: the strengthened extraction contract.

Each new guard was mutation-tested (removed, and the suite checked to fail): 10 of 10 were killed.
