"""Snowflake source for the pharma streams (clinical, QC, supply).

Design rules (and why):

* The loader NORMALIZES, it does not CLEAN. It lower-cases column names (Snowflake returns
  UPPERCASE) and parses the DATE column; values pass through untouched. Deciding whether data is
  usable is the engine's job, at its shared chokepoints (PHARMA.extract -> validated_daily_stream /
  validated_clinical_daily -> kpi_series_reason). A loader that "fixed" data would be a second,
  divergent validator -- the exact failure mode this codebase is built to avoid.
* ONE consistent snapshot. The session's CURRENT_TIMESTAMP is read once and every table is read
  with Time Travel ``AT(TIMESTAMP => ...)`` at that instant, so the three streams can't come from
  different moments of a concurrent load. The timestamp and each query id are recorded.
* Fail closed, per stream. A connection failure yields NO streams; a missing table/column drops
  only that stream. The engine then reports DATA_QUALITY for the affected KPIs. A source failure
  is never a crash and never an all-clear. The error (type + truncated message) is recorded in the
  lineage block that goes into the audit log.
* Explicit columns + ORDER BY. ``SELECT *`` would silently accept schema drift; ordering is also
  enforced again downstream (validated_daily_stream sorts by date), so correctness never depends
  on the SQL alone.
* Keyless by default. ``snowflake-connector-python`` is an optional dependency imported lazily;
  nothing here runs unless ``--source snowflake`` is chosen. Auth is key-pair only (no password),
  with the private key file kept OUTSIDE the repository.

Reproducibility (stated honestly): the run records the snapshot timestamp, the SQL hash and the
Snowflake query id per table, plus the engine's input_data_hash over the exact frames analysed.
Re-reading the same snapshot is possible only within the table's Time Travel retention window
(1 day by default); after that, the hash proves WHAT was analysed but the warehouse can no longer
serve it again.
"""
from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")
_ACCOUNT = re.compile(r"^[A-Za-z0-9_.-]+$")
_MAX_ERR = 300


@dataclass(frozen=True)
class TableSpec:
    name: str
    columns: tuple[str, ...]
    order_by: tuple[str, ...]


# Column order matches the generators exactly, so a clean round trip is frame-identical.
PHARMA_TABLES: dict[str, TableSpec] = {
    "clinical": TableSpec(
        "CLINICAL",
        ("DATE", "SITE_ID", "DAILY_ENROLLMENT", "CUMULATIVE_ENROLLMENT",
         "SCREEN_FAIL_RATE", "DROPOUT_RATE", "SOURCE_TIER"),
        ("SITE_ID", "DATE"),
    ),
    "qc": TableSpec(
        "QC",
        ("DATE", "BATCHES_TESTED", "BATCHES_PASSED", "PASS_RATE", "OOS_EVENTS", "CALIBRATION_OFFSET"),
        ("DATE",),
    ),
    "supply": TableSpec(
        "SUPPLY",
        ("DATE", "INVENTORY_UNITS", "LEAD_TIME_DAYS", "SUPPLIER_RELIABILITY"),
        ("DATE",),
    ),
}


@dataclass(frozen=True)
class SnowflakeSourceConfig:
    account: str
    user: str = "ORGPULSE_SVC"
    role: str = "ORGPULSE_ROLE"
    warehouse: str = "ORGPULSE_WH"
    database: str = "ORGPULSE"
    schema: str = "PHARMA_OPS"
    private_key_file: str = str(Path.home() / ".snowflake" / "orgpulse_rsa_key.p8")

    def __post_init__(self) -> None:
        # Identifiers are interpolated into SQL text (they cannot be bind parameters), so they
        # are validated to plain identifiers here, at construction -- never at query time.
        if not isinstance(self.account, str) or not _ACCOUNT.match(self.account):
            raise ValueError(f"invalid Snowflake account identifier: {self.account!r}")
        for field in ("user", "role", "warehouse", "database", "schema"):
            v = getattr(self, field)
            if not isinstance(v, str) or not _IDENT.match(v):
                raise ValueError(f"invalid Snowflake {field} identifier: {v!r}")

    @classmethod
    def from_env(cls) -> SnowflakeSourceConfig:
        account = os.environ.get("ORGPULSE_SF_ACCOUNT", "")
        if not account:
            raise ValueError("set ORGPULSE_SF_ACCOUNT (e.g. ORGNAME-ACCOUNTNAME) to use the Snowflake source")
        overrides = {
            f: os.environ[f"ORGPULSE_SF_{f.upper()}"]
            for f in ("user", "role", "warehouse", "database", "schema", "private_key_file")
            if os.environ.get(f"ORGPULSE_SF_{f.upper()}")
        }
        return cls(account=account, **overrides)

    def qualified(self, table: str) -> str:
        return f"{self.database}.{self.schema}.{table}"


def connect(cfg: SnowflakeSourceConfig):
    """Open a key-pair-authenticated connection (lazy import: optional dependency)."""
    import snowflake.connector  # noqa: PLC0415  (optional dependency)

    return snowflake.connector.connect(
        account=cfg.account, user=cfg.user, role=cfg.role, warehouse=cfg.warehouse,
        database=cfg.database, schema=cfg.schema, private_key_file=cfg.private_key_file,
        session_parameters={"QUERY_TAG": "orgpulse", "TIMEZONE": "UTC"},
        server_session_keep_alive=False,
    )


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:_MAX_ERR]


def table_sql(cfg: SnowflakeSourceConfig, spec: TableSpec) -> str:
    cols = ", ".join(f'"{c}"' for c in spec.columns)
    order = ", ".join(f'"{c}"' for c in spec.order_by)
    return (f"SELECT {cols} FROM {cfg.qualified(spec.name)} "
            f"AT(TIMESTAMP => TO_TIMESTAMP_TZ(%s)) ORDER BY {order}")


def _to_frame(cursor) -> pd.DataFrame:
    cols = [d[0].lower() for d in cursor.description]
    df = pd.DataFrame(cursor.fetchall(), columns=cols)
    if "date" in df.columns:
        # Parse only. An unparseable value becomes NaT, which the engine's date contract rejects
        # (DATA_QUALITY) -- it is never silently dropped or replaced here.
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def load_pharma_streams(
    cfg: SnowflakeSourceConfig,
    connect: Callable[[SnowflakeSourceConfig], object] = connect,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Read the pharma streams at one snapshot. Returns (streams, lineage).

    ``streams`` contains only the streams that were read successfully (possibly none).
    ``lineage`` is a JSON-serializable block for the audit log.
    """
    lineage: dict = {
        "source": "snowflake",
        "account": cfg.account,
        "database": cfg.database,
        "schema": cfg.schema,
        "snapshot_ts": None,
        "tables": {},
        "errors": {},
    }
    streams: dict[str, pd.DataFrame] = {}
    try:
        conn = connect(cfg)
    except Exception as exc:  # untrusted boundary: any failure -> no streams, recorded
        lineage["errors"]["connection"] = _err(exc)
        return streams, lineage
    try:
        cur = conn.cursor()
        try:
            cur.execute(
                "SELECT TO_VARCHAR(CURRENT_TIMESTAMP(), 'YYYY-MM-DD\"T\"HH24:MI:SS.FF3TZH:TZM') AS TS"
            )
            snapshot = cur.fetchall()[0][0]
            if not isinstance(snapshot, str) or not snapshot:
                raise ValueError(f"unexpected snapshot timestamp {snapshot!r}")
        except Exception as exc:
            lineage["errors"]["connection"] = _err(exc)
            return streams, lineage
        lineage["snapshot_ts"] = snapshot

        meta: dict[str, tuple] = {}
        try:
            cur.execute(
                f"SELECT TABLE_NAME, TO_VARCHAR(LAST_ALTERED), ROW_COUNT FROM {cfg.database}.INFORMATION_SCHEMA.TABLES "
                "WHERE TABLE_SCHEMA = %s",
                (cfg.schema,),
            )
            meta = {str(r[0]).upper(): (r[1], r[2]) for r in cur.fetchall()}
        except Exception as exc:
            # Metadata is informational (it is NOT the snapshot); its absence is recorded, not fatal.
            lineage["metadata_error"] = _err(exc)

        for name, spec in PHARMA_TABLES.items():
            sql = table_sql(cfg, spec)
            try:
                cur.execute(sql, (snapshot,))
                df = _to_frame(cur)
            except Exception as exc:
                lineage["errors"][name] = _err(exc)
                continue
            streams[name] = df
            last_altered = meta.get(spec.name, (None, None))[0]
            lineage["tables"][name] = {
                "table": cfg.qualified(spec.name),
                "rows": int(len(df)),
                "query_id": getattr(cur, "sfqid", None),
                "sql_sha256": hashlib.sha256(sql.encode("utf-8")).hexdigest(),
                "last_altered": None if last_altered is None else str(last_altered),
            }
        return streams, lineage
    finally:
        try:
            conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------------------------
# Loading (demo/ops tooling): write the generated pharma streams into Snowflake, optionally with
# a named corruption scenario so the fail-safe behaviour can be demonstrated against a real warehouse.
# ---------------------------------------------------------------------------------------------

_SF_TYPES: dict[str, str] = {
    "DATE": "DATE", "SITE_ID": "NUMBER(10,0)", "DAILY_ENROLLMENT": "NUMBER(10,0)",
    "CUMULATIVE_ENROLLMENT": "NUMBER(10,0)", "SCREEN_FAIL_RATE": "FLOAT", "DROPOUT_RATE": "FLOAT",
    "SOURCE_TIER": "VARCHAR", "BATCHES_TESTED": "NUMBER(10,0)", "BATCHES_PASSED": "NUMBER(10,0)",
    "PASS_RATE": "FLOAT", "OOS_EVENTS": "NUMBER(10,0)", "CALIBRATION_OFFSET": "FLOAT",
    "INVENTORY_UNITS": "NUMBER(10,0)", "LEAD_TIME_DAYS": "FLOAT", "SUPPLIER_RELIABILITY": "FLOAT",
}

# Each scenario reproduces a realistic warehouse failure. Expected engine outcome in comments.
SCENARIOS = ("clean", "duplicate-qc-load", "drop-site-row", "negative-enrollment", "missing-supply-table")


def apply_scenario(streams: dict[str, pd.DataFrame], scenario: str) -> dict[str, pd.DataFrame]:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")
    s = {k: v.copy() for k, v in streams.items()}
    if scenario == "duplicate-qc-load":          # table loaded twice -> QC KPIs DATA_QUALITY
        s["qc"] = pd.concat([s["qc"], s["qc"]], ignore_index=True)
    elif scenario == "drop-site-row":            # partial load lost one site-day -> enrollment DATA_QUALITY
        c = s["clinical"]
        victim = c[(c["site_id"] == c["site_id"].max()) & (c["date"] == c["date"].max() - pd.Timedelta(days=10))]
        s["clinical"] = c.drop(index=victim.index).reset_index(drop=True)
    elif scenario == "negative-enrollment":      # impossible value inside a plausible daily sum
        c = s["clinical"]
        s["clinical"] = c.assign(daily_enrollment=c["daily_enrollment"].where(c.index != len(c) // 2, -2))
    elif scenario == "missing-supply-table":     # table absent -> supply KPI DATA_QUALITY, exit code 2
        del s["supply"]
    return s


def _py(v):
    # numpy scalars -> python; Timestamp -> date (DATE column). NaN/None -> NULL.
    if v is None or (isinstance(v, float) and v != v):
        return None
    if isinstance(v, pd.Timestamp):
        return v.date()
    return v.item() if hasattr(v, "item") else v


def write_pharma_tables(
    cfg: SnowflakeSourceConfig,
    streams: dict[str, pd.DataFrame],
    connect: Callable[[SnowflakeSourceConfig], object] = connect,
) -> dict[str, int]:
    """CREATE OR REPLACE each pharma table and insert its rows. A stream absent from ``streams``
    has its table DROPPED (so a missing-table scenario is real). Returns {stream: rows}."""
    conn = connect(cfg)
    written: dict[str, int] = {}
    try:
        cur = conn.cursor()
        for name, spec in PHARMA_TABLES.items():
            fq = cfg.qualified(spec.name)
            if name not in streams:
                cur.execute(f"DROP TABLE IF EXISTS {fq}")
                continue
            cols = ", ".join(f'"{c}" {_SF_TYPES[c]}' for c in spec.columns)
            cur.execute(f"CREATE OR REPLACE TABLE {fq} ({cols})")
            df = streams[name]
            rows = [tuple(_py(v) for v in r) for r in df[[c.lower() for c in spec.columns]].itertuples(index=False, name=None)]
            placeholders = ", ".join(["%s"] * len(spec.columns))
            quoted = ", ".join(f'"{c}"' for c in spec.columns)
            cur.executemany(f"INSERT INTO {fq} ({quoted}) VALUES ({placeholders})", rows)
            written[name] = len(rows)
        return written
    finally:
        try:
            conn.close()
        except Exception:
            pass
