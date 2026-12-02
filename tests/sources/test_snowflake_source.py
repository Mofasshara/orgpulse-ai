"""Snowflake data source: offline tests against a fake DB-API connection (no network, no key).

Contract under test:
- Clean warehouse data round-trips to frames IDENTICAL to the generated source (so findings and
  the input-data hash match the generated path exactly).
- All tables are read at ONE consistent snapshot (Time Travel AT the same timestamp), in date
  order, with explicit columns.
- ANY failure (connection, missing table, missing column) drops only the affected stream and is
  recorded in the lineage block; the pipeline then reports DATA_QUALITY for those KPIs. A source
  failure is never a crash and never an all-clear.
"""
from __future__ import annotations

import re
from datetime import date
from decimal import Decimal

import pandas as pd
import pytest

from orgpulse.domains.pharma import PHARMA
from orgpulse.pipeline.nodes import detect_node
from orgpulse.sources.snowflake import PHARMA_TABLES, SnowflakeSourceConfig, load_pharma_streams

SNAPSHOT = "2026-12-02T10:00:00.000+01:00"


def _generated(days=200, seed=42) -> dict:
    return PHARMA.generate(date(2026, 1, 1), days, seed)


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.description = None
        self._rows: list = []
        self.sfqid = None

    def execute(self, sql, params=None):
        self.conn.queries.append((sql, params))
        self.sfqid = f"qid-{len(self.conn.queries)}"
        if "CURRENT_TIMESTAMP" in sql:
            self.description = [("TS",)]
            self._rows = [(SNAPSHOT,)]
            return self
        if "INFORMATION_SCHEMA.TABLES" in sql:
            self.description = [("TABLE_NAME",), ("LAST_ALTERED",), ("ROW_COUNT",)]
            self._rows = [(t, "2026-12-01T09:00:00Z", len(df)) for t, df in self.conn.tables.items()]
            return self
        m = re.search(r"FROM\s+(?:\w+\.)*(\w+)\s+AT", sql)
        table = m.group(1)
        if table not in self.conn.tables:
            raise RuntimeError(f"SQL compilation error: Object '{table}' does not exist")
        df = self.conn.tables[table]
        cols = [c.strip() for c in re.search(r"SELECT\s+(.*?)\s+FROM", sql, re.S).group(1).split(",")]
        cols = [c.strip('"') for c in cols]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise RuntimeError(f"SQL compilation error: invalid identifier '{missing[0]}'")
        # Snowflake hands back UPPERCASE names, datetime.date for DATE, python ints/floats.
        self.description = [(c,) for c in cols]
        order = [c.strip().strip('"') for c in re.search(r"ORDER BY\s+(.*)$", sql).group(1).split(",")]
        df = df.sort_values(order, kind="stable")
        self._rows = [tuple(r) for r in df[cols].itertuples(index=False, name=None)]
        return self

    def fetchall(self):
        return list(self._rows)

    def close(self):
        pass


class FakeConn:
    def __init__(self, tables: dict[str, pd.DataFrame]):
        self.tables = tables
        self.queries: list = []
        self.closed = False

    def cursor(self):
        return FakeCursor(self)

    def close(self):
        self.closed = True


def _as_warehouse(streams: dict) -> dict[str, pd.DataFrame]:
    """What the warehouse holds: UPPERCASE columns, DATE as datetime.date, rows shuffled."""
    out = {}
    for name, table in PHARMA_TABLES.items():
        df = streams[name].copy()
        df["date"] = df["date"].dt.date
        df.columns = [c.upper() for c in df.columns]
        out[table.name] = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    return out


def _cfg() -> SnowflakeSourceConfig:
    return SnowflakeSourceConfig(account="TEST-ACCT")


def test_clean_round_trip_is_identical_to_generated_frames():
    gen = _generated()
    conn = FakeConn(_as_warehouse(gen))
    streams, lineage = load_pharma_streams(_cfg(), connect=lambda cfg: conn)
    assert set(streams) == {"clinical", "qc", "supply"}
    for name in streams:
        pd.testing.assert_frame_equal(streams[name], gen[name])
    assert lineage["errors"] == {}
    assert conn.closed


def test_all_tables_read_at_one_snapshot_in_date_order_with_explicit_columns():
    conn = FakeConn(_as_warehouse(_generated()))
    _, lineage = load_pharma_streams(_cfg(), connect=lambda cfg: conn)
    reads = [(sql, p) for sql, p in conn.queries if " AT(TIMESTAMP" in sql]
    assert len(reads) == 3
    for sql, params in reads:
        assert "SELECT *" not in sql.upper()
        assert re.search(r'ORDER BY[^;]*"DATE"', sql)
        assert params == (SNAPSHOT,)
    assert lineage["snapshot_ts"] == SNAPSHOT
    assert lineage["source"] == "snowflake"
    for name, table in PHARMA_TABLES.items():
        t = lineage["tables"][name]
        assert t["table"] == f"ORGPULSE.PHARMA_OPS.{table.name}"
        assert t["rows"] == len(_generated()[name])
        assert t["query_id"].startswith("qid-")
        assert t["last_altered"] == "2026-12-01T09:00:00Z"
        assert len(t["sql_sha256"]) == 64


def test_findings_match_generated_path_exactly():
    gen = _generated()
    conn = FakeConn(_as_warehouse(gen))
    streams, _ = load_pharma_streams(_cfg(), connect=lambda cfg: conn)
    a = detect_node({"streams": gen}, PHARMA)
    b = detect_node({"streams": streams}, PHARMA)
    assert a == b


def test_connection_failure_yields_no_streams_and_records_error():
    def boom(cfg):
        raise RuntimeError("250001: Could not connect to Snowflake backend")
    streams, lineage = load_pharma_streams(_cfg(), connect=boom)
    assert streams == {}
    assert "connection" in lineage["errors"]
    out = detect_node({"streams": streams}, PHARMA)
    assert out["overall_severity"] == "DATA_QUALITY"
    assert all(f.severity == "DATA_QUALITY" for f in out["kpi_findings"])


def test_missing_table_drops_only_that_stream():
    wh = _as_warehouse(_generated())
    del wh[PHARMA_TABLES["supply"].name]
    conn = FakeConn(wh)
    streams, lineage = load_pharma_streams(_cfg(), connect=lambda cfg: conn)
    assert set(streams) == {"clinical", "qc"}
    assert "supply" in lineage["errors"]
    sev = {f.kpi: f.severity for f in detect_node({"streams": streams}, PHARMA)["kpi_findings"]}
    assert sev["lead_time_days"] == "DATA_QUALITY"
    assert sev["pass_rate"] != "DATA_QUALITY"
    assert conn.closed


def test_missing_column_drops_only_that_stream():
    wh = _as_warehouse(_generated())
    wh[PHARMA_TABLES["qc"].name] = wh[PHARMA_TABLES["qc"].name].drop(columns=["PASS_RATE"])
    streams, lineage = load_pharma_streams(_cfg(), connect=lambda cfg: FakeConn(wh))
    assert "qc" not in streams and "qc" in lineage["errors"]
    sev = {f.kpi: f.severity for f in detect_node({"streams": streams}, PHARMA)["kpi_findings"]}
    assert sev["pass_rate"] == "DATA_QUALITY" and sev["calibration_offset"] == "DATA_QUALITY"


def test_corrupt_values_are_not_cleaned_by_the_loader():
    # The loader normalizes NAMES and DATE type only; values pass through untouched so the
    # shared validators (not the loader) decide. A negative count must still reach the gate.
    gen = _generated()
    wh = _as_warehouse(gen)
    clin = wh[PHARMA_TABLES["clinical"].name]
    clin.loc[clin.index[5], "DAILY_ENROLLMENT"] = -3
    qc = wh[PHARMA_TABLES["qc"].name]
    qc["PASS_RATE"] = qc["PASS_RATE"].astype(object)
    qc.loc[qc.index[3], "PASS_RATE"] = "n/a"
    streams, lineage = load_pharma_streams(_cfg(), connect=lambda cfg: FakeConn(wh))
    assert lineage["errors"] == {}
    assert (streams["clinical"]["daily_enrollment"] == -3).any()
    sev = {f.kpi: f.severity for f in detect_node({"streams": streams}, PHARMA)["kpi_findings"]}
    assert sev["daily_enrollment"] == "DATA_QUALITY"
    assert sev["pass_rate"] == "DATA_QUALITY"


def test_decimal_numbers_from_number_columns_are_accepted():
    # A NUMBER(p,s>0) column comes back as Decimal; that is valid numeric data.
    gen = _generated()
    wh = _as_warehouse(gen)
    sup = wh[PHARMA_TABLES["supply"].name]
    sup["LEAD_TIME_DAYS"] = [Decimal(repr(x)) for x in sup["LEAD_TIME_DAYS"]]
    streams, _ = load_pharma_streams(_cfg(), connect=lambda cfg: FakeConn(wh))
    a = detect_node({"streams": gen}, PHARMA)
    b = detect_node({"streams": streams}, PHARMA)
    assert a == b


def test_double_loaded_table_is_data_quality():
    gen = _generated()
    wh = _as_warehouse(gen)
    t = PHARMA_TABLES["qc"].name
    wh[t] = pd.concat([wh[t], wh[t]]).reset_index(drop=True)
    streams, _ = load_pharma_streams(_cfg(), connect=lambda cfg: FakeConn(wh))
    sev = {f.kpi: f.severity for f in detect_node({"streams": streams}, PHARMA)["kpi_findings"]}
    assert sev["pass_rate"] == "DATA_QUALITY"


def test_config_rejects_unsafe_identifiers():
    with pytest.raises(ValueError):
        SnowflakeSourceConfig(account="X", database="ORGPULSE; DROP TABLE QC")
    with pytest.raises(ValueError):
        SnowflakeSourceConfig(account="")


def test_config_from_env_requires_account(monkeypatch):
    monkeypatch.delenv("ORGPULSE_SF_ACCOUNT", raising=False)
    with pytest.raises(ValueError):
        SnowflakeSourceConfig.from_env()
    monkeypatch.setenv("ORGPULSE_SF_ACCOUNT", "ABC-123")
    cfg = SnowflakeSourceConfig.from_env()
    assert cfg.account == "ABC-123" and cfg.database == "ORGPULSE"


def test_lineage_errors_do_not_leak_long_messages():
    def boom(cfg):
        raise RuntimeError("x" * 5000)
    _, lineage = load_pharma_streams(_cfg(), connect=boom)
    assert len(lineage["errors"]["connection"]) <= 300
