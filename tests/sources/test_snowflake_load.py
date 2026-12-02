"""Loader tooling (offline): DDL/INSERT shape and the corruption scenarios' engine outcomes."""
from __future__ import annotations

from datetime import date

import pytest

from orgpulse.domains.pharma import PHARMA
from orgpulse.pipeline.nodes import detect_node
from orgpulse.sources.snowflake import (
    SCENARIOS, SnowflakeSourceConfig, apply_scenario, write_pharma_tables,
)


class RecCursor:
    def __init__(self, log):
        self.log = log

    def execute(self, sql, params=None):
        self.log.append(("execute", sql, None))

    def executemany(self, sql, rows):
        self.log.append(("executemany", sql, rows))


class RecConn:
    def __init__(self):
        self.log = []
        self.closed = False

    def cursor(self):
        return RecCursor(self.log)

    def close(self):
        self.closed = True


def _gen():
    return PHARMA.generate(date(2026, 1, 1), 200, 42)


def test_write_creates_typed_tables_and_inserts_plain_python_values():
    conn = RecConn()
    written = write_pharma_tables(SnowflakeSourceConfig(account="T"), _gen(), connect=lambda c: conn)
    assert written == {"clinical": 1600, "qc": 200, "supply": 200}
    ddl = [s for k, s, _ in conn.log if k == "execute"]
    assert any('CREATE OR REPLACE TABLE ORGPULSE.PHARMA_OPS.QC ("DATE" DATE' in s for s in ddl)
    rows = next(r for k, s, r in conn.log if k == "executemany" and ".QC " in s)
    assert type(rows[0][0]).__name__ == "date"
    assert all(type(v).__module__ == "builtins" for v in rows[0][1:])
    assert conn.closed


def test_missing_table_scenario_drops_the_table():
    conn = RecConn()
    write_pharma_tables(SnowflakeSourceConfig(account="T"), apply_scenario(_gen(), "missing-supply-table"),
                        connect=lambda c: conn)
    assert any(s == "DROP TABLE IF EXISTS ORGPULSE.PHARMA_OPS.SUPPLY" for _, s, _ in conn.log)


@pytest.mark.parametrize("scenario,dq_kpi", [
    ("duplicate-qc-load", "pass_rate"),
    ("drop-site-row", "daily_enrollment"),
    ("negative-enrollment", "daily_enrollment"),
    ("missing-supply-table", "lead_time_days"),
])
def test_each_corruption_scenario_is_data_quality(scenario, dq_kpi):
    sev = {f.kpi: f.severity for f in detect_node({"streams": apply_scenario(_gen(), scenario)}, PHARMA)["kpi_findings"]}
    assert sev[dq_kpi] == "DATA_QUALITY", sev


def test_clean_scenario_is_unchanged_and_unknown_rejected():
    g = _gen()
    c = apply_scenario(g, "clean")
    assert all(c[k].equals(g[k]) for k in g)
    with pytest.raises(ValueError):
        apply_scenario(g, "nope")
    assert "clean" in SCENARIOS
