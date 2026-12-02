"""`orgpulse run --source snowflake`: same pipeline, same validators, Snowflake lineage in the audit.

Uses an injected loader (no network). The generated path must be unchanged by this feature.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from typer.testing import CliRunner

from orgpulse import cli
from orgpulse.cli import app, write_run
from orgpulse.domains.pharma import PHARMA
from orgpulse.governance.audit import HashChainedAuditLog

DAYS = 200


def _lineage(errors=None):
    return {"source": "snowflake", "account": "TEST", "database": "ORGPULSE", "schema": "PHARMA_OPS",
            "snapshot_ts": "2026-12-02T10:00:00.000+01:00", "tables": {}, "errors": errors or {}}


def _clean_loader():
    return PHARMA.generate(date(2026, 1, 1), DAYS, 42), _lineage()


def _run_payload(out: Path) -> dict:
    return HashChainedAuditLog(out / "audit.jsonl").entries()[0].payload


def test_snowflake_run_writes_verifying_artifacts_with_source_lineage(tmp_path):
    from streamlit_app import data

    write_run(out=tmp_path, days=DAYS, seed=42, offline=True, source="snowflake", loader=_clean_loader)
    ok, reason = data.verify_run(tmp_path)
    assert ok, reason
    p = _run_payload(tmp_path)
    assert p["source"]["source"] == "snowflake"
    assert p["source"]["snapshot_ts"].startswith("2026-12-02")
    assert p["seed"] is None and p["days"] is None   # generation params do not apply to a warehouse read


def test_clean_snowflake_run_matches_generated_run(tmp_path):
    a, b = tmp_path / "gen", tmp_path / "sf"
    write_run(out=a, days=DAYS, seed=42, offline=True)
    write_run(out=b, days=DAYS, seed=42, offline=True, source="snowflake", loader=_clean_loader)
    fa, fb = (json.loads((d / "findings.json").read_text()) for d in (a, b))
    for key in ("overall_severity", "alert", "kpi_findings", "forecast", "recommendations"):
        assert fa[key] == fb[key], key
    # Same exact input bytes analysed -> same input-data hash on both paths.
    assert _run_payload(a)["input_data_hash"] == _run_payload(b)["input_data_hash"]


def test_generated_path_audit_payload_is_unchanged(tmp_path):
    write_run(out=tmp_path, days=DAYS, seed=42, offline=True)
    p = _run_payload(tmp_path)
    assert "source" not in p
    assert p["seed"] == 42 and p["days"] == DAYS


def test_unreachable_snowflake_is_data_quality_never_safe_and_still_audited(tmp_path):
    from streamlit_app import data

    def down():
        return {}, _lineage({"connection": "OperationalError: could not connect"})

    f = write_run(out=tmp_path, days=DAYS, seed=42, offline=True, source="snowflake", loader=down)
    assert f.overall_severity == "DATA_QUALITY"
    fj = json.loads((tmp_path / "findings.json").read_text())
    assert all(k["severity"] == "DATA_QUALITY" for k in fj["kpi_findings"])
    assert fj["forecast"] == {}
    ok, reason = data.verify_run(tmp_path)
    assert ok, reason
    assert _run_payload(tmp_path)["source"]["errors"]["connection"].startswith("OperationalError")


def test_partial_snowflake_failure_only_degrades_affected_kpis(tmp_path):
    def no_supply():
        s = PHARMA.generate(date(2026, 1, 1), DAYS, 42)
        del s["supply"]
        return s, _lineage({"supply": "ProgrammingError: Object 'SUPPLY' does not exist"})

    f = write_run(out=tmp_path, days=DAYS, seed=42, offline=True, source="snowflake", loader=no_supply)
    sev = {k.kpi: k.severity for k in f.kpi_findings}
    assert sev["lead_time_days"] == "DATA_QUALITY"
    assert sev["daily_enrollment"] != "DATA_QUALITY"
    assert f.overall_severity == "DATA_QUALITY"


def test_cli_snowflake_exits_nonzero_when_source_had_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_default_snowflake_loader",
                        lambda: (lambda: ({}, _lineage({"connection": "boom"}))))
    r = CliRunner().invoke(app, ["run", "--source", "snowflake", "--out", str(tmp_path)])
    assert r.exit_code == 2, r.output
    assert (tmp_path / "findings.json").exists()      # the governed DATA_QUALITY record is still written
    assert "DATA_QUALITY" in r.output


def test_cli_snowflake_clean_exits_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_default_snowflake_loader", lambda: _clean_loader)
    r = CliRunner().invoke(app, ["run", "--source", "snowflake", "--out", str(tmp_path)])
    assert r.exit_code == 0, r.output


def test_cli_rejects_unknown_source(tmp_path):
    r = CliRunner().invoke(app, ["run", "--source", "excel", "--out", str(tmp_path)])
    assert r.exit_code != 0
    assert not (tmp_path / "findings.json").exists()


def test_cli_snowflake_without_account_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.delenv("ORGPULSE_SF_ACCOUNT", raising=False)
    r = CliRunner().invoke(app, ["run", "--source", "snowflake", "--out", str(tmp_path)])
    assert r.exit_code != 0
    assert "ORGPULSE_SF_ACCOUNT" in r.output
    assert not (tmp_path / "findings.json").exists()
