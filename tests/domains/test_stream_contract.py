"""Stream-contract checks at the shared extraction chokepoint (PHARMA.extract).

The synthetic generators always emit clean, date-ordered, gap-free, one-row-per-key frames, so
the engine never had to check those properties. A warehouse source (Snowflake) can violate every
one of them: rows returned unordered, a table loaded twice, a partial load that dropped one site's
row. Each must make the affected KPI DATA_QUALITY, never a plausible-but-wrong SAFE. These checks
live in extract (not in the Snowflake loader) so EVERY path -- run, tick, any source -- gets them.
"""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from orgpulse.domains.pharma import PHARMA
from orgpulse.pipeline.nodes import detect_node


def _streams(days: int = 200, seed: int = 42) -> dict:
    return PHARMA.generate(date(2026, 1, 1), days, seed)


def _severities(streams: dict) -> dict[str, str]:
    out = detect_node({"streams": streams}, PHARMA)
    return {f.kpi: f.severity for f in out["kpi_findings"]}


def test_clean_generated_streams_pass_the_contract():
    sev = _severities(_streams())
    assert all(s != "DATA_QUALITY" for s in sev.values()), sev


@pytest.mark.parametrize("stream,kpis", [
    ("qc", ("pass_rate", "calibration_offset")),
    ("supply", ("lead_time_days",)),
])
def test_duplicated_day_is_data_quality(stream, kpis):
    s = _streams()
    df = s[stream]
    s[stream] = pd.concat([df, df.iloc[[50]]]).sort_values("date", kind="stable").reset_index(drop=True)
    sev = _severities(s)
    for k in kpis:
        assert sev[k] == "DATA_QUALITY", (k, sev)


@pytest.mark.parametrize("stream,kpis", [
    ("qc", ("pass_rate", "calibration_offset")),
    ("supply", ("lead_time_days",)),
])
def test_unordered_rows_are_put_in_date_order_not_scored_as_given(stream, kpis):
    # Row order is not data: a warehouse may return rows in any order. The series must be
    # assessed in DATE order (identical to the ordered result), never in arrival order --
    # scoring a shuffled series produced a spurious CRITICAL before this contract existed.
    s = _streams()
    base = _severities(s)
    s[stream] = s[stream].sample(frac=1.0, random_state=0).reset_index(drop=True)
    sev = _severities(s)
    for k in kpis:
        assert sev[k] == base[k], (k, sev, base)
    assert PHARMA.extract(s, kpis[0]).tolist() == PHARMA.extract(_streams(), kpis[0]).tolist()


@pytest.mark.parametrize("stream,kpis", [
    ("qc", ("pass_rate", "calibration_offset")),
    ("supply", ("lead_time_days",)),
])
def test_missing_day_gap_is_data_quality(stream, kpis):
    s = _streams()
    s[stream] = s[stream].drop(index=100).reset_index(drop=True)
    sev = _severities(s)
    for k in kpis:
        assert sev[k] == "DATA_QUALITY", (k, sev)


@pytest.mark.parametrize("stream,kpis", [
    ("qc", ("pass_rate", "calibration_offset")),
    ("supply", ("lead_time_days",)),
])
def test_missing_or_nat_date_is_data_quality(stream, kpis):
    s = _streams()
    df = s[stream].copy()
    df.loc[10, "date"] = pd.NaT
    s[stream] = df
    sev = _severities(s)
    for k in kpis:
        assert sev[k] == "DATA_QUALITY", (k, sev)

    s2 = _streams()
    s2[stream] = s2[stream].drop(columns=["date"])
    sev2 = _severities(s2)
    for k in kpis:
        assert sev2[k] == "DATA_QUALITY", (k, sev2)


def test_clinical_partial_load_missing_one_site_row_is_data_quality():
    # Dropping ONE site's row for one day makes that day's total a smaller, valid-looking number.
    s = _streams()
    c = s["clinical"]
    victim = c[(c["site_id"] == 3) & (c["date"] == c["date"].iloc[0] + pd.Timedelta(days=150))].index
    assert len(victim) == 1
    s["clinical"] = c.drop(index=victim).reset_index(drop=True)
    assert _severities(s)["daily_enrollment"] == "DATA_QUALITY"


def test_clinical_whole_day_gap_is_data_quality():
    s = _streams()
    c = s["clinical"]
    gap_day = c["date"].min() + pd.Timedelta(days=90)
    s["clinical"] = c[c["date"] != gap_day].reset_index(drop=True)
    assert _severities(s)["daily_enrollment"] == "DATA_QUALITY"


def test_clinical_row_order_does_not_matter():
    # Clinical is aggregated per day, so a warehouse returning rows in any order is still valid.
    s = _streams()
    base = _severities(s)
    s["clinical"] = s["clinical"].sample(frac=1.0, random_state=1).reset_index(drop=True)
    assert _severities(s) == base


def test_tz_aware_or_string_dates_in_order_still_pass():
    # A source may hand back ISO strings or datetime.date objects; parseable, ordered, complete
    # dates are valid input (normalization, not corruption).
    s = _streams()
    s["qc"] = s["qc"].assign(date=s["qc"]["date"].dt.strftime("%Y-%m-%d"))
    s["supply"] = s["supply"].assign(date=s["supply"]["date"].dt.date)
    sev = _severities(s)
    assert all(v != "DATA_QUALITY" for v in sev.values()), sev


def test_validated_daily_stream_names_the_violation():
    # Pin each guard's own reason (not just "some ValueError"), so one guard can't silently
    # rely on another catching the same input (the NaT case is also a calendar gap).
    from orgpulse.pipeline.nodes import validated_daily_stream

    qc = _streams()["qc"]
    bad = qc.copy()
    bad["date"] = bad["date"].astype(object)
    bad.loc[5, "date"] = "not-a-date"
    with pytest.raises(ValueError, match="unparseable"):
        validated_daily_stream(bad, "pass_rate", "qc")
    with pytest.raises(ValueError, match="more than one row"):
        validated_daily_stream(pd.concat([qc, qc.iloc[[3]]]), "pass_rate", "qc")
    with pytest.raises(ValueError, match="gaps"):
        validated_daily_stream(qc.drop(index=7), "pass_rate", "qc")
    with pytest.raises(ValueError, match="missing required columns"):
        validated_daily_stream(qc.drop(columns=["pass_rate"]), "pass_rate", "qc")
