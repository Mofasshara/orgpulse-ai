from __future__ import annotations

from datetime import date
from pathlib import Path

import typer

from orgpulse.config import make_rng
from orgpulse.generators.clinical import generate_clinical
from orgpulse.generators.qc import generate_qc
from orgpulse.generators.supply import generate_supply

app = typer.Typer(help="OrgPulse AI — PharmaOps CLI")


@app.callback()
def main_callback():
    """OrgPulse AI — PharmaOps CLI"""
    pass


def write_streams(out: Path, days: int, seed: int) -> dict[str, Path]:
    if days < 1:
        raise ValueError("days must be >= 1")
    out.mkdir(parents=True, exist_ok=True)
    start = date(2026, 1, 1)
    frames = {
        "clinical": generate_clinical(start, days, make_rng(seed)),
        "qc": generate_qc(start, days, make_rng(seed + 1)),
        "supply": generate_supply(start, days, make_rng(seed + 2)),
    }
    paths: dict[str, Path] = {}
    for name, df in frames.items():
        p = out / f"{name}.csv"
        df.to_csv(p, index=False)
        paths[name] = p
    return paths


@app.command()
def generate(
    days: int = typer.Option(365, min=1, help="Number of days to generate"),
    seed: int = typer.Option(42, help="Random seed"),
    out: str = typer.Option("data", help="Output directory"),
) -> None:
    """Generate synthetic data for all three pharma-ops streams."""
    paths = write_streams(out=Path(out), days=days, seed=seed)
    for name, p in paths.items():
        typer.echo(f"wrote {name}: {p}")


SOURCES = ("generated", "snowflake")


def _default_snowflake_loader():
    """Build the zero-arg Snowflake loader from env config. Raises ValueError if not configured
    (a missing account is an OPERATOR configuration error, not data: nothing is written)."""
    from orgpulse.sources.snowflake import SnowflakeSourceConfig, load_pharma_streams

    cfg = SnowflakeSourceConfig.from_env()
    return lambda: load_pharma_streams(cfg)


def write_run(out: Path, days: int, seed: int, offline: bool, source: str = "generated", loader=None):
    """Acquire the three streams, run the analysis DAG, and write findings.json + report.md.

    ``source="generated"`` (default): deterministic synthetic streams from ``days``/``seed``.
    ``source="snowflake"``: streams come from ``loader()`` -> (streams, lineage). The streams go
    through exactly the same pipeline and validators; the loader's lineage block (snapshot,
    tables, query ids, errors) is recorded in the audit run entry, and seed/days are recorded as
    None because they did not determine the data.

    Returns the Findings object. Offline (keyless) by default.
    """
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")
    if days < 1:
        raise ValueError("days must be >= 1")
    import hashlib
    import json
    from dataclasses import asdict

    # Lazy import so `orgpulse generate` doesn't pull in Prophet/LangGraph.
    from orgpulse.governance.audit import HashChainedAuditLog
    from orgpulse.pipeline.graph import render_report, run_pipeline

    out.mkdir(parents=True, exist_ok=True)
    start = date(2026, 1, 1)
    source_lineage = None
    if source == "generated":
        streams = {
            "clinical": generate_clinical(start, days, make_rng(seed)),
            "qc": generate_qc(start, days, make_rng(seed + 1)),
            "supply": generate_supply(start, days, make_rng(seed + 2)),
        }
    else:
        if loader is None:
            raise ValueError("source='snowflake' requires a loader")
        streams, source_lineage = loader()
    findings = run_pipeline(streams, offline=offline)

    findings_json = json.dumps(findings.to_json_dict(), indent=2, allow_nan=False)
    report_text = render_report(findings)
    (out / "findings.json").write_text(findings_json)
    (out / "report.md").write_text(report_text)

    # EU AI Act Article 12: hash-chained, reconstructable audit log. We record the real input
    # LINEAGE (seed + generation params + a hash of the actual input frames), the OUTPUT
    # integrity hashes (findings + report), and the model, so a decision is genuinely
    # reproducible — not merely an output hash mislabeled as "input data".
    model = "offline-stub" if offline else "claude-sonnet-5"
    findings_hash = hashlib.sha256(findings_json.encode("utf-8")).hexdigest()
    report_hash = hashlib.sha256(report_text.encode("utf-8")).hexdigest()
    try:
        # Fixed stream order; a stream the source failed to deliver contributes nothing (which
        # streams were present is recorded in the source lineage block).
        input_data_hash = hashlib.sha256(
            "".join(streams[k].to_csv(index=False) for k in ("clinical", "qc", "supply") if k in streams).encode("utf-8")
        ).hexdigest()
    except (ValueError, TypeError, OverflowError, UnicodeError) as exc:
        raise ValueError(f"generated input data cannot be hashed for lineage (corrupt/out-of-range values): {exc}") from exc
    # The output dir represents exactly THIS run: clear any prior audit log so re-running into
    # the same (default runs/latest) dir doesn't append to a stale chain that would no longer
    # bind to the freshly-overwritten findings.json (breaking verify_run).
    (out / "audit.jsonl").unlink(missing_ok=True)
    audit = HashChainedAuditLog(out / "audit.jsonl")
    run_payload = {
        "overall_severity": findings.overall_severity, "alert": findings.alert,
        "generated_at": findings.generated_at, "model": model, "offline": offline,
        "findings_hash": findings_hash, "report_hash": report_hash,
        "input_data_hash": input_data_hash, "seed": seed, "days": days,
    }
    if source != "generated":
        # The generated-path payload is left byte-for-byte as before; only an external source
        # adds its lineage block, and seed/days are None because they did not produce the data.
        run_payload.update({"seed": None, "days": None, "source": source_lineage})
    audit.append("run", run_payload, trace_id=findings.run_id, timestamp=findings.generated_at)
    for i, rec in enumerate(findings.recommendations):
        audit.append(
            "recommendation",
            {**asdict(rec), "model": model, "findings_hash": findings_hash},
            trace_id=f"{findings.run_id}:{rec.kpi}:{i}", timestamp=findings.generated_at,
        )
    return findings


@app.command()
def run(
    days: int = typer.Option(260, min=1, help="Days of data to generate and analyze"),
    seed: int = typer.Option(42, help="Random seed"),
    offline: bool = typer.Option(
        True, "--offline/--online",
        help="Offline deterministic LLM stub (keyless, default) vs Claude via API key",
    ),
    out: str = typer.Option(None, help="Output directory (default: runs/latest, or runs/snowflake-latest for --source snowflake)"),
    source: str = typer.Option("generated", help="Data source: 'generated' (keyless default) or 'snowflake' (opt-in)"),
) -> None:
    """Run the analysis DAG end-to-end and write findings.json + report.md."""
    if source not in SOURCES:
        raise typer.BadParameter(f"must be one of {SOURCES}", param_hint="--source")
    loader = None
    if source == "snowflake":
        try:
            loader = _default_snowflake_loader()
        except ValueError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from None
    # Snowflake runs never overwrite the committed, dashboard-served runs/latest by default.
    out = out or ("runs/snowflake-latest" if source == "snowflake" else "runs/latest")
    findings = write_run(out=Path(out), days=days, seed=seed, offline=offline, source=source, loader=loader)
    typer.echo(f"overall severity: {findings.overall_severity}   alert: {findings.alert}")
    typer.echo(f"wrote {out}/findings.json and {out}/report.md")
    if source == "snowflake":
        from orgpulse.governance.audit import HashChainedAuditLog

        errors = HashChainedAuditLog(Path(out) / "audit.jsonl").entries()[0].payload["source"]["errors"]
        if errors:
            # The governed DATA_QUALITY record IS written; a non-zero exit lets a scheduler alert.
            for k, v in errors.items():
                typer.echo(f"source error [{k}]: {v}", err=True)
            raise typer.Exit(code=2)


@app.command("snowflake-load")
def snowflake_load(
    days: int = typer.Option(260, min=1, help="Days of data to generate and load (match `run --days`)"),
    seed: int = typer.Option(42, help="Random seed (match `run --seed`)"),
    scenario: str = typer.Option("clean", help="clean | duplicate-qc-load | drop-site-row | negative-enrollment | missing-supply-table"),
) -> None:
    """Load the generated pharma streams into Snowflake (opt-in; needs ORGPULSE_SF_ACCOUNT).
    Non-clean scenarios inject a realistic warehouse failure to demonstrate fail-safe behaviour."""
    from orgpulse.domains.pharma import PHARMA
    from orgpulse.sources.snowflake import SCENARIOS, SnowflakeSourceConfig, apply_scenario, write_pharma_tables

    if scenario not in SCENARIOS:
        raise typer.BadParameter(f"must be one of {SCENARIOS}", param_hint="--scenario")
    try:
        cfg = SnowflakeSourceConfig.from_env()
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    streams = apply_scenario(PHARMA.generate(date(2026, 1, 1), days, seed), scenario)
    written = write_pharma_tables(cfg, streams)
    for name, n in written.items():
        typer.echo(f"loaded {name}: {n} rows -> {cfg.database}.{cfg.schema}")
    typer.echo(f"scenario: {scenario}")


@app.command()
def tick(
    tick_number: int = typer.Option(0, help="Which scheduled tick (0 bootstraps the baseline memory)"),
    seed: int = typer.Option(42, help="Random seed"),
    offline: bool = typer.Option(
        True, "--offline/--online", help="Offline deterministic LLM stub (keyless) vs Claude"
    ),
    memory: str = typer.Option("runs/baseline_memory.json", help="Baseline memory file (cross-run state)"),
    out: str = typer.Option("runs", help="Run-history root"),
) -> None:
    """One autonomous tick: detect the current period vs the REMEMBERED baseline, write a
    timestamped run (+ runs/latest), and update the baseline memory. This is what Hermes
    invokes on a cron."""
    from orgpulse.agent.baseline_memory import BaselineMemory
    from orgpulse.agent.tick import run_tick

    bootstrap = not Path(memory).exists()
    findings = run_tick(BaselineMemory(Path(memory)), tick_number, seed=seed, offline=offline, out_root=Path(out))
    mode = "bootstrapped baseline memory" if bootstrap else "used remembered baselines"
    typer.echo(f"tick {tick_number}: severity {findings.overall_severity}   alert: {findings.alert}   ({mode})")
    typer.echo(f"wrote {out}/latest/ (findings.json, report.md, audit.jsonl); memory: {memory}")


if __name__ == "__main__":
    app()
