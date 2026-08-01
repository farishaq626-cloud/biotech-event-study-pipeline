"""Generate demonstration figures and tables from audited aggregate outputs."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MULTIVERSE_DIRECTORY = PROJECT_ROOT / "outputs/multiverse"
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs/demo"
CORRECT_COLOUR = "#0072B2"
NAIVE_COLOUR = "#D55E00"
NEUTRAL_COLOUR = "#666666"


def main() -> int:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(MULTIVERSE_DIRECTORY / "multiverse_summary.csv")
    specifications = pd.read_csv(MULTIVERSE_DIRECTORY / "specification_manifest.csv")
    diagnostics = pd.read_csv(MULTIVERSE_DIRECTORY / "dimension_diagnostics.csv")
    audit = json.loads(
        (MULTIVERSE_DIRECTORY / "integrity_audit.json").read_text(encoding="utf-8")
    )
    _validate_inputs(summary, specifications, diagnostics, audit)
    merged = summary.merge(
        specifications, on="specification_id", validate="many_to_one"
    )
    _set_plot_style()
    _figure_specification_curve(merged)
    _figure_timing_attenuation(merged)
    _figure_sign_recovery_heatmap(merged)
    _write_design_table()
    _write_primary_diagnostics_table(diagnostics)
    _write_integrity_table(audit)
    _write_captions()
    _write_output_manifest(audit)
    print(
        json.dumps(
            {
                "status": "PASS",
                "figures": 3,
                "figure_formats": ["png", "pdf", "svg"],
                "tables": 3,
                "source_estimates": audit["estimates_observed"],
                "clinical_event_returns_accessed": 0,
            },
            indent=2,
        )
    )
    return 0


def _validate_inputs(
    summary: pd.DataFrame,
    specifications: pd.DataFrame,
    diagnostics: pd.DataFrame,
    audit: dict[str, object],
) -> None:
    if audit.get("status") != "PASS":
        raise ValueError("demo outputs require a passing multiverse audit")
    if len(summary) != audit["summaries_observed"]:
        raise ValueError("summary row count does not match the integrity audit")
    if len(specifications) != audit["specifications"]:
        raise ValueError("specification count does not match the integrity audit")
    if specifications["specification_id"].duplicated().any():
        raise ValueError("specification manifest contains duplicate identifiers")
    if len(diagnostics) != audit["diagnostic_groups"]:
        raise ValueError("diagnostic row count does not match the integrity audit")


def _set_plot_style() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.8,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def _figure_specification_curve(merged: pd.DataFrame) -> None:
    central = merged[
        np.isclose(merged["injected_effect"], 0.05)
        & np.isclose(merged["idiosyncratic_sd"], 0.025)
    ].copy()
    if len(central) != 24:
        raise ValueError("central specification curve must contain 24 rows")
    central = central.sort_values("mean_estimate").reset_index(drop=True)
    figure, axis = plt.subplots(figsize=(11.0, 5.8))
    for index, row in central.iterrows():
        colour = (
            CORRECT_COLOUR
            if row["timing_rule"] == "exchange_session_aware"
            else NAIVE_COLOUR
        )
        marker = "o" if row["expected_return_model"] == "fama_french_3_factor" else "s"
        axis.errorbar(
            index,
            row["mean_estimate"],
            yerr=np.array(
                [
                    [row["mean_estimate"] - row["estimate_q025"]],
                    [row["estimate_q975"] - row["mean_estimate"]],
                ]
            ),
            fmt=marker,
            color=colour,
            ecolor=colour,
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=0.5,
            elinewidth=1.0,
            capsize=2,
            zorder=3,
        )
    axis.axhline(0.05, color=NEUTRAL_COLOUR, linestyle="--", linewidth=1.2)
    axis.text(
        23.35,
        0.052,
        "Injected truth: 5%",
        ha="right",
        va="bottom",
        color=NEUTRAL_COLOUR,
    )
    axis.axhline(0.0, color="#999999", linewidth=0.7)
    axis.set_xticks(np.arange(len(central)))
    axis.set_xticklabels(central["specification_id"], rotation=90)
    axis.set_xlabel("Specification, ordered by mean estimated CAR")
    axis.set_ylabel("Estimated cumulative abnormal return")
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.grid(axis="y")
    axis.set_title(
        "Specification choices alter recovery of a known 5% event effect\n"
        "Points are means; bars are 2.5th–97.5th simulation percentiles"
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=CORRECT_COLOUR,
            markeredgecolor="white",
            label="Exchange-session-aware timing",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=NAIVE_COLOUR,
            markeredgecolor="white",
            label="Naive same-calendar timing",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color=NEUTRAL_COLOUR,
            linestyle="none",
            label="Three-factor model",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color=NEUTRAL_COLOUR,
            linestyle="none",
            label="Market-adjusted model",
        ),
    ]
    axis.legend(handles=legend_handles, loc="lower right", frameon=False, ncol=2)
    figure.tight_layout()
    _save_figure(figure, "figure1_specification_curve")


def _figure_timing_attenuation(merged: pd.DataFrame) -> None:
    selected = merged[
        np.isclose(merged["idiosyncratic_sd"], 0.025)
        & (merged["estimation_window"] == "[-250, -30]")
        & (merged["expected_return_model"] == "fama_french_3_factor")
    ].copy()
    windows = ("[0, 0]", "[0, 1]", "[-1, 1]")
    figure, axes = plt.subplots(1, 3, figsize=(11.0, 3.8), sharex=True, sharey=True)
    for axis, window in zip(axes, windows, strict=True):
        panel = selected[selected["event_window"] == window]
        for timing, colour, label in (
            ("exchange_session_aware", CORRECT_COLOUR, "Exchange-aware"),
            ("naive_same_calendar_session", NAIVE_COLOUR, "Naive timing"),
        ):
            line = panel[panel["timing_rule"] == timing].sort_values("injected_effect")
            axis.plot(
                line["injected_effect"],
                line["mean_estimate"],
                color=colour,
                marker="o",
                markersize=4,
                linewidth=1.6,
                label=label,
            )
        limits = (-0.115, 0.115)
        axis.plot(limits, limits, color=NEUTRAL_COLOUR, linestyle="--", linewidth=1)
        axis.axhline(0, color="#999999", linewidth=0.6)
        axis.axvline(0, color="#999999", linewidth=0.6)
        axis.set_xlim(limits)
        axis.set_ylim(limits)
        axis.set_title(f"Event window {window}")
        axis.set_xlabel("Injected effect")
        axis.xaxis.set_major_formatter(PercentFormatter(1.0))
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.grid(alpha=0.55)
    axes[0].set_ylabel("Mean estimated CAR")
    axes[0].legend(frameon=False, loc="upper left")
    figure.suptitle(
        "Timing errors attenuate one-day effects but may be hidden by wider windows",
        y=1.02,
    )
    figure.tight_layout()
    _save_figure(figure, "figure2_timing_attenuation")


def _figure_sign_recovery_heatmap(merged: pd.DataFrame) -> None:
    selected = merged[
        (merged["timing_rule"] == "exchange_session_aware")
        & (merged["expected_return_model"] == "fama_french_3_factor")
        & ~np.isclose(merged["injected_effect"], 0.0)
    ].copy()
    grouped = selected.groupby(
        ["event_window", "injected_effect", "idiosyncratic_sd"], as_index=False
    )["sign_recovery_rate"].mean()
    effects = sorted(grouped["injected_effect"].unique())
    volatilities = sorted(grouped["idiosyncratic_sd"].unique())
    windows = ("[0, 0]", "[0, 1]", "[-1, 1]")
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 4.7), sharey=True)
    image = None
    for axis, window in zip(axes, windows, strict=True):
        panel = grouped[grouped["event_window"] == window]
        matrix = np.array(
            [
                [
                    panel[
                        np.isclose(panel["injected_effect"], effect)
                        & np.isclose(panel["idiosyncratic_sd"], volatility)
                    ]["sign_recovery_rate"].iloc[0]
                    for volatility in volatilities
                ]
                for effect in effects
            ]
        )
        image = axis.imshow(matrix, vmin=0.5, vmax=1.0, cmap="cividis", aspect="auto")
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                value = matrix[row_index, column_index]
                axis.text(
                    column_index,
                    row_index,
                    f"{value:.0%}",
                    ha="center",
                    va="center",
                    color="white" if value < 0.72 else "black",
                    fontsize=8,
                )
        axis.set_xticks(range(len(volatilities)))
        axis.set_xticklabels([f"{value:.1%}" for value in volatilities])
        axis.set_yticks(range(len(effects)))
        axis.set_yticklabels([f"{value:+.0%}" for value in effects])
        axis.set_xlabel("Daily idiosyncratic volatility")
        axis.set_title(f"Event window {window}")
    axes[0].set_ylabel("Injected event effect")
    if image is None:
        raise RuntimeError("heatmap was not generated")
    colour_bar = figure.colorbar(image, ax=axes, fraction=0.025, pad=0.03)
    colour_bar.set_label("Sign recovery rate")
    colour_bar.ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    figure.suptitle(
        "Sign recovery declines as effects weaken, volatility rises, or windows widen",
        y=1.01,
    )
    figure.subplots_adjust(left=0.08, right=0.91, bottom=0.14, top=0.85, wspace=0.12)
    _save_figure(figure, "figure3_sign_recovery_heatmap")


def _write_design_table() -> None:
    rows = [
        {"dimension": "Event window", "levels": "[0,0]; [0,+1]; [-1,+1]", "count": 3},
        {
            "dimension": "Estimation window",
            "levels": "[-250,-30]; [-180,-20]",
            "count": 2,
        },
        {
            "dimension": "Expected-return model",
            "levels": "Market-adjusted; FF3",
            "count": 2,
        },
        {
            "dimension": "Timing rule",
            "levels": "Exchange-aware; naive same-calendar",
            "count": 2,
        },
        {
            "dimension": "Injected effect",
            "levels": "-10%, -5%, -2%, 0%, 2%, 5%, 10%",
            "count": 7,
        },
        {
            "dimension": "Idiosyncratic volatility",
            "levels": "1.5%; 2.5%; 4.0% daily",
            "count": 3,
        },
        {
            "dimension": "Replicates",
            "levels": "Per effect/volatility scenario",
            "count": 100,
        },
    ]
    _write_csv_and_markdown("table1_simulation_design", rows)


def _write_primary_diagnostics_table(diagnostics: pd.DataFrame) -> None:
    rows: list[dict[str, object]] = []
    for _, row in diagnostics.iterrows():
        rows.append(
            {
                "timing_rule": row["timing_rule"].replace("_", " "),
                "event_window": row["event_window"],
                "model": row["expected_return_model"].replace("_", " "),
                "mean_absolute_bias_pp": round(row["mean_absolute_bias"] * 100, 3),
                "mean_rmse_pp": round(row["mean_root_mean_squared_error"] * 100, 3),
                "mean_sign_recovery_percent": round(
                    row["mean_sign_recovery_rate"] * 100, 1
                ),
            }
        )
    _write_csv_and_markdown("table2_primary_diagnostics", rows)


def _write_integrity_table(audit: dict[str, object]) -> None:
    checks = audit["checks"]
    rows = [
        {"integrity_check": key.replace("_", " "), "passed": value}
        for key, value in checks.items()
    ]
    rows.extend(
        [
            {
                "integrity_check": "expected and observed estimate rows",
                "passed": (
                    f"{audit['estimates_observed']} / {audit['estimates_expected']}"
                ),
            },
            {
                "integrity_check": "duplicate estimate keys",
                "passed": audit["duplicate_estimate_keys"],
            },
            {
                "integrity_check": "clinical event returns accessed",
                "passed": audit["clinical_event_returns_accessed"],
            },
        ]
    )
    _write_csv_and_markdown("table3_integrity_audit", rows)


def _write_captions() -> None:
    content = """# Figure captions

## Figure 1

Specification curve for a known 5% single-session event effect under 2.5%
daily idiosyncratic volatility. Points show mean cumulative abnormal return
across 100 paired simulations; bars show the 2.5th and 97.5th percentiles of the
simulation distribution. Specifications are ordered by their mean estimates.
Orange points use a deliberately naive same-calendar timing rule; blue points
use exchange-session-aware timing. No observed clinical-event return is shown.

## Figure 2

Mean estimated cumulative abnormal return against injected effect for the
three-factor model, 2.5% daily idiosyncratic volatility, and estimation window
[-250,-30]. The diagonal is perfect recovery. Naive timing assigns an
after-close disclosure to the preceding session and therefore attenuates the
[0,0] estimate. Wider windows can include the true next-session effect despite
the incorrect event label, partially concealing the timing error.

## Figure 3

Sign recovery under exchange-session-aware three-factor specifications,
averaged across the two estimation windows. Each cell reports the proportion of
100 paired simulations in which the estimated cumulative abnormal return has
the same sign as the known injected effect. Recovery declines for smaller
effects, higher idiosyncratic volatility, and wider event windows.
"""
    (OUTPUT_DIRECTORY / "FIGURE_CAPTIONS.md").write_text(content, encoding="utf-8")


def _save_figure(figure: plt.Figure, stem: str) -> None:
    figure.savefig(OUTPUT_DIRECTORY / f"{stem}.png", dpi=300, bbox_inches="tight")
    figure.savefig(
        OUTPUT_DIRECTORY / f"{stem}.pdf",
        bbox_inches="tight",
        metadata={"Creator": "biotech-event-study", "CreationDate": None},
    )
    figure.savefig(
        OUTPUT_DIRECTORY / f"{stem}.svg",
        bbox_inches="tight",
        metadata={"Creator": "biotech-event-study", "Date": None},
    )
    plt.close(figure)


def _write_csv_and_markdown(stem: str, rows: list[dict[str, object]]) -> None:
    csv_path = OUTPUT_DIRECTORY / f"{stem}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    markdown = _markdown_table(rows)
    (OUTPUT_DIRECTORY / f"{stem}.md").write_text(markdown, encoding="utf-8")


def _markdown_table(rows: list[dict[str, object]]) -> str:
    headers = list(rows[0])
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        values = [str(row[header]).replace("|", "\\|") for header in headers]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def _write_output_manifest(audit: dict[str, object]) -> None:
    input_paths = [
        MULTIVERSE_DIRECTORY / "specification_manifest.csv",
        MULTIVERSE_DIRECTORY / "multiverse_summary.csv",
        MULTIVERSE_DIRECTORY / "dimension_diagnostics.csv",
        MULTIVERSE_DIRECTORY / "integrity_audit.json",
        PROJECT_ROOT / "data/provenance/fama_french_3_daily.json",
    ]
    outputs = sorted(
        path
        for path in OUTPUT_DIRECTORY.iterdir()
        if path.name != "output_manifest.json"
    )
    manifest = {
        "schema_version": "1.0.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "source_integrity_status": audit["status"],
        "specification_manifest_sha256": audit["specification_manifest_sha256"],
        "factor_snapshot_sha256": audit["factor_snapshot_sha256"],
        "clinical_event_returns_accessed": 0,
        "software": {
            "python": platform.python_version(),
            "matplotlib": matplotlib.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "inputs": [_file_record(path) for path in input_paths],
        "outputs": [_file_record(path) for path in outputs],
    }
    (OUTPUT_DIRECTORY / "output_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _file_record(path: Path) -> dict[str, object]:
    payload = path.read_bytes()
    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


if __name__ == "__main__":
    raise SystemExit(main())
