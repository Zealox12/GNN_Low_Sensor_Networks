from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RESULTS_DIR


VARIANTS = ("D", "F")
WEATHER_MODES = ("era5_oracle", "weather_lstm")
MODEL_ORDER = (
    "dynamic",
    "none",
    "static",
    "persistence_t1",
    "persistence_t24",
    "ridge_ar",
)
NEURAL_MODELS = frozenset(("dynamic", "none", "static"))
DETERMINISTIC_MODELS = frozenset(("persistence_t1", "persistence_t24"))
EXPECTED_VALID_CELLS = 161835
ARTIFACT_NAMES = frozenset(
    ("metrics.json", "run_time.json", "history.csv", "loss_curves.csv")
)
RUN_COLUMNS = (
    "variant",
    "model",
    "graph_tag",
    "weather_mode",
    "seed",
    "strict_filled",
    "metric",
    "horizon",
    "value",
)
EPOCH_COLUMNS = (
    "variant",
    "model",
    "weather_mode",
    "seed",
    "epoch",
    "train_loss",
    "val_loss",
    "seconds",
)
SUMMARY_COLUMNS = (
    "variant",
    "model",
    "weather_mode",
    "strict_filled",
    "metric",
    "horizon",
    "n",
    "mean",
    "sample_sd",
)


@dataclass(frozen=True)
class RunArtifacts:
    variant: str
    model: str
    graph_tag: str
    weather_mode: str
    seed: int | None
    strict_filled: str
    run_dir: Path
    metrics: dict[str, Any] | None
    run_time: dict[str, Any]
    config: dict[str, Any]
    run_log: dict[str, Any]
    history_rows: tuple[dict[str, str], ...]


def _read_json(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8-sig")
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _read_optional_json(path: Path) -> dict[str, Any]:
    return _read_json(path) if path.is_file() else {}


def _read_history(path: Path | None) -> tuple[dict[str, str], ...]:
    if path is None or not path.is_file():
        return ()
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return tuple(dict(row) for row in csv.DictReader(file))


def _supported_root(name: str) -> bool:
    return (
        name.startswith(("dynamic", "none", "static"))
        or name in {"persistence_t1", "persistence_t24", "ridge_ar"}
    )


def _candidate_run_dirs(variant_root: Path) -> list[Path]:
    if not variant_root.is_dir():
        return []
    run_dirs: set[Path] = set()
    for path in variant_root.rglob("*"):
        if path.is_file() and path.name in ARTIFACT_NAMES:
            relative = path.parent.relative_to(variant_root)
            if relative.parts and _supported_root(relative.parts[0]):
                run_dirs.add(path.parent)
    return sorted(run_dirs)


def _classify_run(
    variant_root: Path,
    run_dir: Path,
) -> tuple[str, str, str, str, int | None]:
    parts = run_dir.relative_to(variant_root).parts
    root = parts[0]
    if root in {"persistence_t1", "persistence_t24"}:
        model = root
        graph_tag = "not_applicable"
        weather_mode = "not_applicable"
        strict_filled = next(
            (part for part in parts[1:] if part in {"strict", "filled"}),
            "",
        )
    elif root == "ridge_ar":
        model = "ridge_ar"
        graph_tag = "not_applicable"
        weather_mode = next(
            (part for part in parts[1:] if part in WEATHER_MODES),
            "not_applicable",
        )
        strict_filled = ""
    else:
        model = next(
            label
            for label in ("dynamic", "none", "static")
            if root.startswith(label)
        )
        graph_tag = root
        weather_mode = next(
            (part for part in parts[1:] if part in WEATHER_MODES),
            "unknown",
        )
        strict_filled = ""

    seed = None
    for part in parts:
        match = re.fullmatch(r"seed_(\d+)", part)
        if match:
            seed = int(match.group(1))
            break
    return model, graph_tag, weather_mode, strict_filled, seed


def _first_value(*values: Any) -> Any:
    for value in values:
        if value is not None and value != "":
            return value
    return None


def _optional_float(value: Any, source: str) -> float | str:
    if value is None or value == "":
        return ""
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Expected a numeric value for {source}: {value!r}") from error


def _optional_int(value: Any, source: str) -> int | str:
    numeric = _optional_float(value, source)
    if numeric == "":
        return ""
    return int(numeric)


def _history_path(run_dir: Path) -> Path | None:
    for name in ("history.csv", "loss_curves.csv"):
        path = run_dir / name
        if path.is_file():
            return path
    return None


def _collect_run(
    variant: str,
    variant_root: Path,
    run_dir: Path,
) -> RunArtifacts:
    model, graph_tag, weather_mode, strict_filled, seed = _classify_run(
        variant_root, run_dir
    )
    metrics_path = run_dir / "metrics.json"
    metrics = _read_optional_json(metrics_path) if metrics_path.is_file() else None
    run_time = _read_optional_json(run_dir / "run_time.json")
    config = _read_optional_json(run_dir / "config.json")
    run_log = _read_optional_json(run_dir / "run_log.json")
    history_rows = _read_history(_history_path(run_dir))
    seed_value = _first_value(
        seed,
        run_time.get("seed"),
        config.get("seed"),
        run_log.get("seed"),
        history_rows[0].get("seed") if history_rows else None,
    )
    if seed_value is not None:
        seed = int(seed_value)
    return RunArtifacts(
        variant=variant,
        model=model,
        graph_tag=graph_tag,
        weather_mode=weather_mode,
        seed=seed,
        strict_filled=strict_filled,
        run_dir=run_dir,
        metrics=metrics,
        run_time=run_time,
        config=config,
        run_log=run_log,
        history_rows=history_rows,
    )


def _run_metadata(run: RunArtifacts) -> dict[str, int | float | str]:
    train_seconds = _first_value(
        run.config.get("training_seconds"),
        run.run_time.get("fit_seconds"),
        run.run_time.get("training_seconds"),
        run.run_time.get("seconds"),
    )
    epochs_run = _first_value(
        run.run_time.get("epochs_run"),
        run.config.get("completed_epochs"),
        len(run.history_rows) if run.history_rows else None,
    )
    best_epoch = _first_value(
        run.config.get("best_epoch"),
        run.run_log.get("best_epoch"),
        run.run_time.get("best_epoch"),
    )
    return {
        "train_seconds": _optional_float(train_seconds, "train_seconds"),
        "epochs_run": _optional_int(epochs_run, "epochs_run"),
        "best_epoch": _optional_int(best_epoch, "best_epoch"),
    }


def _run_identity(run: RunArtifacts) -> dict[str, Any]:
    return {
        "variant": run.variant,
        "model": run.model,
        "graph_tag": run.graph_tag,
        "weather_mode": run.weather_mode,
        "seed": run.seed if run.seed is not None else "",
        "strict_filled": run.strict_filled,
    }


def _long_run_rows(run: RunArtifacts) -> list[dict[str, Any]]:
    identity = _run_identity(run)
    rows: list[dict[str, Any]] = []
    if run.metrics is not None:
        for metric, value in run.metrics.items():
            if metric == "per_horizon_mae" and isinstance(value, dict):
                for horizon, horizon_value in value.items():
                    rows.append(
                        {
                            **identity,
                            "metric": metric,
                            "horizon": str(horizon),
                            "value": _optional_float(
                                horizon_value, f"{metric}[{horizon}]"
                            ),
                        }
                    )
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                rows.append(
                    {
                        **identity,
                        "metric": metric,
                        "horizon": "",
                        "value": float(value),
                    }
                )
    for metric, value in _run_metadata(run).items():
        rows.append(
            {
                **identity,
                "metric": metric,
                "horizon": "",
                "value": value,
            }
        )
    return rows


def _long_epoch_rows(run: RunArtifacts) -> list[dict[str, Any]]:
    if run.model not in NEURAL_MODELS:
        return []
    rows: list[dict[str, Any]] = []
    for index, history in enumerate(run.history_rows, start=1):
        epoch = _first_value(history.get("epoch"), index)
        seconds = _first_value(
            history.get("seconds"),
            history.get("epoch_seconds"),
            history.get("duration_seconds"),
        )
        rows.append(
            {
                "variant": run.variant,
                "model": run.model,
                "weather_mode": run.weather_mode,
                "seed": run.seed if run.seed is not None else "",
                "epoch": _optional_int(epoch, f"epoch in {run.run_dir}"),
                "train_loss": _optional_float(
                    history.get("train_loss"), f"train_loss in {run.run_dir}"
                ),
                "val_loss": _optional_float(
                    history.get("val_loss"), f"val_loss in {run.run_dir}"
                ),
                "seconds": _optional_float(seconds, f"epoch seconds in {run.run_dir}"),
            }
        )
    return rows


def _write_csv(
    path: Path,
    columns: tuple[str, ...],
    rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _is_deterministic(row: dict[str, Any]) -> bool:
    return row["model"] in DETERMINISTIC_MODELS or (
        row["model"] == "ridge_ar"
        and row["weather_mode"] == "era5_oracle"
    )


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[float]] = defaultdict(list)
    deterministic: dict[tuple[str, ...], bool] = {}
    for row in rows:
        value = _optional_float(row["value"], f"{row['metric']} in summary")
        key = (
            row["variant"],
            row["model"],
            row["weather_mode"],
            row["strict_filled"],
            row["metric"],
            row["horizon"],
        )
        deterministic[key] = _is_deterministic(row)
        if value != "" and math.isfinite(value):
            grouped[key].append(value)

    summaries: list[dict[str, Any]] = []
    for key in sorted(set(grouped) | set(deterministic)):
        values = grouped[key]
        summaries.append(
            {
                "variant": key[0],
                "model": key[1],
                "weather_mode": key[2],
                "strict_filled": key[3],
                "metric": key[4],
                "horizon": key[5],
                "n": len(values),
                "mean": mean(values) if values else "",
                "sample_sd": (
                    stdev(values)
                    if len(values) > 1 and not deterministic[key]
                    else ""
                ),
            }
        )
    return summaries


def _warn_neural_groups(runs: list[RunArtifacts]) -> None:
    groups: dict[tuple[str, str, str, str], list[RunArtifacts]] = defaultdict(list)
    for run in runs:
        if run.model in NEURAL_MODELS:
            groups[
                (run.variant, run.model, run.graph_tag, run.weather_mode)
            ].append(run)

    for key, group in sorted(groups.items()):
        seeds = {run.seed for run in group if run.seed is not None}
        valid_cells = [
            run.metrics.get("valid_cells")
            for run in group
            if run.metrics is not None and "valid_cells" in run.metrics
        ]
        issues: list[str] = []
        if len(seeds) != 3:
            issues.append(f"n_seeds={len(seeds)} (expected 3)")
        if not valid_cells or any(
            value is None
            or int(value) != EXPECTED_VALID_CELLS
            for value in valid_cells
        ):
            issues.append(
                f"valid_cells={valid_cells or 'missing'} "
                f"(expected {EXPECTED_VALID_CELLS})"
            )
        if issues:
            variant, model, graph_tag, weather_mode = key
            print(
                "WARNING: neural group "
                f"{variant}/{graph_tag}/{weather_mode} ({model}): "
                + "; ".join(issues)
            )


def _summary_lookup(
    summaries: list[dict[str, Any]],
) -> dict[tuple[str, str, str, str, str, str], dict[str, Any]]:
    return {
        (
            row["variant"],
            row["model"],
            row["weather_mode"],
            row["strict_filled"],
            row["metric"],
            row["horizon"],
        ): row
        for row in summaries
    }


def _chart_summary_row(
    lookup: dict[tuple[str, str, str, str, str, str], dict[str, Any]],
    variant: str,
    model: str,
    weather_mode: str,
    metric: str,
    horizon: str = "",
) -> dict[str, Any] | None:
    mode = "not_applicable" if model in DETERMINISTIC_MODELS else weather_mode
    fill = "strict" if model in DETERMINISTIC_MODELS else ""
    return lookup.get((variant, model, mode, fill, metric, horizon))


def _chart_models() -> tuple[str, ...]:
    return MODEL_ORDER


def _plot_masked_mae(
    figures_dir: Path,
    lookup: dict[tuple[str, str, str, str, str, str], dict[str, Any]],
) -> None:
    labels = (
        "Dynamic",
        "None",
        "Static",
        "Persistence t-1\n(strict)",
        "Persistence t-24\n(strict)",
        "Ridge-AR",
    )
    for variant in VARIANTS:
        for weather_mode in WEATHER_MODES:
            values: list[float] = []
            errors: list[float] = []
            positions: list[int] = []
            for index, model in enumerate(_chart_models()):
                row = _chart_summary_row(
                    lookup, variant, model, weather_mode, "masked_mae"
                )
                if row is None or row["mean"] == "":
                    continue
                value = float(row["mean"])
                if not math.isfinite(value):
                    continue
                sd = row["sample_sd"]
                values.append(value)
                errors.append(
                    float(sd)
                    if sd != "" and math.isfinite(float(sd))
                    else 0.0
                )
                positions.append(index)

            figure, axis = plt.subplots(figsize=(10, 5))
            if values:
                axis.bar(
                    positions,
                    values,
                    yerr=errors,
                    capsize=4,
                    color="#4472C4",
                    alpha=0.85,
                )
            else:
                axis.text(
                    0.5,
                    0.5,
                    "No validation metrics available",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
            axis.set_xticks(range(len(labels)))
            axis.set_xticklabels(labels)
            axis.set_ylabel("Masked MAE (ug/m3)")
            axis.set_title(f"{variant} | {weather_mode} | masked MAE")
            axis.grid(axis="y", alpha=0.25)
            figure.tight_layout()
            figure.savefig(
                figures_dir / f"masked_mae_{variant}_{weather_mode}.png",
                dpi=160,
            )
            plt.close(figure)


def _horizon_number(value: str) -> float:
    match = re.search(r"\d+(?:\.\d+)?", str(value))
    if match is None:
        raise ValueError(f"Invalid forecast horizon label: {value!r}")
    return float(match.group(0))


def _plot_per_horizon(
    figures_dir: Path,
    summaries: list[dict[str, Any]],
) -> None:
    for variant in VARIANTS:
        for weather_mode in WEATHER_MODES:
            figure, axis = plt.subplots(figsize=(10, 6))
            plotted = False
            labels = (
                "Dynamic",
                "None",
                "Static",
                "Persistence t-1 (strict)",
                "Persistence t-24 (strict)",
                "Ridge-AR",
            )
            for model, label in zip(_chart_models(), labels):
                rows: list[dict[str, Any]] = []
                for summary in summaries:
                    if (
                        summary["variant"] == variant
                        and summary["model"] == model
                        and summary["metric"] == "per_horizon_mae"
                    ):
                        expected_mode = (
                            "not_applicable"
                            if model in DETERMINISTIC_MODELS
                            else weather_mode
                        )
                        expected_fill = (
                            "strict" if model in DETERMINISTIC_MODELS else ""
                        )
                        if (
                            summary["weather_mode"] == expected_mode
                            and summary["strict_filled"] == expected_fill
                            and summary["mean"] != ""
                        ):
                            rows.append(summary)
                rows.sort(key=lambda row: _horizon_number(row["horizon"]))
                if not rows:
                    continue
                x_values = [_horizon_number(row["horizon"]) for row in rows]
                y_values = [float(row["mean"]) for row in rows]
                axis.plot(x_values, y_values, marker="o", label=label)
                sd_values = [
                    float(row["sample_sd"])
                    if row["sample_sd"] != ""
                    else float("nan")
                    for row in rows
                ]
                if any(math.isfinite(value) for value in sd_values):
                    lower = [
                        value - sd if math.isfinite(sd) else float("nan")
                        for value, sd in zip(y_values, sd_values)
                    ]
                    upper = [
                        value + sd if math.isfinite(sd) else float("nan")
                        for value, sd in zip(y_values, sd_values)
                    ]
                    axis.fill_between(x_values, lower, upper, alpha=0.12)
                plotted = True
            if not plotted:
                axis.text(
                    0.5,
                    0.5,
                    "No per-horizon metrics available",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
            axis.set_xlabel("Forecast horizon (hours)")
            axis.set_ylabel("MAE (ug/m3)")
            axis.set_title(f"{variant} | {weather_mode} | per-horizon MAE")
            axis.grid(True, alpha=0.25)
            if plotted:
                axis.legend()
            figure.tight_layout()
            figure.savefig(
                figures_dir / f"per_horizon_mae_{variant}_{weather_mode}.png",
                dpi=160,
            )
            plt.close(figure)


def _plot_loss_curves(
    figures_dir: Path,
    epoch_rows: list[dict[str, Any]],
) -> None:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in epoch_rows:
        groups[
            (row["variant"], row["model"], row["weather_mode"])
        ].append(row)

    for (variant, model, weather_mode), rows in sorted(groups.items()):
        figure, axis = plt.subplots(figsize=(9, 5))
        seeds = sorted({str(row["seed"]) for row in rows})
        for color_index, seed in enumerate(seeds):
            seed_rows = [
                row for row in rows if str(row["seed"]) == seed
            ]
            seed_rows.sort(key=lambda row: int(row["epoch"]))
            epochs = [int(row["epoch"]) for row in seed_rows]
            color = f"C{color_index % 10}"
            for key, label, style in (
                ("train_loss", "train", "--"),
                ("val_loss", "validation", "-"),
            ):
                values = [
                    float(row[key]) if row[key] != "" else float("nan")
                    for row in seed_rows
                ]
                axis.plot(
                    epochs,
                    values,
                    linestyle=style,
                    color=color,
                    label=f"seed {seed} {label}",
                )
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Loss")
        axis.set_title(f"{variant} | {model} | {weather_mode} loss")
        axis.grid(True, alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(
            figures_dir / f"loss_{variant}_{model}_{weather_mode}.png",
            dpi=160,
        )
        plt.close(figure)


def main() -> None:
    output_dir = RESULTS_DIR / "consolidated"
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    runs: list[RunArtifacts] = []
    for variant in VARIANTS:
        variant_root = RESULTS_DIR / "phase3" / variant
        for run_dir in _candidate_run_dirs(variant_root):
            runs.append(_collect_run(variant, variant_root, run_dir))

    all_run_rows = [
        row for run in runs for row in _long_run_rows(run)
    ]
    all_epoch_rows = [
        row for run in runs for row in _long_epoch_rows(run)
    ]
    summaries = _summarize(all_run_rows)

    _write_csv(output_dir / "all_runs_long.csv", RUN_COLUMNS, all_run_rows)
    _write_csv(
        output_dir / "all_epochs_long.csv",
        EPOCH_COLUMNS,
        all_epoch_rows,
    )
    _write_csv(
        output_dir / "summary_mean_sd.csv",
        SUMMARY_COLUMNS,
        summaries,
    )
    _warn_neural_groups(runs)

    summary_lookup = _summary_lookup(summaries)
    _plot_masked_mae(figures_dir, summary_lookup)
    _plot_per_horizon(figures_dir, summaries)
    _plot_loss_curves(figures_dir, all_epoch_rows)
    print(
        f"Consolidated {len(runs)} run folders, "
        f"{len(all_run_rows)} metric rows, and "
        f"{len(all_epoch_rows)} epoch rows into {output_dir}"
    )


if __name__ == "__main__":
    main()
