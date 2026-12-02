from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def invert_target(
    z_pred: np.ndarray,
    mean: float,
    std: float,
    target_transform: str,
) -> np.ndarray:
    u = np.asarray(z_pred) * std + mean
    if target_transform == "log1p_zscore":
        return np.expm1(u)
    if target_transform == "zscore":
        return u
    raise ValueError(f"Unknown target_transform: {target_transform}")


def apply_eval_masks(
    m_target: np.ndarray,
    eval_node_mask: np.ndarray | None,
) -> np.ndarray:
    mask = np.asarray(m_target).astype(bool)
    if eval_node_mask is not None:
        node_mask = np.asarray(eval_node_mask, dtype=bool)
        if mask.ndim != 3 or node_mask.shape != (mask.shape[2],):
            raise ValueError("eval_node_mask must match the target station dimension")
        mask = mask & node_mask[None, None, :]
    return mask


def get_horizon_indices(T_out: int, step_hours: int) -> dict[str, int]:
    if step_hours < 1:
        raise ValueError("step_hours must be positive")
    return {
        f"{h}h": (h // step_hours) - 1
        for h in (1, 3, 6, 12, 24)
        if h % step_hours == 0 and (h // step_hours) - 1 < T_out
    }


def masked_validation_metrics(
    target: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
    step_hours: int = 1,
) -> dict[str, Any]:
    target_values = np.asarray(target, dtype=np.float64)
    prediction_values = np.asarray(prediction, dtype=np.float64)
    valid_values = apply_eval_masks(valid, None)
    if target_values.shape != prediction_values.shape or (
        target_values.shape != valid_values.shape
    ):
        raise ValueError(
            "target, prediction, and valid mask must have the same shape; "
            f"got target={target_values.shape}, "
            f"prediction={prediction_values.shape}, mask={valid_values.shape}"
        )
    if target_values.ndim != 3:
        raise ValueError("validation metrics require matching (B,T,N) arrays")
    selected = valid_values & np.isfinite(target_values)
    if np.any(selected & ~np.isfinite(prediction_values)):
        raise ValueError("non-finite prediction found for a valid target")
    y = target_values[selected]
    pred = prediction_values[selected]
    errors = pred - y
    count = int(y.size)
    mae = float(np.abs(errors).mean()) if count else float("nan")
    rmse = float(np.sqrt(np.square(errors).mean())) if count else float("nan")
    mean_y = float(y.mean()) if count else float("nan")
    overall_r2 = (
        float(1.0 - np.square(errors).sum() / np.square(y - mean_y).sum())
        if count and np.square(y - mean_y).sum() > 0
        else float("nan")
    )
    ioa_denominator = (
        np.square(np.abs(pred - mean_y) + np.abs(y - mean_y)).sum()
        if count
        else 0.0
    )
    ioa = (
        float(1.0 - np.square(errors).sum() / ioa_denominator)
        if ioa_denominator > 0
        else float("nan")
    )
    smape = (
        float(
            np.mean(
                2.0
                * np.abs(errors)
                / (np.abs(y) + np.abs(pred) + np.finfo(np.float64).eps)
            )
            * 100.0
        )
        if count
        else float("nan")
    )

    def selected_mae(
        prediction_subset: np.ndarray,
        target_subset: np.ndarray,
        selection: np.ndarray,
    ) -> float:
        values = np.abs(
            prediction_subset[selection] - target_subset[selection]
        )
        return float(values.mean()) if values.size else float("nan")

    gt35 = selected & (target_values > 35.0)
    p90 = float(np.percentile(y, 90)) if count else float("nan")
    gtp90 = selected & (target_values > p90) if count else np.zeros_like(selected)

    spatial_r2: list[float] = []
    for batch_index in range(target_values.shape[0]):
        for horizon_index in range(target_values.shape[1]):
            group_mask = selected[batch_index, horizon_index]
            group_y = target_values[batch_index, horizon_index, group_mask]
            group_pred = prediction_values[batch_index, horizon_index, group_mask]
            if group_y.size < 2:
                continue
            denominator = np.square(group_y - group_y.mean()).sum()
            if denominator > 0:
                spatial_r2.append(
                    float(
                        1.0
                        - np.square(group_pred - group_y).sum() / denominator
                    )
                )

    temporal_r2: list[float] = []
    for horizon_index in range(target_values.shape[1]):
        for station_index in range(target_values.shape[2]):
            group_mask = selected[:, horizon_index, station_index]
            group_y = target_values[group_mask, horizon_index, station_index]
            group_pred = prediction_values[
                group_mask, horizon_index, station_index
            ]
            if group_y.size < 2:
                continue
            denominator = np.square(group_y - group_y.mean()).sum()
            if denominator > 0:
                temporal_r2.append(
                    float(
                        1.0
                        - np.square(group_pred - group_y).sum() / denominator
                    )
                )

    per_horizon_mae = {
        horizon: selected_mae(
            prediction_values[:, index, :],
            target_values[:, index, :],
            selected[:, index, :],
        )
        for horizon, index in get_horizon_indices(
            target_values.shape[1], step_hours
        ).items()
    }
    return {
        "masked_mae": mae,
        "masked_rmse": rmse,
        "nmae": float(mae / mean_y) if count and mean_y != 0 else float("nan"),
        "smape": smape,
        "ioa": ioa,
        "overall_r2": overall_r2,
        "spatial_median_r2": (
            float(np.median(spatial_r2)) if spatial_r2 else float("nan")
        ),
        "temporal_median_r2": (
            float(np.median(temporal_r2)) if temporal_r2 else float("nan")
        ),
        "mae_gt35": selected_mae(prediction_values, target_values, gt35),
        "mae_gtp90": selected_mae(prediction_values, target_values, gtp90),
        "per_horizon_mae": per_horizon_mae,
        "valid_cells": count,
    }


def metric_values(
    target: np.ndarray, prediction: np.ndarray, valid: np.ndarray
) -> dict[str, float | int]:
    target_values = np.asarray(target, dtype=np.float64).reshape(-1)
    prediction_values = np.asarray(prediction, dtype=np.float64).reshape(-1)
    valid_values = np.asarray(valid, dtype=bool).reshape(-1)
    if not (
        target_values.shape == prediction_values.shape == valid_values.shape
    ):
        raise ValueError("target, prediction, and valid must have matching shapes")

    selected = valid_values & np.isfinite(target_values)
    if np.any(selected & ~np.isfinite(prediction_values)):
        raise ValueError("non-finite prediction found for a valid target")
    target_values = target_values[selected]
    errors = prediction_values[selected] - target_values
    count = int(target_values.size)
    if not count:
        return {"n": 0, "mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "nmae": float("nan")}

    squared_error = np.square(errors).sum()
    target_variance_sum = np.square(target_values - target_values.mean()).sum()
    return {
        "n": count,
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(squared_error / count)),
        "r2": (
            float(1.0 - squared_error / target_variance_sum)
            if target_variance_sum > 0
            else float("nan")
        ),
        "nmae": float(np.abs(errors).mean() / target_values.mean())
        if target_values.mean() != 0
        else float("nan"),
    }


def skill_scores(
    target: np.ndarray,
    prediction: np.ndarray,
    baseline: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float | int]:
    target_values = np.asarray(target, dtype=np.float64).reshape(-1)
    prediction_values = np.asarray(prediction, dtype=np.float64).reshape(-1)
    baseline_values = np.asarray(baseline, dtype=np.float64).reshape(-1)
    valid_values = np.asarray(valid, dtype=bool).reshape(-1)
    if not (
        target_values.shape
        == prediction_values.shape
        == baseline_values.shape
        == valid_values.shape
    ):
        raise ValueError("target, prediction, baseline, and valid must match")
    paired = (
        valid_values
        & np.isfinite(target_values)
        & np.isfinite(prediction_values)
        & np.isfinite(baseline_values)
    )
    model = metric_values(target_values, prediction_values, paired)
    reference = metric_values(target_values, baseline_values, paired)
    return {
        "n": int(model["n"]),
        "mae_skill": (
            float(1.0 - float(model["mae"]) / float(reference["mae"]))
            if float(reference["mae"]) != 0
            else float("nan")
        ),
        "rmse_skill": (
            float(1.0 - float(model["rmse"]) / float(reference["rmse"]))
            if float(reference["rmse"]) != 0
            else float("nan")
        ),
        "model_mae": float(model["mae"]),
        "baseline_mae": float(reference["mae"]),
        "model_rmse": float(model["rmse"]),
        "baseline_rmse": float(reference["rmse"]),
    }


def spatial_r2_rows(
    target: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
    timestamps: np.ndarray,
    horizon_steps: np.ndarray,
    station_ids: np.ndarray,
    minimum_stations: int,
) -> list[dict[str, Any]]:
    if minimum_stations < 2:
        raise ValueError("minimum_stations must be at least 2")
    target_values = np.asarray(target, dtype=np.float64).reshape(-1)
    prediction_values = np.asarray(prediction, dtype=np.float64).reshape(-1)
    valid_values = np.asarray(valid, dtype=bool).reshape(-1)
    timestamp_values = np.asarray(timestamps).astype(str).reshape(-1)
    horizon_values = np.asarray(horizon_steps).reshape(-1)
    station_values = np.asarray(station_ids).astype(str).reshape(-1)
    sizes = {
        target_values.size,
        prediction_values.size,
        valid_values.size,
        timestamp_values.size,
        horizon_values.size,
        station_values.size,
    }
    if len(sizes) != 1:
        raise ValueError("spatial R² inputs must have matching lengths")

    selected = valid_values & np.isfinite(target_values)
    if np.any(selected & ~np.isfinite(prediction_values)):
        raise ValueError("non-finite prediction found for a valid target")
    if not np.any(selected):
        return []

    unique_timestamps, timestamp_index = np.unique(
        timestamp_values, return_inverse=True
    )
    step_base = int(horizon_values.max()) + 1
    pair_code = timestamp_index * step_base + horizon_values
    selected_codes = pair_code[selected]
    pair_codes, pair_inverse = np.unique(selected_codes, return_inverse=True)
    pair_count = np.bincount(pair_inverse, minlength=pair_codes.size)
    if station_values[selected].size > 1:
        pair_station = np.rec.fromarrays(
            (pair_inverse, station_values[selected]), names=("pair", "station")
        )
        ordered_pair_station = np.sort(pair_station, order=("pair", "station"))
        duplicate = (
            (ordered_pair_station["pair"][1:] == ordered_pair_station["pair"][:-1])
            & (
                ordered_pair_station["station"][1:]
                == ordered_pair_station["station"][:-1]
            )
        )
        if np.any(duplicate):
            raise ValueError("duplicate station for a target timestamp/horizon pair")

    actuals = target_values[selected]
    errors = prediction_values[selected] - actuals
    sum_actual = np.bincount(pair_inverse, weights=actuals, minlength=pair_codes.size)
    sum_actual_squared = np.bincount(
        pair_inverse, weights=np.square(actuals), minlength=pair_codes.size
    )
    sum_squared_error = np.bincount(
        pair_inverse, weights=np.square(errors), minlength=pair_codes.size
    )
    denominator = sum_actual_squared - np.square(sum_actual) / pair_count
    usable = (pair_count >= minimum_stations) & (denominator > 0)
    timestamp_indices = pair_codes[usable] // step_base
    steps = pair_codes[usable] % step_base
    r2_values = 1.0 - sum_squared_error[usable] / denominator[usable]
    return [
        {
            "timestamp": str(unique_timestamps[timestamp_index]),
            "horizon_step": int(step),
            "station_count": int(count),
            "r2": float(r2),
        }
        for timestamp_index, step, count, r2 in zip(
            timestamp_indices, steps, pair_count[usable], r2_values
        )
    ]


def spatial_r2_summary(
    rows: list[dict[str, Any]], candidate_pair_count: int
) -> dict[str, float | int]:
    values = np.asarray([row["r2"] for row in rows], dtype=np.float64)
    used = int(values.size)
    if not used:
        return {
            "pairs_used": 0,
            "fraction_excluded": 1.0 if candidate_pair_count else float("nan"),
            "median": float("nan"),
            "q25": float("nan"),
            "q75": float("nan"),
        }
    return {
        "pairs_used": used,
        "fraction_excluded": float(1.0 - used / candidate_pair_count)
        if candidate_pair_count
        else float("nan"),
        "median": float(np.median(values)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
    }


def bootstrap_overall(
    target: np.ndarray,
    predictions: dict[str, np.ndarray],
    valid: np.ndarray,
    timestamps: np.ndarray,
    baselines: dict[str, np.ndarray],
    resamples: int = 2000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    target_values = np.asarray(target, dtype=np.float64).reshape(-1)
    valid_values = np.asarray(valid, dtype=bool).reshape(-1)
    timestamp_values = np.asarray(timestamps).astype("datetime64[D]").reshape(-1)
    if target_values.size != valid_values.size or target_values.size != timestamp_values.size:
        raise ValueError("target, valid, and timestamps must have matching lengths")

    days, day_index = np.unique(timestamp_values, return_inverse=True)
    if not days.size:
        return []
    rng = np.random.default_rng(seed)
    day_draws = rng.multinomial(
        days.size,
        np.full(days.size, 1.0 / days.size, dtype=np.float64),
        size=resamples,
    )

    def summarize(prediction: np.ndarray, selected: np.ndarray, label: str) -> list[dict[str, Any]]:
        values = np.asarray(prediction, dtype=np.float64).reshape(-1)
        selected_values = np.asarray(selected, dtype=bool).reshape(-1)
        if values.size != target_values.size or selected_values.size != target_values.size:
            raise ValueError("all bootstrap inputs must have matching lengths")
        mask = (
            selected_values
            & valid_values
            & np.isfinite(target_values)
            & np.isfinite(values)
        )
        error = values - target_values
        per_day = {
            "n": np.bincount(day_index, weights=mask.astype(np.float64), minlength=days.size),
            "sum_y": np.bincount(day_index, weights=np.where(mask, target_values, 0.0), minlength=days.size),
            "sum_y2": np.bincount(day_index, weights=np.where(mask, target_values**2, 0.0), minlength=days.size),
            "sum_abs": np.bincount(day_index, weights=np.where(mask, np.abs(error), 0.0), minlength=days.size),
            "sum_sq": np.bincount(day_index, weights=np.where(mask, error**2, 0.0), minlength=days.size),
        }
        totals = {
            key: day_draws @ values_by_day
            for key, values_by_day in per_day.items()
        }
        counts = totals["n"]
        mae = np.divide(
            totals["sum_abs"], counts, out=np.full(resamples, np.nan), where=counts > 0
        )
        rmse = np.sqrt(
            np.divide(
                totals["sum_sq"], counts, out=np.full(resamples, np.nan), where=counts > 0
            )
        )
        denominator = totals["sum_y2"] - np.divide(
            totals["sum_y"] ** 2,
            counts,
            out=np.zeros(resamples, dtype=np.float64),
            where=counts > 0,
        )
        r2 = 1.0 - np.divide(
            totals["sum_sq"],
            denominator,
            out=np.full(resamples, np.nan),
            where=denominator > 0,
        )
        mean_target = np.divide(
            totals["sum_y"], counts, out=np.full(resamples, np.nan), where=counts > 0
        )
        nmae = np.divide(
            mae,
            mean_target,
            out=np.full(resamples, np.nan),
            where=np.abs(mean_target) > 0,
        )
        output: list[dict[str, Any]] = []
        for metric, samples in (
            ("mae", mae),
            ("rmse", rmse),
            ("r2", r2),
            ("nmae", nmae),
        ):
            finite = samples[np.isfinite(samples)]
            output.append(
                {
                    "method": label,
                    "metric": metric,
                    "resamples": int(finite.size),
                    "ci_low": float(np.quantile(finite, 0.025))
                    if finite.size
                    else float("nan"),
                    "ci_high": float(np.quantile(finite, 0.975))
                    if finite.size
                    else float("nan"),
                }
            )
        return output

    all_valid = valid_values & np.isfinite(target_values)
    rows: list[dict[str, Any]] = []
    for name, prediction in predictions.items():
        pred_values = np.asarray(prediction, dtype=np.float64).reshape(-1)
        rows.extend(summarize(pred_values, all_valid, name))
        for baseline_name, baseline in baselines.items():
            base_values = np.asarray(baseline, dtype=np.float64).reshape(-1)
            paired = all_valid & np.isfinite(pred_values) & np.isfinite(base_values)
            model_rows = summarize(pred_values, paired, f"{name} paired {baseline_name}")
            baseline_rows = summarize(base_values, paired, baseline_name)
            rows.extend(model_rows)
            rows.extend(baseline_rows)

            model_abs = np.abs(pred_values - target_values)
            base_abs = np.abs(base_values - target_values)
            model_sq = np.square(pred_values - target_values)
            base_sq = np.square(base_values - target_values)

            def per_day_sum(values: np.ndarray) -> np.ndarray:
                return np.bincount(
                    day_index,
                    weights=np.where(paired, values, 0.0),
                    minlength=days.size,
                )

            model_mae = day_draws @ per_day_sum(model_abs)
            base_mae = day_draws @ per_day_sum(base_abs)
            model_sse = day_draws @ per_day_sum(model_sq)
            base_sse = day_draws @ per_day_sum(base_sq)
            for metric, scores in (
                (
                    "mae_skill",
                    1.0 - np.divide(
                        model_mae, base_mae,
                        out=np.full(resamples, np.nan),
                        where=base_mae > 0,
                    ),
                ),
                (
                    "rmse_skill",
                    1.0 - np.sqrt(np.divide(
                        model_sse, base_sse,
                        out=np.full(resamples, np.nan),
                        where=base_sse > 0,
                    )),
                ),
            ):
                finite = scores[np.isfinite(scores)]
                rows.append(
                    {
                        "method": f"{name} skill vs {baseline_name}",
                        "metric": metric,
                        "resamples": int(finite.size),
                        "ci_low": float(np.quantile(finite, 0.025))
                        if finite.size
                        else float("nan"),
                        "ci_high": float(np.quantile(finite, 0.975))
                        if finite.size
                        else float("nan"),
                    }
                )
    return rows


def bootstrap_spatial_r2(
    spatial_rows: list[dict[str, Any]],
    candidate_days: np.ndarray,
    minimum_stations: int,
    resamples: int = 2000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    day_values = np.asarray(candidate_days).astype("datetime64[D]").reshape(-1)
    if not day_values.size:
        return []
    unique_days, candidate_day_index = np.unique(day_values, return_inverse=True)
    candidate_counts = np.bincount(
        candidate_day_index, minlength=unique_days.size
    ).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(
        unique_days.size,
        np.full(unique_days.size, 1.0 / unique_days.size, dtype=np.float64),
        size=resamples,
    )

    by_day: dict[np.datetime64, list[float]] = defaultdict(list)
    for row in spatial_rows:
        date = np.datetime64(str(row["timestamp"])[:10], "D")
        by_day[date].append(float(row["r2"]))
    sorted_by_day = {
        date: np.sort(np.asarray(values, dtype=np.float64))
        for date, values in by_day.items()
    }
    used_counts = np.zeros(unique_days.size, dtype=np.float64)
    for day_index, day in enumerate(unique_days):
        used_counts[day_index] = sorted_by_day.get(
            day, np.empty(0, dtype=np.float64)
        ).size
    total_candidates = draws @ candidate_counts
    total_used = draws @ used_counts
    excluded = 1.0 - np.divide(
        total_used,
        total_candidates,
        out=np.full(resamples, np.nan, dtype=np.float64),
        where=total_candidates > 0,
    )

    all_values = (
        np.concatenate(list(sorted_by_day.values()))
        if sorted_by_day
        else np.empty(0, dtype=np.float64)
    )
    quantile_samples: dict[str, np.ndarray] = {}
    if all_values.size:
        unique_values = np.unique(all_values)
        for quantile, name in ((0.25, "q25"), (0.5, "median"), (0.75, "q75")):
            lower = np.zeros(resamples, dtype=np.int64)
            upper = np.full(resamples, unique_values.size - 1, dtype=np.int64)
            for _ in range(int(np.ceil(np.log2(unique_values.size))) + 1):
                midpoint = (lower + upper) // 2
                candidate_values = unique_values[midpoint]
                cumulative = np.zeros(resamples, dtype=np.float64)
                for day_index, day in enumerate(unique_days):
                    day_distribution = sorted_by_day.get(
                        day, np.empty(0, dtype=np.float64)
                    )
                    if day_distribution.size:
                        cumulative += draws[:, day_index] * np.searchsorted(
                            day_distribution, candidate_values, side="right"
                        )
                order = np.floor(quantile * np.maximum(total_used - 1, 0))
                above = cumulative > order
                upper = np.where(above, midpoint, upper)
                lower = np.where(above, lower, midpoint + 1)
                if np.all(lower >= upper):
                    break
            quantile_samples[name] = unique_values[
                np.minimum(lower, unique_values.size - 1)
            ]
    else:
        quantile_samples = {
            "q25": np.full(resamples, np.nan),
            "median": np.full(resamples, np.nan),
            "q75": np.full(resamples, np.nan),
        }

    results: list[dict[str, Any]] = []
    for metric, samples in (*quantile_samples.items(), ("fraction_excluded", excluded)):
        finite = samples[np.isfinite(samples)]
        results.append(
            {
                "method": f"spatial_min_{minimum_stations}",
                "metric": metric,
                "resamples": int(finite.size),
                "ci_low": float(np.quantile(finite, 0.025))
                if finite.size
                else float("nan"),
                "ci_high": float(np.quantile(finite, 0.975))
                if finite.size
                else float("nan"),
            }
        )
    return results


def seed_mean_std(values: list[float]) -> tuple[float, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return float("nan"), float("nan")
    return (
        float(finite.mean()),
        float(finite.std(ddof=1)) if finite.size > 1 else float("nan"),
    )
