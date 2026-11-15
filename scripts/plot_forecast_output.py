import argparse
import csv
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine.target_transforms import inverse_transform, load_target_transform


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one saved ST-GNN forecast and plot its station-level output."
    )
    from scripts.plot_data_utils import (
        add_variant_data_arguments,
        load_sample_times,
        load_stations,
        normalize_split,
        resolve_data_dir,
    )

    add_variant_data_arguments(parser)
    parser.add_argument("--split", choices=("train", "val", "validation", "test"), default="test")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "artifacts/checkpoints/wind_gated_stgnn.pt")
    parser.add_argument("--scaler", type=Path)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "docs/FORECAST_OUTPUT.png")
    parser.add_argument("--csv-output", type=Path, default=PROJECT_ROOT / "docs/FORECAST_OUTPUT_TABLE.csv")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    args.data_dir = resolve_data_dir(args.variant, args.data_dir)
    args.split = normalize_split(args.split)
    if args.scaler is None:
        args.scaler = args.data_dir / "metadata.json"

    from src.models.wind_gated_stgnn import WindGatedSTGNN

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )

    split_dir = args.data_dir / args.split
    x_all = np.load(split_dir / "X_history.npy", mmap_mode="r")
    adjacency_all = np.load(split_dir / "Wind_Graphs.npy", mmap_mode="r")
    future_all = np.load(split_dir / "Future_Meteo.npy", mmap_mode="r")
    if not 0 <= args.sample_index < x_all.shape[0]:
        raise IndexError(f"sample index {args.sample_index} is outside the {args.split} split")

    stations = load_stations(args.data_dir)
    sample_times = load_sample_times(args.data_dir, args.split)
    if len(stations) != 5:
        raise ValueError(f"expected 5 station records, found {len(stations)}")

    x = torch.from_numpy(np.array(x_all[args.sample_index:args.sample_index + 1], copy=True)).to(device)
    adjacency = torch.from_numpy(
        np.array(adjacency_all[args.sample_index:args.sample_index + 1], copy=True)
    ).to(device)
    future_meteo = torch.from_numpy(
        np.array(future_all[args.sample_index:args.sample_index + 1], copy=True)
    ).to(device)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = WindGatedSTGNN(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        prediction_z = model(x, adjacency, future_meteo)[0].cpu().numpy()

    scaler = json.loads(args.scaler.read_text(encoding="utf-8"))
    pm25_stats = scaler.get("pm25", {})
    if "transform" in pm25_stats:
        pm25_stats = pm25_stats["transform"]
    variant, _, _ = load_target_transform(args.data_dir)
    prediction = inverse_transform(
        prediction_z,
        variant,
        float(pm25_stats["mean"]),
        float(pm25_stats["std"]),
    )
    if prediction.shape != (24, 5) or not np.isfinite(prediction).all():
        raise ValueError(f"expected finite prediction shape (24, 5), got {prediction.shape}")

    target_start = datetime.strptime(
        sample_times[args.sample_index]["target_start"], "%Y-%m-%d %H:%M:%S"
    )
    forecast_times = [target_start + timedelta(hours=step) for step in range(24)]
    latitudes = np.array([float(station["latitude"]) for station in stations])
    longitudes = np.array([float(station["longitude"]) for station in stations])
    endpoint_values = prediction[-1]

    background = "#f3f6f4"
    ink = "#19383a"
    muted = "#5d7373"
    grid = "#dce7e3"
    station_colors = ["#087f75", "#bc5b38", "#3479a3", "#bd8b20", "#735b9a"]

    fig = plt.figure(figsize=(16, 10), facecolor=background)
    fig.suptitle(
        "WHAT THE MODEL PREDICTS",
        x=0.055, y=0.96, ha="left", fontsize=23, fontweight="bold", color=ink,
    )
    fig.text(
        0.056, 0.92,
        f"Example {args.split} window  |  Forecast starts {target_start:%d %b %Y, %H:%M} UTC  |  24 hours × 5 stations",
        fontsize=10.5, color=muted,
    )

    map_ax = fig.add_axes((0.065, 0.43, 0.49, 0.41), facecolor="#fbfdfc")
    map_ax.set_title("A  |  ENDPOINT MAP · FORECAST HOUR 24", loc="left",
                     fontsize=11, fontweight="bold", color=ink, pad=11)
    lat_center = float(latitudes.mean())
    lon_span = max(float(np.ptp(longitudes)), 0.035)
    lat_span = max(float(np.ptp(latitudes)), 0.05)
    map_ax.set_xlim(float(longitudes.min()) - lon_span * 0.25, float(longitudes.max()) + lon_span * 0.25)
    map_ax.set_ylim(float(latitudes.min()) - lat_span * 0.2, float(latitudes.max()) + lat_span * 0.2)
    map_ax.set_aspect(1 / np.cos(np.radians(lat_center)), adjustable="box")
    map_ax.grid(color=grid, linewidth=0.8)
    map_ax.tick_params(colors=muted, labelsize=8)
    map_ax.set_xlabel("Longitude (degrees east)", fontsize=8.5, color=ink)
    map_ax.set_ylabel("Latitude (degrees north)", fontsize=8.5, color=ink)
    for spine in map_ax.spines.values():
        spine.set_color(grid)

    value_min = float(endpoint_values.min())
    value_max = float(endpoint_values.max())
    norm = Normalize(value_min - 1, value_max + 1) if value_max - value_min < 1e-6 else Normalize(value_min, value_max)
    cmap = plt.get_cmap("YlOrRd")
    map_ax.scatter(
        longitudes, latitudes, c=endpoint_values, cmap=cmap, norm=norm,
        s=510, edgecolor="white", linewidth=2.5, zorder=3,
    )
    offsets = [(11, 10), (-72, -19), (10, 10), (10, -22), (-72, -18)]
    for index, (longitude, latitude) in enumerate(zip(longitudes, latitudes)):
        map_ax.annotate(
            f"S{index + 1}", (longitude, latitude), xytext=offsets[index],
            textcoords="offset points", fontsize=9, fontweight="bold", color=ink,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": grid, "alpha": 0.96},
            arrowprops={"arrowstyle": "-", "color": "#8ba09c", "lw": 0.8}, zorder=4,
        )
    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=map_ax,
        orientation="horizontal", fraction=0.06, pad=0.16,
    )
    colorbar.set_label("Predicted PM2.5 (µg/m³) at forecast hour 24", fontsize=8, color=ink)
    colorbar.ax.tick_params(labelsize=7, colors=muted)

    summary_ax = fig.add_axes((0.60, 0.44, 0.34, 0.40))
    summary_ax.axis("off")
    summary_ax.add_patch(
        plt.matplotlib.patches.FancyBboxPatch(
            (0, 0), 1, 1, transform=summary_ax.transAxes,
            boxstyle="round,pad=0.018,rounding_size=0.025",
            facecolor="white", edgecolor=grid, linewidth=1.2, zorder=0,
        )
    )
    summary_ax.text(0.07, 0.93, "PREDICTED PM2.5 · µg/m³", fontsize=11,
                    fontweight="bold", color=ink, va="top")
    summary_ax.text(0.07, 0.84, "Selected forecast hours · UTC",
                    fontsize=9, color=muted, va="top")
    selected_hours = [0, 5, 11, 17, 23]
    table_rows = [
        [f"S{station_index + 1}"]
        + [f"{prediction[hour_index, station_index]:.1f}" for hour_index in selected_hours]
        for station_index in range(5)
    ]
    output_table = summary_ax.table(
        cellText=table_rows,
        colLabels=["Station", "H01", "H06", "H12", "H18", "H24"],
        cellLoc="center",
        colLoc="center",
        colWidths=[0.20, 0.16, 0.16, 0.16, 0.16, 0.16],
        bbox=[0.05, 0.40, 0.90, 0.36],
    )
    output_table.auto_set_font_size(False)
    output_table.set_zorder(2)
    output_table.set_fontsize(8)
    for (row, column), cell in output_table.get_celld().items():
        cell.set_edgecolor(grid)
        cell.set_linewidth(0.7)
        if row == 0:
            cell.set_facecolor("#e7efec")
            cell.get_text().set_color(ink)
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("#ffffff" if row % 2 else "#f5f8f7")
            cell.get_text().set_color(station_colors[row - 1] if column == 0 else ink)
            if column == 0:
                cell.get_text().set_fontweight("bold")
    for index, station in enumerate(stations):
        summary_ax.text(
            0.07, 0.335 - index * 0.047,
            f"S{index + 1}  {station['station_name']}",
            fontsize=7.1, color=muted, va="center", transform=summary_ax.transAxes,
        )
    summary_ax.text(0.07, 0.035, "Complete 120-row hourly table is saved as CSV.",
                    fontsize=7.7, color=muted, va="bottom", transform=summary_ax.transAxes)

    series_ax = fig.add_axes((0.09, 0.105, 0.82, 0.245), facecolor="#fbfdfc")
    series_ax.set_title("B  |  ALL 24 HOURLY PREDICTIONS", loc="left", fontsize=11,
                        fontweight="bold", color=ink, pad=10)
    for index, station in enumerate(stations):
        series_ax.plot(
            range(24), prediction[:, index], color=station_colors[index], linewidth=2.2,
            marker="o", markersize=3.4, label=f"S{index + 1} · {station['station_name']}",
        )
    series_ax.set_ylabel("Predicted PM2.5 (µg/m³)", fontsize=9, color=ink)
    series_ax.set_xlabel("Forecast time (UTC)", fontsize=9, color=ink)
    tick_positions = list(range(0, 24, 4)) + [23]
    series_ax.set_xticks(tick_positions)
    series_ax.set_xticklabels([forecast_times[index].strftime("%H:%M") for index in tick_positions])
    series_ax.grid(color=grid, linewidth=0.8)
    series_ax.tick_params(colors=muted, labelsize=8)
    series_ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.02), frameon=False,
                     fontsize=7.5, labelcolor=muted)
    for spine in series_ax.spines.values():
        spine.set_color(grid)

    fig.text(
        0.06, 0.035,
        f"Model checkpoint: {args.checkpoint.name}  |  PM2.5 concentration, not AQI  |  Example from prepared test data",
        fontsize=8.5, color=muted,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("split", "sample_index", "forecast_hour", "timestamp_utc", "station_id", "station_name", "pm25_predicted_ug_m3"),
        )
        writer.writeheader()
        for forecast_hour, forecast_time in enumerate(forecast_times, start=1):
            for station_index, station in enumerate(stations):
                writer.writerow({
                    "split": args.split,
                    "sample_index": args.sample_index,
                    "forecast_hour": forecast_hour,
                    "timestamp_utc": forecast_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "station_id": station["station_id"],
                    "station_name": station["station_name"],
                    "pm25_predicted_ug_m3": f"{prediction[forecast_hour - 1, station_index]:.6f}",
                })
    fig.savefig(args.output, dpi=210, facecolor=background, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {args.output}")
    print(f"table: {args.csv_output} rows={24 * len(stations)}")
    print(f"split={args.split} sample={args.sample_index} forecast_start={target_start:%Y-%m-%d %H:%M} UTC")
    print(f"output_shape={prediction.shape} finite={bool(np.isfinite(prediction).all())}")
    print("hour24_ug_m3=" + ", ".join(f"S{i + 1}:{value:.2f}" for i, value in enumerate(endpoint_values)))


if __name__ == "__main__":
    main()