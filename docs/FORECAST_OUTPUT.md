# Example Forecast Output

![Example ST-GNN forecast: station map colored by forecast-hour-24 PM2.5 and a 24-hour forecast line chart](FORECAST_OUTPUT.png)

This image runs the saved `wind_gated_stgnn.pt` checkpoint on the first prepared **test** example. Its forecast starts on **June 13, 2026 at 19:00 UTC**.

- **Map:** each circle is one station at its latitude and longitude. Color represents the predicted PM2.5 concentration at forecast hour 24. The station list gives the exact hour-24 value.
- **Table:** each row is a station, and each column is a selected forecast hour: 1, 6, 12, 18, or 24. Values are in µg/m³.
- **Line chart:** each colored line shows the model's 24 hourly predictions for one station.

The complete table has 120 rows, one row per station and forecast hour. Open [FORECAST_OUTPUT_TABLE.csv](FORECAST_OUTPUT_TABLE.csv) for UTC timestamps, station IDs and names, forecast-hour numbers, and predicted concentrations.

One plotted value is an estimated PM2.5 concentration for one station at one hour, in **µg/m³**. The output is not an AQI score, health category, or uncertainty interval. The map shows predicted values, not graph edges. This is an example from prepared test data, not a live forecast; its future weather uses ERA5 actuals as a perfect-forecast proxy.

Regenerate the image from the repository root:

```powershell
python scripts/plot_forecast_output.py
```

Use `--sample-index` to choose a different window, `--split` to select `train`, `val`, or `test`, and `--checkpoint` to choose another saved model. The script regenerates both the PNG and the CSV.