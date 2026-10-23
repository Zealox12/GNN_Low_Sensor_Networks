# Karachi Station Map And Graph Edges

![Map of the five monitoring stations with actual latitude/longitude and the directed graph for the first history hour](STATION_GEOGRAPHIC_GRAPH.png)

This map plots the stations at their recorded latitude and longitude. It shows the prepared graph at the start of the first training history window: **August 1, 2025, 00:00 UTC**. The six arrows in this snapshot are:

| Source | Target | Meaning |
|---|---|---|
| S4 | S1 | For this hour, the model may send S4's station representation to S1. |
| S4 | S3 | For this hour, the model may send S4's station representation to S3. |
| S5 | S1 | For this hour, the model may send S5's station representation to S1. |
| S5 | S2 | For this hour, the model may send S5's station representation to S2. |
| S5 | S3 | For this hour, the model may send S5's station representation to S3. |
| S5 | S4 | For this hour, the model may send S5's station representation to S4. |

## What An Edge Means

An edge is a **permitted information connection inside the model**. The graph is directed: `S5 -> S1` permits a message from S5 to S1, but does not imply a reverse message from S1 to S5. A station may also have a self-loop inside each GAT layer; the model library adds these automatically.

An edge does **not** mean there is a road between stations, that pollution was measured moving along that path, or that GAT gives the edge a large weight. The prepared binary graph decides whether a message is allowed. GAT learns how much to use each allowed message. An edge can have low learned attention even though it exists.

The prepared-data metadata records a wind cone with a 45-degree half-angle. The graph changes hour by hour. Training loads the prepared adjacency matrix, but the repository does not include the upstream code that computes station bearings and creates the wind-cone edges. For that reason this map shows the saved edge directions exactly and does not claim an unverified wind-from/wind-toward interpretation.

The distances printed beside arrows are approximate geographic distances calculated from the station coordinates. They are for map context; they are not the rule that determines whether an edge exists.

## Station Key

| Label | Station | Latitude | Longitude |
|---|---|---:|---:|
| S1 | Urban Resource Center | 24.868000 | 67.081833 |
| S2 | Zafar Memon DHA | 24.814741 | 67.067062 |
| S3 | Aga Khan University Main Campus | 24.892402 | 67.074663 |
| S4 | Climate Action Center | 24.863770 | 67.056642 |
| S5 | G3 Engineering Consultants Karachi | 24.806970 | 67.033190 |

## Regenerate The Map

From the repository root, run:

```powershell
python scripts/plot_station_geographic_graph.py
```

By default, this plots the first training sample at its first history hour. Select another hour with `--hour-index 0` through `--hour-index 23`, or another sample with `--sample-index`.