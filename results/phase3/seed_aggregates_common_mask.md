# Validation-only common-mask seed aggregation

A/B/C were rescored on the D/F seed-42 validation mask.
All variants use 159,075 validation cells; frozen A/B/C results on 161,835 cells remain in `results/phase2`.
Values are seed means ± sample standard deviations (`ddof=1`) across seeds 42, 43, and 44.

| Variant | Metric | Seeds | Cell count | Mean ± sample SD |
|---|---|---:|---:|---:|
| A | mae | 3 | 159,075 | 5.947869 ± 0.078510 |
| A | rmse | 3 | 159,075 | 9.068341 ± 0.067377 |
| A | r2 | 3 | 159,075 | 0.413462 ± 0.008728 |
| A | spatial_r2_median_min_3_stations | 3 | 159,075 | 0.373785 ± 0.015141 |
| A | temporal_r2_station_median | 3 | 159,075 | -0.006928 ± 0.030295 |
| A | nmae | 3 | 159,075 | 0.275426 ± 0.003636 |
| B | mae | 3 | 159,075 | 5.430378 ± 0.120388 |
| B | rmse | 3 | 159,075 | 8.757294 ± 0.286214 |
| B | r2 | 3 | 159,075 | 0.452639 ± 0.035663 |
| B | spatial_r2_median_min_3_stations | 3 | 159,075 | 0.437842 ± 0.037173 |
| B | temporal_r2_station_median | 3 | 159,075 | 0.035636 ± 0.027423 |
| B | nmae | 3 | 159,075 | 0.251463 ± 0.005575 |
| C | mae | 3 | 159,075 | 5.400652 ± 0.130943 |
| C | rmse | 3 | 159,075 | 8.739476 ± 0.302886 |
| C | r2 | 3 | 159,075 | 0.454816 ± 0.037696 |
| C | spatial_r2_median_min_3_stations | 3 | 159,075 | 0.444381 ± 0.039631 |
| C | temporal_r2_station_median | 3 | 159,075 | 0.049208 ± 0.028729 |
| C | nmae | 3 | 159,075 | 0.250087 ± 0.006064 |
| D | mae | 3 | 159,075 | 5.619648 ± 0.107728 |
| D | rmse | 3 | 159,075 | 9.097505 ± 0.172918 |
| D | r2 | 3 | 159,075 | 0.409563 ± 0.022324 |
| D | spatial_r2_median_min_3_stations | 3 | 159,075 | 0.394297 ± 0.031608 |
| D | temporal_r2_station_median | 3 | 159,075 | 0.012758 ± 0.022233 |
| D | nmae | 3 | 159,075 | 0.260228 ± 0.004989 |
| F | mae | 3 | 159,075 | 5.686657 ± 0.037938 |
| F | rmse | 3 | 159,075 | 9.113974 ± 0.058944 |
| F | r2 | 3 | 159,075 | 0.407549 ± 0.007677 |
| F | spatial_r2_median_min_3_stations | 3 | 159,075 | 0.384454 ± 0.005541 |
| F | temporal_r2_station_median | 3 | 159,075 | 0.000569 ± 0.006139 |
| F | nmae | 3 | 159,075 | 0.263331 ± 0.001757 |
