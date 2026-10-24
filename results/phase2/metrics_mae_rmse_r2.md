# MAE, RMSE, and R^2 evaluation

Weather mode for the model runs: **oracle future weather (ERA5 actuals)**. Only the existing seed-42 main runs were present; optional weather-LSTM and multi-seed output folders were absent.

## Overall metrics

Each cell is `n; MAE / RMSE / R^2`. `All valid` uses the saved Y_mask. `Yesterday observed` further restricts the same targets to cases where raw PM2.5 at the target time minus 24 hours was a real observation; models and persistence are included on this matched subset alongside the same-hour-yesterday baseline.

| Method / sample scope | Validation (n; MAE / RMSE / R^2) | Test (n; MAE / RMSE / R^2) |
|---|---:|---:|
| Model A (all valid) | n=161835; 6.1344 / 9.1641 / 0.406146 | n=158496; 6.3816 / 8.2226 / 0.411752 |
| Model B (all valid) | n=161835; 5.4090 / 8.7193 / 0.462393 | n=158496; 5.2198 / 7.3369 / 0.531655 |
| Model C (all valid) | n=161835; 5.3402 / 8.6905 / 0.465941 | n=158496; 5.0495 / 7.1101 / 0.560163 |
| Last-observed persistence baseline (all valid) | n=161835; 6.3177 / 10.8168 / 0.172637 | n=158496; 5.8423 / 8.6390 / 0.350676 |
| Model A (yesterday observed) | n=158683; 6.1302 / 9.1859 / 0.407231 | n=154419; 6.3508 / 8.1713 / 0.406914 |
| Model B (yesterday observed) | n=158683; 5.4030 / 8.7444 / 0.462841 | n=154419; 5.1680 / 7.2500 / 0.533115 |
| Model C (yesterday observed) | n=158683; 5.3300 / 8.7113 / 0.466909 | n=154419; 4.9926 / 7.0098 / 0.563540 |
| Same-hour-yesterday baseline (observed only) (yesterday observed) | n=158683; 5.2420 / 9.6626 / 0.344120 | n=154419; 4.1132 / 5.9601 / 0.684466 |
| Last-observed persistence baseline (yesterday observed) | n=158683; 6.2929 / 10.8339 / 0.175457 | n=154419; 5.7057 / 8.4054 / 0.372437 |

## Per-station metrics

| Scope | Method / sample scope | Validation: n; MAE / RMSE / R^2 | Test: n; MAE / RMSE / R^2 |
|---|---|---:|---:|
| 4791924 (all valid) | Model A | 32352; 8.9257 / 12.6334 / -0.072988 | 28896; 8.6258 / 11.5338 / -0.233968 |
| 4791924 (all valid) | Model B | 32352; 9.1682 / 13.0521 / -0.145292 | 28896; 8.8821 / 12.0195 / -0.340093 |
| 4791924 (all valid) | Model C | 32352; 9.0687 / 13.0967 / -0.153125 | 28896; 8.4043 / 11.5353 / -0.234283 |
| 4791924 (all valid) | Last-observed persistence baseline | 32352; 10.9856 / 15.3437 / -0.582760 | 28896; 10.6748 / 13.9694 / -0.810167 |
| 4791924 (yesterday observed) | Model A | 31602; 9.0143 / 12.7443 / -0.074027 | 26640; 8.6686 / 11.5858 / -0.256599 |
| 4791924 (yesterday observed) | Model B | 31602; 9.2520 / 13.1615 / -0.145491 | 26640; 8.9073 / 12.0167 / -0.351822 |
| 4791924 (yesterday observed) | Model C | 31602; 9.1507 / 13.2055 / -0.153171 | 26640; 8.4166 / 11.5104 / -0.240305 |
| 4791924 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 31602; 7.1461 / 11.8263 / 0.075129 | 26640; 5.6459 / 9.0251 / 0.237485 |
| 4791924 (yesterday observed) | Last-observed persistence baseline | 31602; 11.0093 / 15.3975 / -0.567776 | 26640; 10.5392 / 13.8470 / -0.794971 |
| 4814327 (all valid) | Model A | 32256; 5.5282 / 7.2105 / -0.963560 | 32688; 6.7292 / 8.0151 / -1.949247 |
| 4814327 (all valid) | Model B | 32256; 3.4477 / 5.0832 / 0.024118 | 32688; 3.8388 / 4.9908 / -0.143500 |
| 4814327 (all valid) | Model C | 32256; 3.3437 / 4.9554 / 0.072598 | 32688; 3.7458 / 4.8982 / -0.101474 |
| 4814327 (all valid) | Last-observed persistence baseline | 32256; 3.3392 / 5.4766 / -0.132759 | 32688; 3.1376 / 4.3593 / 0.127568 |
| 4814327 (yesterday observed) | Model A | 31440; 5.4738 / 7.1402 / -1.045859 | 32280; 6.6960 / 7.9564 / -1.886731 |
| 4814327 (yesterday observed) | Model B | 31440; 3.3775 / 4.9771 / 0.005951 | 32280; 3.8088 / 4.9314 / -0.108942 |
| 4814327 (yesterday observed) | Model C | 31440; 3.2667 / 4.8340 / 0.062287 | 32280; 3.7175 / 4.8311 / -0.064297 |
| 4814327 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 31440; 3.6775 / 6.0696 / -0.478332 | 32280; 3.1999 / 4.3779 / 0.126022 |
| 4814327 (yesterday observed) | Last-observed persistence baseline | 31440; 3.2442 / 5.3471 / -0.147322 | 32280; 3.1534 / 4.3763 / 0.126661 |
| 4837113 (all valid) | Model A | 32952; 5.0119 / 6.4406 / 0.164538 | 32904; 4.9996 / 6.2804 / -0.101727 |
| 4837113 (all valid) | Model B | 32952; 4.5244 / 5.9102 / 0.296476 | 32904; 3.9878 / 5.3041 / 0.214169 |
| 4837113 (all valid) | Model C | 32952; 4.6103 / 6.0119 / 0.272071 | 32904; 4.1547 / 5.4678 / 0.164915 |
| 4837113 (all valid) | Last-observed persistence baseline | 32952; 5.0804 / 7.1166 / -0.020029 | 32904; 4.2216 / 5.8500 / 0.044089 |
| 4837113 (yesterday observed) | Model A | 32808; 5.0109 / 6.4396 / 0.160135 | 32715; 4.9900 / 6.2649 / -0.103606 |
| 4837113 (yesterday observed) | Model B | 32808; 4.5249 / 5.9111 / 0.292335 | 32715; 3.9745 / 5.2856 / 0.214469 |
| 4837113 (yesterday observed) | Model C | 32808; 4.6128 / 6.0122 / 0.267919 | 32715; 4.1381 / 5.4454 / 0.166234 |
| 4837113 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 32808; 5.5487 / 8.7830 / -0.562352 | 32715; 4.1349 / 5.6312 / 0.108381 |
| 4837113 (yesterday observed) | Last-observed persistence baseline | 32808; 5.0700 / 7.1007 / -0.021172 | 32715; 4.2179 / 5.8483 / 0.038313 |
| 4932783 (all valid) | Model A | 31371; 6.8025 / 11.6436 / -0.026198 | 31008; 6.6554 / 8.2806 / -0.046790 |
| 4932783 (all valid) | Model B | 31371; 6.3724 / 11.3499 / 0.024919 | 31008; 6.0839 / 7.7355 / 0.086495 |
| 4932783 (all valid) | Model C | 31371; 6.1182 / 11.1906 / 0.052107 | 31008; 5.6195 / 7.2649 / 0.194266 |
| 4932783 (all valid) | Last-observed persistence baseline | 31371; 8.3193 / 15.6402 / -0.851573 | 31008; 8.2619 / 10.9015 / -0.814312 |
| 4932783 (yesterday observed) | Model A | 30121; 6.8058 / 11.7620 / -0.024055 | 29880; 6.6733 / 8.3062 / -0.034477 |
| 4932783 (yesterday observed) | Model B | 30121; 6.3828 / 11.4799 / 0.024473 | 29880; 6.1183 / 7.7851 / 0.091261 |
| 4932783 (yesterday observed) | Model C | 30121; 6.1062 / 11.3069 / 0.053662 | 29880; 5.6112 / 7.2585 / 0.210034 |
| 4932783 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 30121; 5.5902 / 13.5843 / -0.365947 | 29880; 4.0642 / 5.3570 / 0.569717 |
| 4932783 (yesterday observed) | Last-observed persistence baseline | 30121; 8.3713 / 15.8598 / -0.861914 | 29880; 8.0681 / 10.5255 / -0.661114 |
| 4985886 (all valid) | Model A | 32904; 4.4714 / 5.8615 / 0.109919 | 33000; 5.1929 / 6.3919 / -0.589080 |
| 4985886 (all valid) | Model B | 32904; 3.6032 / 4.8266 / 0.396471 | 33000; 3.7975 / 4.8052 / 0.101928 |
| 4985886 (all valid) | Model C | 32904; 3.6208 / 4.8116 / 0.400211 | 33000; 3.7598 / 4.8086 / 0.100661 |
| 4985886 (all valid) | Last-observed persistence baseline | 32904; 3.9788 / 5.5355 / 0.206159 | 33000; 3.6322 / 4.7912 / 0.107153 |
| 4985886 (yesterday observed) | Model A | 32712; 4.4752 / 5.8687 / 0.107444 | 32904; 5.1957 / 6.3949 / -0.589893 |
| 4985886 (yesterday observed) | Model B | 32712; 3.6099 / 4.8350 / 0.394191 | 32904; 3.7977 / 4.8054 / 0.102251 |
| 4985886 (yesterday observed) | Model C | 32712; 3.6264 / 4.8184 / 0.398328 | 32904; 3.7590 / 4.8073 / 0.101551 |
| 4985886 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 32712; 4.2781 / 5.9244 / 0.090423 | 32904; 3.7912 / 4.9370 / 0.052408 |
| 4985886 (yesterday observed) | Last-observed persistence baseline | 32712; 3.9794 / 5.5384 / 0.205075 | 32904; 3.6302 / 4.7887 / 0.108489 |

## Per-horizon-step metrics

| Scope | Method / sample scope | Validation: n; MAE / RMSE / R^2 | Test: n; MAE / RMSE / R^2 |
|---|---|---:|---:|
| 1 (all valid) | Model A | 6743; 3.6897 / 6.3901 / 0.723520 | 6604; 3.2734 / 4.7574 / 0.801205 |
| 1 (all valid) | Model B | 6743; 3.0441 / 6.1286 / 0.745686 | 6604; 2.9086 / 4.6108 / 0.813265 |
| 1 (all valid) | Model C | 6743; 3.1289 / 6.0985 / 0.748178 | 6604; 3.0532 / 4.5235 / 0.820271 |
| 1 (all valid) | Last-observed persistence baseline | 6743; 2.8016 / 6.1670 / 0.742485 | 6604; 2.8065 / 4.6963 / 0.806275 |
| 1 (yesterday observed) | Model A | 6611; 3.6868 / 6.4145 / 0.723322 | 6436; 3.2436 / 4.6925 / 0.802473 |
| 1 (yesterday observed) | Model B | 6611; 3.0343 / 6.1542 / 0.745325 | 6436; 2.8706 / 4.5193 / 0.816784 |
| 1 (yesterday observed) | Model C | 6611; 3.1154 / 6.1182 / 0.748291 | 6436; 3.0196 / 4.4443 / 0.822821 |
| 1 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6611; 5.3105 / 9.8415 / 0.348712 | 6436; 4.1113 / 5.9424 / 0.683238 |
| 1 (yesterday observed) | Last-observed persistence baseline | 6611; 2.7884 / 6.1875 / 0.742563 | 6436; 2.7508 / 4.5669 / 0.812906 |
| 2 (all valid) | Model A | 6743; 4.2779 / 7.5350 / 0.604865 | 6604; 4.2316 / 5.9621 / 0.687892 |
| 2 (all valid) | Model B | 6743; 3.8759 / 7.2677 / 0.632405 | 6604; 3.7269 / 5.6516 / 0.719557 |
| 2 (all valid) | Model C | 6743; 3.9437 / 7.2242 / 0.636788 | 6604; 3.7265 / 5.4706 / 0.737232 |
| 2 (all valid) | Last-observed persistence baseline | 6743; 4.1460 / 8.5428 / 0.492098 | 6604; 4.0138 / 6.2387 / 0.658264 |
| 2 (yesterday observed) | Model A | 6611; 4.2625 / 7.5551 / 0.605337 | 6435; 4.1954 / 5.8921 / 0.688689 |
| 2 (yesterday observed) | Model B | 6611; 3.8626 / 7.2895 / 0.632604 | 6435; 3.6803 / 5.5576 / 0.723036 |
| 2 (yesterday observed) | Model C | 6611; 3.9263 / 7.2427 / 0.637306 | 6435; 3.6821 / 5.3765 / 0.740793 |
| 2 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6611; 5.2749 / 9.7196 / 0.346807 | 6435; 4.1114 / 5.9427 / 0.683322 |
| 2 (yesterday observed) | Last-observed persistence baseline | 6611; 4.1177 / 8.5469 / 0.494920 | 6435; 3.9373 / 6.0943 / 0.666953 |
| 3 (all valid) | Model A | 6743; 4.8771 / 8.1374 / 0.535935 | 6604; 5.0675 / 6.8029 / 0.593437 |
| 3 (all valid) | Model B | 6743; 4.4498 / 7.9124 / 0.561247 | 6604; 4.2725 / 6.3251 / 0.648543 |
| 3 (all valid) | Model C | 6743; 4.4795 / 7.8425 / 0.568966 | 6604; 4.2170 / 6.1065 / 0.672416 |
| 3 (all valid) | Last-observed persistence baseline | 6743; 5.1403 / 9.7726 / 0.330687 | 6604; 4.9409 / 7.3723 / 0.522528 |
| 3 (yesterday observed) | Model A | 6611; 4.8598 / 8.1555 / 0.536849 | 6434; 5.0271 / 6.7343 / 0.593130 |
| 3 (yesterday observed) | Model B | 6611; 4.4330 / 7.9337 / 0.561699 | 6434; 4.2136 / 6.2222 / 0.652656 |
| 3 (yesterday observed) | Model C | 6611; 4.4611 / 7.8613 / 0.569662 | 6434; 4.1594 / 5.9983 / 0.677211 |
| 3 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6611; 5.2587 / 9.6917 / 0.345943 | 6434; 4.1122 / 5.9435 / 0.683075 |
| 3 (yesterday observed) | Last-observed persistence baseline | 6611; 5.1022 / 9.7711 / 0.335185 | 6434; 4.8447 / 7.2137 / 0.533138 |
| 4 (all valid) | Model A | 6743; 5.4583 / 8.6021 / 0.480978 | 6604; 5.7061 / 7.4534 / 0.512024 |
| 4 (all valid) | Model B | 6743; 4.8418 / 8.3163 / 0.514895 | 6604; 4.6478 / 6.8033 / 0.593434 |
| 4 (all valid) | Model C | 6743; 4.8136 / 8.2126 / 0.526919 | 6604; 4.5190 / 6.5149 / 0.627181 |
| 4 (all valid) | Last-observed persistence baseline | 6743; 5.8714 / 10.4794 / 0.229714 | 6604; 5.6313 / 8.2609 / 0.400565 |
| 4 (yesterday observed) | Model A | 6611; 5.4445 / 8.6192 / 0.482235 | 6434; 5.6673 / 7.3903 / 0.510042 |
| 4 (yesterday observed) | Model B | 6611; 4.8270 / 8.3379 / 0.515480 | 6434; 4.5829 / 6.6979 / 0.597550 |
| 4 (yesterday observed) | Model C | 6611; 4.7962 / 8.2325 / 0.527656 | 6434; 4.4563 / 6.4039 / 0.632114 |
| 4 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6611; 5.2544 / 9.6882 / 0.345843 | 6434; 4.1124 / 5.9443 / 0.683023 |
| 4 (yesterday observed) | Last-observed persistence baseline | 6611; 5.8295 / 10.4837 / 0.234010 | 6434; 5.5191 / 8.0813 / 0.414141 |
| 5 (all valid) | Model A | 6743; 5.8620 / 8.9421 / 0.438059 | 6604; 6.1437 / 7.8987 / 0.451967 |
| 5 (all valid) | Model B | 6743; 5.0967 / 8.5751 / 0.483237 | 6604; 4.9151 / 7.1187 / 0.554864 |
| 5 (all valid) | Model C | 6743; 5.0135 / 8.4521 / 0.497953 | 6604; 4.7062 / 6.7608 / 0.598499 |
| 5 (all valid) | Last-observed persistence baseline | 6743; 6.3709 / 11.0828 / 0.136799 | 6604; 6.0910 / 8.8884 / 0.306023 |
| 5 (yesterday observed) | Model A | 6611; 5.8493 / 8.9571 / 0.439740 | 6434; 6.1059 / 7.8427 / 0.448201 |
| 5 (yesterday observed) | Model B | 6611; 5.0834 / 8.5960 / 0.484010 | 6434; 4.8473 / 7.0162 / 0.558371 |
| 5 (yesterday observed) | Model C | 6611; 4.9968 / 8.4700 / 0.499018 | 6434; 4.6395 / 6.6512 / 0.603129 |
| 5 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6611; 5.2504 / 9.6849 / 0.345001 | 6434; 4.1127 / 5.9445 / 0.682980 |
| 5 (yesterday observed) | Last-observed persistence baseline | 6611; 6.3204 / 11.0643 / 0.145133 | 6434; 5.9713 / 8.7097 / 0.319455 |
| 6 (all valid) | Model A | 6743; 6.0906 / 9.1388 / 0.412176 | 6604; 6.3789 / 8.1730 / 0.413421 |
| 6 (all valid) | Model B | 6743; 5.2774 / 8.7173 / 0.465154 | 6604; 5.1075 / 7.3284 / 0.528399 |
| 6 (all valid) | Model C | 6743; 5.1502 / 8.5894 / 0.480725 | 6604; 4.8501 / 6.9325 / 0.577978 |
| 6 (all valid) | Last-observed persistence baseline | 6743; 6.6264 / 11.3678 / 0.090454 | 6604; 6.3176 / 9.2435 / 0.249709 |
| 6 (yesterday observed) | Model A | 6611; 6.0786 / 9.1534 / 0.414023 | 6434; 6.3443 / 8.1250 / 0.407934 |
| 6 (yesterday observed) | Model B | 6611; 5.2623 / 8.7358 / 0.466267 | 6434; 5.0407 / 7.2293 / 0.531271 |
| 6 (yesterday observed) | Model C | 6611; 5.1317 / 8.6070 / 0.481893 | 6434; 4.7837 / 6.8220 / 0.582604 |
| 6 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6611; 5.2488 / 9.6835 / 0.344185 | 6434; 4.1131 / 5.9448 / 0.683049 |
| 6 (yesterday observed) | Last-observed persistence baseline | 6611; 6.5685 / 11.3108 / 0.105252 | 6434; 6.1968 / 9.0641 / 0.263160 |
| 7 (all valid) | Model A | 6743; 6.2020 / 9.2217 / 0.400988 | 6604; 6.5154 / 8.3314 / 0.391008 |
| 7 (all valid) | Model B | 6743; 5.3841 / 8.7900 / 0.455768 | 6604; 5.2625 / 7.4776 / 0.509423 |
| 7 (all valid) | Model C | 6743; 5.2531 / 8.6974 / 0.467165 | 6604; 4.9876 / 7.0872 / 0.559310 |
| 7 (all valid) | Last-observed persistence baseline | 6743; 6.7233 / 11.4322 / 0.079400 | 6604; 6.3671 / 9.3677 / 0.230081 |
| 7 (yesterday observed) | Model A | 6612; 6.1903 / 9.2369 / 0.403076 | 6434; 6.4830 / 8.2874 / 0.384577 |
| 7 (yesterday observed) | Model B | 6612; 5.3673 / 8.8080 / 0.457219 | 6434; 5.1986 / 7.3794 / 0.512044 |
| 7 (yesterday observed) | Model C | 6612; 5.2351 / 8.7155 / 0.468561 | 6434; 4.9219 / 6.9740 / 0.564189 |
| 7 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.2486 / 9.6832 / 0.343997 | 6434; 4.1128 / 5.9446 / 0.683349 |
| 7 (yesterday observed) | Last-observed persistence baseline | 6612; 6.6699 / 11.4203 / 0.087512 | 6434; 6.2483 / 9.1851 / 0.244024 |
| 8 (all valid) | Model A | 6743; 6.2802 / 9.2601 / 0.395767 | 6604; 6.5968 / 8.4117 / 0.380435 |
| 8 (all valid) | Model B | 6743; 5.4787 / 8.8433 / 0.448946 | 6604; 5.3836 / 7.5850 / 0.496228 |
| 8 (all valid) | Model C | 6743; 5.3749 / 8.8247 / 0.451262 | 6604; 5.1190 / 7.2443 / 0.540472 |
| 8 (all valid) | Last-observed persistence baseline | 6743; 6.8124 / 11.4046 / 0.083501 | 6604; 6.3760 / 9.3717 / 0.230938 |
| 8 (yesterday observed) | Model A | 6612; 6.2735 / 9.2804 / 0.397207 | 6434; 6.5686 / 8.3717 / 0.373293 |
| 8 (yesterday observed) | Model B | 6612; 5.4655 / 8.8629 / 0.450223 | 6434; 5.3248 / 7.4901 / 0.498331 |
| 8 (yesterday observed) | Model C | 6612; 5.3570 / 8.8408 / 0.452960 | 6434; 5.0543 / 7.1299 / 0.545422 |
| 8 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.2532 / 9.6862 / 0.343335 | 6434; 4.1146 / 5.9521 / 0.683198 |
| 8 (yesterday observed) | Last-observed persistence baseline | 6612; 6.7704 / 11.4120 / 0.088504 | 6434; 6.2466 / 9.1803 / 0.246369 |
| 9 (all valid) | Model A | 6743; 6.2952 / 9.2615 / 0.395231 | 6604; 6.6313 / 8.4363 / 0.378030 |
| 9 (all valid) | Model B | 6743; 5.5313 / 8.8794 / 0.444107 | 6604; 5.4606 / 7.6526 / 0.488222 |
| 9 (all valid) | Model C | 6743; 5.4872 / 8.9578 / 0.434242 | 6604; 5.2439 / 7.3972 / 0.521816 |
| 9 (all valid) | Last-observed persistence baseline | 6743; 6.7646 / 11.2298 / 0.110854 | 6604; 6.3159 / 9.2684 / 0.249281 |
| 9 (yesterday observed) | Model A | 6612; 6.2956 / 9.2888 / 0.395753 | 6434; 6.6051 / 8.3992 / 0.370467 |
| 9 (yesterday observed) | Model B | 6612; 5.5258 / 8.9035 / 0.444836 | 6434; 5.4047 / 7.5617 / 0.489751 |
| 9 (yesterday observed) | Model C | 6612; 5.4738 / 8.9774 / 0.435589 | 6434; 5.1816 / 7.2850 / 0.526415 |
| 9 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.2562 / 9.6874 / 0.342782 | 6434; 4.1170 / 5.9625 / 0.682746 |
| 9 (yesterday observed) | Last-observed persistence baseline | 6612; 6.7331 / 11.2483 / 0.113926 | 6434; 6.1832 / 9.0698 / 0.265932 |
| 10 (all valid) | Model A | 6743; 6.3114 / 9.2533 / 0.396102 | 6604; 6.6582 / 8.4454 / 0.377416 |
| 10 (all valid) | Model B | 6743; 5.5865 / 8.9211 / 0.438691 | 6604; 5.5135 / 7.7066 / 0.481580 |
| 10 (all valid) | Model C | 6743; 5.5975 / 9.0942 / 0.416695 | 6604; 5.3432 / 7.5479 / 0.502714 |
| 10 (all valid) | Last-observed persistence baseline | 6743; 6.7206 / 11.0350 / 0.141157 | 6604; 6.3109 / 9.1723 / 0.265633 |
| 10 (yesterday observed) | Model A | 6612; 6.3192 / 9.2879 / 0.395663 | 6434; 6.6350 / 8.4111 / 0.369452 |
| 10 (yesterday observed) | Model B | 6612; 5.5876 / 8.9513 / 0.438674 | 6434; 5.4592 / 7.6210 / 0.482344 |
| 10 (yesterday observed) | Model C | 6612; 5.5899 / 9.1173 / 0.417667 | 6434; 5.2816 / 7.4400 / 0.506641 |
| 10 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.2609 / 9.6902 / 0.342175 | 6434; 4.1171 / 5.9647 / 0.682905 |
| 10 (yesterday observed) | Last-observed persistence baseline | 6612; 6.6940 / 11.0556 / 0.143742 | 6434; 6.1705 / 8.9670 / 0.283340 |
| 11 (all valid) | Model A | 6743; 6.3361 / 9.2773 / 0.392620 | 6604; 6.6796 / 8.4499 / 0.377342 |
| 11 (all valid) | Model B | 6743; 5.6515 / 8.9740 / 0.431681 | 6604; 5.5541 / 7.7267 / 0.479371 |
| 11 (all valid) | Model C | 6743; 5.6996 / 9.1986 / 0.402879 | 6604; 5.4244 / 7.6404 / 0.490930 |
| 11 (all valid) | Last-observed persistence baseline | 6743; 6.7028 / 10.9504 / 0.153791 | 6604; 6.2688 / 9.1191 / 0.274819 |
| 11 (yesterday observed) | Model A | 6612; 6.3487 / 9.3184 / 0.391334 | 6434; 6.6587 / 8.4176 / 0.369098 |
| 11 (yesterday observed) | Model B | 6612; 5.6556 / 9.0096 / 0.431006 | 6434; 5.5033 / 7.6456 / 0.479517 |
| 11 (yesterday observed) | Model C | 6612; 5.6951 / 9.2245 / 0.403541 | 6434; 5.3652 / 7.5373 / 0.494155 |
| 11 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.2648 / 9.6933 / 0.341374 | 6434; 4.1175 / 5.9682 / 0.682843 |
| 11 (yesterday observed) | Last-observed persistence baseline | 6612; 6.6838 / 10.9754 / 0.155623 | 6434; 6.1247 / 8.9049 / 0.293934 |
| 12 (all valid) | Model A | 6743; 6.3670 / 9.3248 / 0.384663 | 6604; 6.7310 / 8.4849 / 0.372813 |
| 12 (all valid) | Model B | 6743; 5.7141 / 9.0298 / 0.422986 | 6604; 5.6033 / 7.7532 / 0.476323 |
| 12 (all valid) | Model C | 6743; 5.7779 / 9.2611 / 0.393052 | 6604; 5.4813 / 7.7027 / 0.483123 |
| 12 (all valid) | Last-observed persistence baseline | 6743; 6.7471 / 10.9898 / 0.145310 | 6604; 6.2584 / 9.0962 / 0.279187 |
| 12 (yesterday observed) | Model A | 6612; 6.3809 / 9.3676 / 0.383149 | 6434; 6.7126 / 8.4522 / 0.364563 |
| 12 (yesterday observed) | Model B | 6612; 5.7173 / 9.0659 / 0.422241 | 6434; 5.5589 / 7.6771 / 0.475760 |
| 12 (yesterday observed) | Model C | 6612; 5.7739 / 9.2876 / 0.393634 | 6434; 5.4279 / 7.6064 / 0.485368 |
| 12 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.2638 / 9.6930 / 0.339545 | 6434; 4.1180 / 5.9692 / 0.683068 |
| 12 (yesterday observed) | Last-observed persistence baseline | 6612; 6.7309 / 11.0148 / 0.147130 | 6434; 6.1217 / 8.8790 / 0.298768 |
| 13 (all valid) | Model A | 6743; 6.4211 / 9.3899 / 0.374684 | 6604; 6.7992 / 8.5723 / 0.360300 |
| 13 (all valid) | Model B | 6743; 5.7826 / 9.0769 / 0.415685 | 6604; 5.6638 / 7.7933 / 0.471277 |
| 13 (all valid) | Model C | 6743; 5.8278 / 9.2772 / 0.389615 | 6604; 5.5164 / 7.7132 / 0.482090 |
| 13 (all valid) | Last-observed persistence baseline | 6743; 6.8469 / 11.1230 / 0.122561 | 6604; 6.3345 / 9.1878 / 0.265137 |
| 13 (yesterday observed) | Model A | 6612; 6.4306 / 9.4263 / 0.374001 | 6434; 6.7801 / 8.5377 / 0.352126 |
| 13 (yesterday observed) | Model B | 6612; 5.7834 / 9.1089 / 0.415454 | 6434; 5.6233 / 7.7192 / 0.470397 |
| 13 (yesterday observed) | Model C | 6612; 5.8233 / 9.3018 / 0.390435 | 6434; 5.4659 / 7.6209 / 0.483797 |
| 13 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.2623 / 9.6924 / 0.338162 | 6434; 4.1167 / 5.9680 / 0.683431 |
| 13 (yesterday observed) | Last-observed persistence baseline | 6612; 6.8319 / 11.1456 / 0.124833 | 6434; 6.2030 / 8.9671 / 0.285315 |
| 14 (all valid) | Model A | 6743; 6.5055 / 9.4688 / 0.363051 | 6604; 6.8990 / 8.6685 / 0.346373 |
| 14 (all valid) | Model B | 6743; 5.8335 / 9.1031 / 0.411299 | 6604; 5.7017 / 7.8045 / 0.470172 |
| 14 (all valid) | Model C | 6743; 5.8392 / 9.2480 / 0.392403 | 6604; 5.5108 / 7.6610 / 0.489478 |
| 14 (all valid) | Last-observed persistence baseline | 6743; 6.9684 / 11.2755 / 0.096788 | 6604; 6.4393 / 9.2926 / 0.248861 |
| 14 (yesterday observed) | Model A | 6612; 6.5163 / 9.5036 / 0.362585 | 6434; 6.8810 / 8.6328 / 0.338149 |
| 14 (yesterday observed) | Model B | 6612; 5.8346 / 9.1342 / 0.411180 | 6434; 5.6608 / 7.7320 / 0.469070 |
| 14 (yesterday observed) | Model C | 6612; 5.8363 / 9.2735 / 0.393082 | 6434; 5.4621 / 7.5748 / 0.490439 |
| 14 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.2586 / 9.6904 / 0.337279 | 6434; 4.1133 / 5.9599 / 0.684542 |
| 14 (yesterday observed) | Last-observed persistence baseline | 6612; 6.9545 / 11.3009 / 0.098707 | 6434; 6.3201 / 9.0755 / 0.268533 |
| 15 (all valid) | Model A | 6743; 6.5944 / 9.5945 / 0.344741 | 6604; 6.9731 / 8.7770 / 0.331219 |
| 15 (all valid) | Model B | 6743; 5.8773 / 9.1442 / 0.404807 | 6604; 5.7228 / 7.8037 / 0.471317 |
| 15 (all valid) | Model C | 6743; 5.8303 / 9.2167 / 0.395329 | 6604; 5.4851 / 7.5930 / 0.499486 |
| 15 (all valid) | Last-observed persistence baseline | 6743; 7.1423 / 11.6016 / 0.041915 | 6604; 6.5342 / 9.4462 / 0.225353 |
| 15 (yesterday observed) | Model A | 6612; 6.6064 / 9.6306 / 0.344127 | 6434; 6.9569 / 8.7392 / 0.323131 |
| 15 (yesterday observed) | Model B | 6612; 5.8818 / 9.1779 / 0.404336 | 6434; 5.6856 / 7.7357 / 0.469644 |
| 15 (yesterday observed) | Model C | 6612; 5.8293 / 9.2450 / 0.395593 | 6434; 5.4409 / 7.5146 / 0.499530 |
| 15 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.2554 / 9.6886 / 0.336203 | 6434; 4.1092 / 5.9566 / 0.685543 |
| 15 (yesterday observed) | Last-observed persistence baseline | 6612; 7.1335 / 11.6331 / 0.043020 | 6434; 6.4207 / 9.2386 / 0.243553 |
| 16 (all valid) | Model A | 6743; 6.6841 / 9.7229 / 0.326335 | 6604; 7.0454 / 8.8986 / 0.314784 |
| 16 (all valid) | Model B | 6743; 5.9166 / 9.1894 / 0.398242 | 6604; 5.7276 / 7.8294 / 0.469549 |
| 16 (all valid) | Model C | 6743; 5.8231 / 9.1957 / 0.397417 | 6604; 5.4759 / 7.5603 / 0.505392 |
| 16 (all valid) | Last-observed persistence baseline | 6743; 7.2924 / 11.8717 / -0.004326 | 6604; 6.6871 / 9.6525 / 0.193758 |
| 16 (yesterday observed) | Model A | 6612; 6.6939 / 9.7578 / 0.325930 | 6434; 7.0248 / 8.8559 / 0.307292 |
| 16 (yesterday observed) | Model B | 6612; 5.9232 / 9.2252 / 0.397503 | 6434; 5.6888 / 7.7606 / 0.468056 |
| 16 (yesterday observed) | Model C | 6612; 5.8237 / 9.2266 / 0.397322 | 6434; 5.4339 / 7.4844 / 0.505238 |
| 16 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.2525 / 9.6874 / 0.335623 | 6434; 4.1099 / 5.9652 / 0.685715 |
| 16 (yesterday observed) | Last-observed persistence baseline | 6612; 7.2825 / 11.9074 / -0.003779 | 6434; 6.5659 / 9.4374 / 0.213340 |
| 17 (all valid) | Model A | 6743; 6.7359 / 9.7928 / 0.316052 | 6604; 7.0816 / 8.9517 / 0.307627 |
| 17 (all valid) | Model B | 6743; 5.9189 / 9.1913 / 0.397486 | 6604; 5.7164 / 7.8103 / 0.472939 |
| 17 (all valid) | Model C | 6743; 5.8047 / 9.1509 / 0.402776 | 6604; 5.4747 / 7.5306 / 0.510008 |
| 17 (all valid) | Last-observed persistence baseline | 6743; 7.3299 / 11.9939 / -0.025960 | 6604; 6.7434 / 9.7417 / 0.180032 |
| 17 (yesterday observed) | Model A | 6612; 6.7444 / 9.8251 / 0.316012 | 6434; 7.0544 / 8.9024 / 0.301116 |
| 17 (yesterday observed) | Model B | 6612; 5.9278 / 9.2274 / 0.396698 | 6434; 5.6752 / 7.7398 / 0.471744 |
| 17 (yesterday observed) | Model C | 6612; 5.8079 / 9.1839 / 0.402377 | 6434; 5.4323 / 7.4554 / 0.509846 |
| 17 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.2474 / 9.6841 / 0.335509 | 6434; 4.1084 / 5.9630 / 0.686439 |
| 17 (yesterday observed) | Last-observed persistence baseline | 6612; 7.3207 / 12.0257 / -0.024686 | 6434; 6.6099 / 9.5094 / 0.202560 |
| 18 (all valid) | Model A | 6743; 6.7572 / 9.8186 / 0.312103 | 6604; 7.0619 / 8.9594 / 0.307343 |
| 18 (all valid) | Model B | 6743; 5.9149 / 9.1732 / 0.399569 | 6604; 5.6753 / 7.7679 / 0.479326 |
| 18 (all valid) | Model C | 6743; 5.7959 / 9.0974 / 0.409446 | 6604; 5.4672 / 7.5168 / 0.512442 |
| 18 (all valid) | Last-observed persistence baseline | 6743; 7.3359 / 12.0250 / -0.031796 | 6604; 6.7761 / 9.7264 / 0.183681 |
| 18 (yesterday observed) | Model A | 6612; 6.7633 / 9.8465 / 0.312692 | 6434; 7.0269 / 8.9024 / 0.302074 |
| 18 (yesterday observed) | Model B | 6612; 5.9195 / 9.2055 / 0.399271 | 6434; 5.6288 / 7.6914 / 0.479047 |
| 18 (yesterday observed) | Model C | 6612; 5.7973 / 9.1282 / 0.409307 | 6434; 5.4199 / 7.4341 / 0.513315 |
| 18 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.2410 / 9.6755 / 0.336358 | 6434; 4.1098 / 5.9674 / 0.686409 |
| 18 (yesterday observed) | Last-observed persistence baseline | 6612; 7.3247 / 12.0567 / -0.030486 | 6434; 6.6302 / 9.4827 / 0.208117 |
| 19 (all valid) | Model A | 6743; 6.7532 / 9.7914 / 0.315730 | 6604; 7.0079 / 8.8989 / 0.316845 |
| 19 (all valid) | Model B | 6743; 5.8908 / 9.1239 / 0.405847 | 6604; 5.6123 / 7.6926 / 0.489500 |
| 19 (all valid) | Model C | 6743; 5.7611 / 9.0112 / 0.420445 | 6604; 5.4490 / 7.4885 / 0.516240 |
| 19 (all valid) | Last-observed persistence baseline | 6743; 7.2495 / 11.8858 / -0.008298 | 6604; 6.6324 / 9.4808 / 0.224582 |
| 19 (yesterday observed) | Model A | 6612; 6.7578 / 9.8159 / 0.316788 | 6434; 6.9737 / 8.8399 / 0.312025 |
| 19 (yesterday observed) | Model B | 6612; 5.8929 / 9.1544 / 0.405769 | 6434; 5.5652 / 7.6123 / 0.489836 |
| 19 (yesterday observed) | Model C | 6612; 5.7610 / 9.0390 / 0.420652 | 6434; 5.3998 / 7.4017 / 0.517675 |
| 19 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.2327 / 9.6681 / 0.337207 | 6434; 4.1134 / 5.9714 / 0.686070 |
| 19 (yesterday observed) | Last-observed persistence baseline | 6612; 7.2475 / 11.9318 / -0.009509 | 6434; 6.4813 / 9.2335 / 0.249392 |
| 20 (all valid) | Model A | 6743; 6.7086 / 9.6919 / 0.329328 | 6604; 6.9321 / 8.7901 / 0.333445 |
| 20 (all valid) | Model B | 6743; 5.8601 / 9.0377 / 0.416815 | 6604; 5.5532 / 7.6008 / 0.501605 |
| 20 (all valid) | Model C | 6743; 5.7163 / 8.8880 / 0.435977 | 6604; 5.4209 / 7.4368 / 0.522881 |
| 20 (all valid) | Last-observed persistence baseline | 6743; 6.9371 / 11.4958 / 0.056432 | 6604; 6.3098 / 9.0236 / 0.297551 |
| 20 (yesterday observed) | Model A | 6612; 6.7055 / 9.7108 / 0.331089 | 6434; 6.8941 / 8.7269 / 0.329482 |
| 20 (yesterday observed) | Model B | 6612; 5.8598 / 9.0665 / 0.416907 | 6434; 5.5048 / 7.5182 / 0.502346 |
| 20 (yesterday observed) | Model C | 6612; 5.7144 / 8.9141 / 0.436340 | 6434; 5.3689 / 7.3457 / 0.524928 |
| 20 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.2236 / 9.6582 / 0.338315 | 6434; 4.1140 / 5.9723 / 0.685962 |
| 20 (yesterday observed) | Last-observed persistence baseline | 6612; 6.9343 / 11.5427 / 0.054897 | 6434; 6.1430 / 8.7336 / 0.328437 |
| 21 (all valid) | Model A | 6743; 6.6199 / 9.5553 / 0.347564 | 6604; 6.8160 / 8.6418 / 0.356110 |
| 21 (all valid) | Model B | 6743; 5.7986 / 8.9351 / 0.429499 | 6604; 5.4820 / 7.4931 / 0.515916 |
| 21 (all valid) | Model C | 6743; 5.6354 / 8.7503 / 0.452857 | 6604; 5.3562 / 7.3279 / 0.537020 |
| 21 (all valid) | Last-observed persistence baseline | 6743; 6.5027 / 10.9227 / 0.147466 | 6604; 5.8296 / 8.3717 / 0.395737 |
| 21 (yesterday observed) | Model A | 6612; 6.6063 / 9.5673 / 0.350154 | 6434; 6.7784 / 8.5769 / 0.352697 |
| 21 (yesterday observed) | Model B | 6612; 5.7946 / 8.9604 / 0.429989 | 6434; 5.4285 / 7.4045 / 0.517572 |
| 21 (yesterday observed) | Model C | 6612; 5.6288 / 8.7724 / 0.453660 | 6434; 5.2968 / 7.2255 / 0.540607 |
| 21 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.2080 / 9.6332 / 0.341168 | 6434; 4.1138 / 5.9744 / 0.685924 |
| 21 (yesterday observed) | Last-observed persistence baseline | 6612; 6.4940 / 10.9640 / 0.146566 | 6434; 5.6517 / 8.0432 / 0.430756 |
| 22 (all valid) | Model A | 6743; 6.5128 / 9.4075 / 0.367163 | 6604; 6.6967 / 8.4761 / 0.381181 |
| 22 (all valid) | Model B | 6743; 5.7258 / 8.8147 / 0.444402 | 6604; 5.4030 / 7.3581 / 0.533654 |
| 22 (all valid) | Model C | 6743; 5.5308 / 8.5955 / 0.471691 | 6604; 5.2384 / 7.1414 / 0.560729 |
| 22 (all valid) | Last-observed persistence baseline | 6743; 5.9595 / 10.2016 / 0.255815 | 6604; 5.2356 / 7.6081 / 0.501435 |
| 22 (yesterday observed) | Model A | 6612; 6.4895 / 9.4087 / 0.371101 | 6434; 6.6596 / 8.4088 / 0.378452 |
| 22 (yesterday observed) | Model B | 6612; 5.7144 / 8.8307 / 0.445988 | 6434; 5.3476 / 7.2648 / 0.536068 |
| 22 (yesterday observed) | Model C | 6612; 5.5171 / 8.6076 / 0.473632 | 6434; 5.1712 / 7.0279 / 0.565825 |
| 22 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.1935 / 9.6126 / 0.343548 | 6434; 4.1141 / 5.9747 / 0.686210 |
| 22 (yesterday observed) | Last-observed persistence baseline | 6612; 5.9382 / 10.2299 / 0.256520 | 6434; 5.0450 / 7.2288 / 0.540651 |
| 23 (all valid) | Model A | 6744; 6.4455 / 9.3081 / 0.380100 | 6604; 6.6119 / 8.3540 / 0.399541 |
| 23 (all valid) | Model B | 6744; 5.6832 / 8.7463 / 0.452668 | 6604; 5.3340 / 7.2456 / 0.548312 |
| 23 (all valid) | Model C | 6744; 5.4502 / 8.4997 / 0.483097 | 6604; 5.0990 / 6.9465 / 0.584837 |
| 23 (all valid) | Last-observed persistence baseline | 6744; 5.4645 / 9.6242 / 0.337291 | 6604; 4.6575 / 6.8990 / 0.590489 |
| 23 (yesterday observed) | Model A | 6612; 6.4154 / 9.2989 / 0.385400 | 6434; 6.5721 / 8.2808 / 0.397903 |
| 23 (yesterday observed) | Model B | 6612; 5.6632 / 8.7524 / 0.455522 | 6434; 5.2769 / 7.1447 / 0.551780 |
| 23 (yesterday observed) | Model C | 6612; 5.4291 / 8.5006 / 0.486398 | 6434; 5.0223 / 6.8165 / 0.592022 |
| 23 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6612; 5.1632 / 9.4724 / 0.362249 | 6434; 4.1126 / 5.9736 / 0.686678 |
| 23 (yesterday observed) | Last-observed persistence baseline | 6612; 5.4331 / 9.6448 / 0.338831 | 6434; 4.4411 / 6.4148 / 0.638682 |
| 24 (all valid) | Model A | 6745; 6.4394 / 9.2760 / 0.384170 | 6604; 6.6202 / 8.3304 / 0.403524 |
| 24 (all valid) | Model B | 6745; 5.6828 / 8.7231 / 0.455404 | 6604; 5.3274 / 7.2055 / 0.553735 |
| 24 (all valid) | Model C | 6745; 5.4316 / 8.4674 / 0.486856 | 6604; 5.0228 / 6.8376 / 0.598146 |
| 24 (all valid) | Last-observed persistence baseline | 6745; 5.1693 / 9.2777 / 0.383950 | 6604; 4.3369 / 6.4867 / 0.638336 |
| 24 (yesterday observed) | Model A | 6613; 6.4038 / 9.2578 / 0.390627 | 6434; 6.5725 / 8.2488 / 0.403144 |
| 24 (yesterday observed) | Model B | 6613; 5.6545 / 8.7215 / 0.459183 | 6434; 5.2627 / 7.0920 / 0.558820 |
| 24 (yesterday observed) | Model C | 6613; 5.3975 / 8.4567 / 0.491527 | 6434; 4.9346 / 6.6865 / 0.607821 |
| 24 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 6613; 5.1254 / 9.2839 / 0.387178 | 6434; 4.1108 / 5.9725 / 0.687111 |
| 24 (yesterday observed) | Last-observed persistence baseline | 6613; 5.1254 / 9.2839 / 0.387178 | 6434; 4.1108 / 5.9725 / 0.687111 |

## Horizon-group metrics

| Scope | Method / sample scope | Validation: n; MAE / RMSE / R^2 | Test: n; MAE / RMSE / R^2 |
|---|---|---:|---:|
| 1-6 (all valid) | Model A | 40458; 5.0426 / 8.1782 / 0.533920 | 39624; 5.1335 / 6.9426 / 0.576660 |
| 1-6 (all valid) | Model B | 40458; 4.4309 / 7.8705 / 0.568338 | 39624; 4.2631 / 6.3754 / 0.643012 |
| 1-6 (all valid) | Model C | 40458; 4.4216 / 7.7840 / 0.577768 | 39624; 4.1786 / 6.1086 / 0.672265 |
| 1-6 (all valid) | Last-observed persistence baseline | 40458; 5.1594 / 9.7330 / 0.339860 | 39624; 4.9668 / 7.6160 / 0.490564 |
| 1-6 (yesterday observed) | Model A | 39666; 5.0303 / 8.1960 / 0.534927 | 38607; 5.0971 / 6.8826 / 0.575097 |
| 1-6 (yesterday observed) | Model B | 39666; 4.4171 / 7.8918 / 0.568810 | 38607; 4.2058 / 6.2766 / 0.646625 |
| 1-6 (yesterday observed) | Model C | 39666; 4.4046 / 7.8026 / 0.578498 | 38607; 4.1234 / 6.0058 / 0.676458 |
| 1-6 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 39666; 5.2663 / 9.7184 / 0.346104 | 38607; 4.1122 / 5.9437 / 0.683115 |
| 1-6 (yesterday observed) | Last-observed persistence baseline | 39666; 5.1211 / 9.7217 / 0.345662 | 38607; 4.8699 / 7.4537 / 0.501652 |
| 7-12 (all valid) | Model A | 40458; 6.2987 / 9.2665 / 0.394236 | 39624; 6.6354 / 8.4267 / 0.379495 |
| 7-12 (all valid) | Model B | 40458; 5.5577 / 8.9066 / 0.440379 | 39624; 5.4629 / 7.6509 / 0.488497 |
| 7-12 (all valid) | Model C | 40458; 5.5317 / 9.0078 / 0.427584 | 39624; 5.2666 / 7.4398 / 0.516329 |
| 7-12 (all valid) | Last-observed persistence baseline | 40458; 6.7452 / 11.1753 / 0.118970 | 39624; 6.3162 / 9.2332 / 0.255036 |
| 7-12 (yesterday observed) | Model A | 39672; 6.3014 / 9.2967 / 0.394373 | 38604; 6.6105 / 8.3900 / 0.371894 |
| 7-12 (yesterday observed) | Model B | 39672; 5.5532 / 8.9340 / 0.440717 | 38604; 5.4083 / 7.5632 / 0.489594 |
| 7-12 (yesterday observed) | Model C | 39672; 5.5208 / 9.0295 / 0.428695 | 38604; 5.2054 / 7.3322 / 0.520295 |
| 7-12 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 39672; 5.2579 / 9.6889 / 0.342204 | 38604; 4.1162 / 5.9602 / 0.683018 |
| 7-12 (yesterday observed) | Last-observed persistence baseline | 39672; 6.7137 / 11.1892 / 0.122709 | 38604; 6.1825 / 9.0319 / 0.272114 |
| 13-24 (all valid) | Model A | 80919; 6.5981 / 9.5700 / 0.346753 | 79248; 6.8787 / 8.6959 / 0.346572 |
| 13-24 (all valid) | Model B | 80919; 5.8238 / 9.0231 / 0.419281 | 79248; 5.5766 / 7.6204 / 0.498208 |
| 13-24 (all valid) | Model C | 80919; 5.7038 / 8.9545 / 0.428082 | 79248; 5.3764 / 7.4010 / 0.526684 |
| 13-24 (all valid) | Last-observed persistence baseline | 80919; 6.6831 / 11.1443 / 0.114156 | 79248; 6.0430 / 8.8111 / 0.329141 |
| 13-24 (yesterday observed) | Model A | 79345; 6.5944 / 9.5895 / 0.348372 | 77208; 6.8479 / 8.6406 / 0.341524 |
| 13-24 (yesterday observed) | Model B | 79345; 5.8208 / 9.0488 / 0.419785 | 77208; 5.5290 / 7.5383 / 0.498808 |
| 13-24 (yesterday observed) | Model C | 79345; 5.6971 / 8.9758 / 0.429113 | 77208; 5.3207 / 7.3047 / 0.529388 |
| 13-24 (yesterday observed) | Same-hour-yesterday baseline (observed only) | 79345; 5.2220 / 9.6213 / 0.344048 | 77208; 4.1122 / 5.9683 / 0.685841 |
| 13-24 (yesterday observed) | Last-observed persistence baseline | 79345; 6.6683 / 11.1755 / 0.115007 | 77208; 5.8852 / 8.5286 / 0.358478 |

## Definitions and evaluation details

- MAE = mean(|y - yhat|).
- RMSE = sqrt(mean((y - yhat)^2)).
- R^2 = 1 - sum((y - yhat)^2) / sum((y - mean(y))^2), where mean(y) is calculated from valid targets in the same split and scope. R^2 can be negative when the forecast is worse than predicting that mean.
- Model predictions and targets are in original ug/m3; only saved masked-valid targets are scored. Metrics use identical samples for variants and paired baselines within each scope/subset.
- Same-hour-yesterday values and observation flags were independently checked against `data/processed/stages/stage1_raw_with_nan.csv`; saved flags matched exactly, and values matched within 1e-3 ug/m3.
- Last-observed persistence is computed from the same raw file as the most recent non-NaN PM2.5 at or before the forecast origin (target timestamp minus horizon step).
- The summary MAE/RMSE checks for A/B/C validation and test all passed with differences below 1e-3.
- Seeds 43 and 44 were not present, so three-seed mean and standard deviation are unavailable. `results/phase2_seeds/` and `results/phase2_weather/` were absent.
- Negative R^2 values occur for 51 method/split/scope rows; see the tables and CSV for each value.
