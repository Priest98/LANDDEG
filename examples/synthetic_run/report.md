# Land degradation hazard report

Data: `synthetic_samples.csv` (60 samples). Method: Weighted additive land degradation hazard index. Weights: from method file.

## Data checks

All checks passed.

## Degradation classes

| class | samples | percent |
| --- | --- | --- |
| Slightly Degraded | 7 | 11.7 |
| Moderately Degraded | 23 | 38.3 |
| Highly Degraded | 28 | 46.7 |
| Very Highly Degraded | 2 | 3.3 |

Mean Degradation Index: 0.480 (SD 0.168).

![classes](figures/class_distribution.png)

## Spatial pattern

Moran's I = 0.256 (expected -0.017 under randomness), z = 3.19; degradation is significantly clustered (p = 0.002). Neighbours within 75 km, inverse-distance weights, 999 permutations.

![map](figures/degradation_map.png)

## By land use

| land_use | samples | mean | median | sd |
| --- | --- | --- | --- | --- |
| Grazing land | 12 | 0.603 | 0.59 | 0.097 |
| Cultivated | 24 | 0.526 | 0.542 | 0.144 |
| Fallow | 12 | 0.422 | 0.422 | 0.119 |
| Forest/woodland | 12 | 0.322 | 0.306 | 0.178 |

Kruskal-Wallis H = 19.86, p = 0.0002: groups differ significantly in Degradation Index.

![groups](figures/by_land_use.png)

## What drives degradation

Each indicator's share of the total Degradation Index: weight x (1 - score), averaged over samples. The top rows are where soil management would recover the most quality.

| indicator | weight | mean_score | share_of_degradation_% |
| --- | --- | --- | --- |
| Organic carbon | 0.15 | 0.438 | 17.57 |
| Total nitrogen | 0.1 | 0.335 | 13.86 |
| Available P (Bray-1) | 0.1 | 0.43 | 11.88 |
| Base saturation | 0.1 | 0.474 | 10.95 |
| Sand | 0.1 | 0.483 | 10.78 |
| CEC | 0.1 | 0.489 | 10.64 |
| Bulk density | 0.1 | 0.588 | 8.58 |
| Slope | 0.1 | 0.661 | 7.07 |
| Exchangeable K | 0.05 | 0.467 | 5.55 |
| pH (water) | 0.1 | 0.851 | 3.11 |

![drivers](figures/drivers.png)

## Weights used

| indicator | weight |
| --- | --- |
| Organic carbon | 0.15 |
| Total nitrogen | 0.1 |
| Available P (Bray-1) | 0.1 |
| CEC | 0.1 |
| Exchangeable K | 0.05 |
| Base saturation | 0.1 |
| pH (water) | 0.1 |
| Bulk density | 0.1 |
| Sand | 0.1 |
| Slope | 0.1 |

## Descriptive statistics

| indicator | count | mean | std | min | max | cv_% |
| --- | --- | --- | --- | --- | --- | --- |
| Organic carbon | 60 | 1.1 | 0.378 | 0.32 | 2.11 | 34.34 |
| Total nitrogen | 60 | 0.1 | 0.034 | 0.03 | 0.196 | 34.41 |
| Available P (Bray-1) | 60 | 10.34 | 3.9 | 3.9 | 21.7 | 37.73 |
| CEC | 60 | 8.87 | 1.96 | 4.48 | 13.77 | 22.13 |
| Exchangeable K | 60 | 0.334 | 0.117 | 0.1 | 0.59 | 35.1 |
| Base saturation | 60 | 56.3 | 10.86 | 29.3 | 81.3 | 19.29 |
| pH (water) | 60 | 5.91 | 0.411 | 5.28 | 6.87 | 6.96 |
| Bulk density | 60 | 1.48 | 0.097 | 1.25 | 1.68 | 6.51 |
| Sand | 60 | 70.68 | 8.41 | 54.2 | 89.2 | 11.9 |
| Slope | 60 | 6.6 | 4.72 | 0.7 | 21.4 | 71.54 |
