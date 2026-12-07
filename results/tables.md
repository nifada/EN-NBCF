## Table 5. Hybrid variant

| Method | Neighbors | Rule | MAE | RMSE | K chosen per fold |
| --- | --- | --- | --- | --- | --- |
| NBCF | All | M | 0.8865 ± 0.0062 | 1.2990 ± 0.0064 | (all, all), (all, all), (all, all), (all, all), (all, all) |
| NBCF + E | All | E | 0.8541 ± 0.0050 | 1.0449 ± 0.0051 | (all, all), (all, all), (all, all), (all, all), (all, all) |
| N-NBCF + PCC | PCC | M | 0.8867 ± 0.0161 | 1.2338 ± 0.0126 | (20, 1), (20, 1), (1, 1), (1, 1), (30, 1) |
| N-NBCF + PCC + E | PCC | E | 0.8248 ± 0.0078 | 1.0335 ± 0.0089 | (40, 1), (75, 1), (100, 1), (75, 1), (75, 1) |
| N-NBCF + ACos | ACos | M | 0.9012 ± 0.0042 | 1.2447 ± 0.0060 | (1, 1), (1, 1), (1, 1), (1, 1), (1, 1) |
| N-NBCF + ACos + E | ACos | E | 0.8173 ± 0.0057 | 1.0233 ± 0.0111 | (75, 1), (40, 10), (75, 1), (50, 1), (50, 1) |
| N-NBCF + ITR | ITR | M | 0.7920 ± 0.0089 | 1.1376 ± 0.0071 | (1, 1), (1, 1), (1, 1), (1, 1), (1, 1) |
| N-NBCF + IPWR | IPWR | M | 0.7991 ± 0.0080 | 1.1416 ± 0.0070 | (1, 1), (1, 1), (1, 1), (1, 1), (1, 1) |
| EN-NBCF + ITR | ITR | E | 0.7718 ± 0.0052 | 0.9681 ± 0.0069 | (10, 10), (5, 5), (10, 10), (10, 5), (5, 5) |
| EN-NBCF + IPWR | IPWR | E | 0.7752 ± 0.0036 | 0.9714 ± 0.0043 | (10, 10), (10, 5), (10, 5), (10, 10), (10, 10) |

## Table 6. UB variant

| Method | Neighbors | Rule | MAE | RMSE | K chosen per fold |
| --- | --- | --- | --- | --- | --- |
| NBCF | All | M | 1.1268 ± 0.0141 | 1.5771 ± 0.0170 | all, all, all, all, all |
| NBCF + E | All | E | 1.1106 ± 0.0141 | 1.5460 ± 0.0178 | all, all, all, all, all |
| N-NBCF + PCC | PCC | M | 0.9293 ± 0.0103 | 1.2674 ± 0.0132 | 1, 1, 1, 1, 1 |
| N-NBCF + PCC + E | PCC | E | 0.8726 ± 0.0091 | 1.1029 ± 0.0101 | 1, 1, 1, 1, 1 |
| N-NBCF + ACos | ACos | M | 0.9235 ± 0.0074 | 1.2656 ± 0.0116 | 1, 1, 1, 1, 1 |
| N-NBCF + ACos + E | ACos | E | 0.8616 ± 0.0059 | 1.0908 ± 0.0089 | 1, 1, 1, 1, 1 |
| N-NBCF + ITR | ITR | M | 0.8475 ± 0.0064 | 1.1923 ± 0.0068 | 1, 1, 1, 1, 1 |
| N-NBCF + IPWR | IPWR | M | 0.8538 ± 0.0070 | 1.1994 ± 0.0068 | 1, 1, 1, 1, 1 |
| EN-NBCF + ITR | ITR | E | 0.8106 ± 0.0069 | 1.0349 ± 0.0084 | 1, 1, 1, 1, 1 |
| EN-NBCF + IPWR | IPWR | E | 0.8149 ± 0.0044 | 1.0411 ± 0.0061 | 1, 1, 1, 1, 1 |

## Table 6. IB variant

| Method | Neighbors | Rule | MAE | RMSE | K chosen per fold |
| --- | --- | --- | --- | --- | --- |
| NBCF | All | M | 1.0982 ± 0.0096 | 1.5644 ± 0.0105 | all, all, all, all, all |
| NBCF + E | All | E | 1.0773 ± 0.0110 | 1.5233 ± 0.0120 | all, all, all, all, all |
| N-NBCF + PCC | PCC | M | 0.9233 ± 0.0076 | 1.2809 ± 0.0078 | 1, 1, 1, 1, 1 |
| N-NBCF + PCC + E | PCC | E | 0.8846 ± 0.0044 | 1.1246 ± 0.0052 | 1, 1, 1, 1, 1 |
| N-NBCF + ACos | ACos | M | 0.9279 ± 0.0032 | 1.2891 ± 0.0046 | 1, 1, 1, 1, 1 |
| N-NBCF + ACos + E | ACos | E | 0.8790 ± 0.0040 | 1.1191 ± 0.0048 | 1, 1, 1, 1, 1 |
| N-NBCF + ITR | ITR | M | 0.8683 ± 0.0079 | 1.2329 ± 0.0069 | 1, 1, 1, 1, 1 |
| N-NBCF + IPWR | IPWR | M | 0.8803 ± 0.0065 | 1.2434 ± 0.0063 | 1, 1, 1, 1, 1 |
| EN-NBCF + ITR | ITR | E | 0.8311 ± 0.0046 | 1.0552 ± 0.0044 | 1, 1, 1, 1, 1 |
| EN-NBCF + IPWR | IPWR | E | 0.8374 ± 0.0057 | 1.0617 ± 0.0065 | 1, 1, 1, 1, 1 |

## Paired t-tests: EN-NBCF + ITR against the other methods (Hybrid)

| Compared with | MAE p | RMSE p |
| --- | --- | --- |
| NBCF | 5.88e-06 | 7.59e-08 |
| NBCF + E | 3.25e-07 | 3.05e-07 |
| N-NBCF + PCC | 7.17e-05 | 5.66e-07 |
| N-NBCF + PCC + E | 1.66e-05 | 2.33e-05 |
| N-NBCF + ACos | 1.19e-07 | 3.82e-09 |
| N-NBCF + ACos + E | 3.84e-06 | 8.03e-05 |
| N-NBCF + ITR | 5.81e-03 | 1.00e-06 |
| N-NBCF + IPWR | 7.21e-04 | 4.87e-07 |
| EN-NBCF + IPWR | 3.74e-02 | 1.48e-01 |

## Paired t-tests: expected value (E) against maximum posterior (M), Hybrid

| Neighbors | MAE p | RMSE p |
| --- | --- | --- |
| All (NBCF) | 6.75e-04 | 9.36e-08 |
| PCC | 2.89e-04 | 2.01e-07 |
| ACos | 2.02e-06 | 1.51e-07 |
| ITR | 5.81e-03 | 1.00e-06 |
| IPWR | 1.23e-03 | 5.25e-07 |
