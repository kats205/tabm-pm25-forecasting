# House 16H · TabM-32

Test RMSE (lower is better). Each row uses the same seed and tuned config as upstream.

| Seed | Upstream RMSE | Reproduced RMSE | Relative difference | Model timer |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 29,876.045 | 30,003.689 | 0.427% | 0:01:30.146251 |
| 1 | 30,187.689 | 29,973.402 | 0.710% | 0:01:26.408735 |
| 2 | 30,030.149 | 30,031.695 | 0.005% | 0:01:12.921707 |

- Local runs (n=3): 30,002.929 ± 29.154.
- Same seeds upstream: 30,031.294 ± 155.825. Difference of means: 0.094%.
- All upstream seeds (n=15): 30,038.298 ± 96.720. Difference of means: 0.118%.
- Spread is sample standard deviation. The timer is the time field in report.json.
- All local RMSE values were checked against saved predictions for train, validation and test.
