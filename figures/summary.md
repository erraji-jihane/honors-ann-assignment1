| label noise | regularization | final train acc | final test acc | acc on corrupted samples | epochs to 99% train acc |
|---|---|---|---|---|---|
| true labels | none | 1.000 ± 0.000 | 0.646 ± 0.003 | n/a | 21 (3/3 runs) |
| true labels | dropout | 1.000 ± 0.000 | 0.704 ± 0.003 | n/a | 36 (3/3 runs) |
| true labels | l2 | 1.000 ± 0.000 | 0.644 ± 0.001 | n/a | 21 (3/3 runs) |
| true labels | both | 1.000 ± 0.000 | 0.707 ± 0.003 | n/a | 37 (3/3 runs) |
| 50% corrupted | none | 1.000 ± 0.000 | 0.361 ± 0.003 | 1.000 | 32 (3/3 runs) |
| 50% corrupted | dropout | 1.000 ± 0.000 | 0.431 ± 0.004 | 1.000 | 54 (3/3 runs) |
| 50% corrupted | l2 | 1.000 ± 0.000 | 0.361 ± 0.004 | 1.000 | 32 (3/3 runs) |
| 50% corrupted | both | 1.000 ± 0.000 | 0.430 ± 0.006 | 1.000 | 56 (3/3 runs) |
| random labels | none | 1.000 ± 0.000 | 0.094 ± 0.000 | 1.000 | 39 (3/3 runs) |
| random labels | dropout | 1.000 ± 0.000 | 0.095 ± 0.004 | 1.000 | 68 (3/3 runs) |
| random labels | l2 | 1.000 ± 0.000 | 0.096 ± 0.002 | 1.000 | 41 (3/3 runs) |
| random labels | both | 1.000 ± 0.000 | 0.096 ± 0.002 | 1.000 | 73 (3/3 runs) |
