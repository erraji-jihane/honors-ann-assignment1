| label noise | regularization | final train acc | final test acc | acc on corrupted samples | epochs to 99% train acc |
|---|---|---|---|---|---|
| true labels | none | 0.586 ± 0.000 | 0.463 ± 0.000 | n/a | never (0/1) |
| true labels | dropout | 0.512 ± 0.000 | 0.449 ± 0.000 | n/a | never (0/1) |
| true labels | l2 | 0.586 ± 0.000 | 0.465 ± 0.000 | n/a | never (0/1) |
| true labels | both | 0.517 ± 0.000 | 0.450 ± 0.000 | n/a | never (0/1) |
| 50% corrupted | none | 0.294 ± 0.000 | 0.326 ± 0.000 | 0.146 | never (0/1) |
| 50% corrupted | dropout | 0.263 ± 0.000 | 0.329 ± 0.000 | 0.127 | never (0/1) |
| 50% corrupted | l2 | 0.289 ± 0.000 | 0.323 ± 0.000 | 0.142 | never (0/1) |
| 50% corrupted | both | 0.260 ± 0.000 | 0.326 ± 0.000 | 0.125 | never (0/1) |
| random labels | none | 0.185 ± 0.000 | 0.068 ± 0.000 | 0.189 | never (0/1) |
| random labels | dropout | 0.166 ± 0.000 | 0.076 ± 0.000 | 0.165 | never (0/1) |
| random labels | l2 | 0.183 ± 0.000 | 0.067 ± 0.000 | 0.187 | never (0/1) |
| random labels | both | 0.160 ± 0.000 | 0.075 ± 0.000 | 0.161 | never (0/1) |
