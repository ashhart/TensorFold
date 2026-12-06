# LoopCD-Hidden eval 20261205-190057

new `loopcd-build/tensorfold-native` (cdbafef93029), old `base-build/tensorfold-native` (34e2868c5ebf); FP4-Local, greedy, think max 3072

- I0 (info) new T=2 == committed pre-rebase T=2 refs: **PASS** (informational) (11 cells, 2816 tokens, differ 0)
- I0b (info) base T=2 == committed pre-rebase T=2 refs: **PASS** (informational) (11 cells, 2816 tokens, differ 0)
- I0c new T=2 (no flag) == base T=2: **PASS** (11 cells, 2816 tokens, differ 0)
- I2 new T=3 (no flag) == base T=3: **PASS** (11 cells, 2816 tokens, differ 0)
- I3 new T=3 omega 0 == base T=3: **PASS** (11 cells, 2816 tokens, differ 0)
- I5 new T=3 omega 0 no-drafts == base T=3 no-drafts: **PASS** (11 cells, 2816 tokens, differ 0)
- I6 omega 0.15 drafts == omega 0.15 no-drafts: **PASS** (11 cells, 2816 tokens, differ 0)
- I8 control: omega 0.15 differs from omega 0: **PASS** (11 cells, 2816 tokens, differ 9)
- I9 T=2 omega 0.15: ref first == ref prev: **PASS** (11 cells, 2816 tokens, differ 0)
- I10 ref first at T=3: drafts == no-drafts: **PASS** (11 cells, 2816 tokens, differ 0)
- I11 control: T=3 ref first differs from ref prev: **PASS** (11 cells, 2816 tokens, differ 9)

| config | slice | n | accuracy | mean tok | distinct-2 | loop | truncated | decode tok/s | == same-T omega 0 |
|---|---|---|---|---|---|---|---|---|---|
| T3 w0 | all | 39 | 0.97 | 307 | 0.6945 | 0.00 | 0.05 | 45.07 | 39 |
| T3 w0 | math/nothink | 10 | 0.90 | 642.4 | 0.4696 | 0.00 | 0.20 | 45.79 | 10 |
| T3 w0 | math/think | 10 | 1.00 | 457.4 | 0.545 | 0.00 | 0.00 | 42.13 | 10 |
| T3 w0 | qa/nothink | 8 | 1.00 | 6.6 | 1.0 | 0.00 | 0.00 | None | 8 |
| T3 w0 | code/nothink | 5 | 1.00 | 85.6 | 0.8291 | 0.00 | 0.00 | 46.84 | 5 |
| T3 w0 | code/think | 2 | 1.00 | 184 | 0.8074 | 0.00 | 0.00 | 42.58 | 2 |
| T3 w0 | json/nothink | 4 | 1.00 | 31.5 | 0.7944 | 0.00 | 0.00 | None | 4 |
| T3 w0.1 | all | 39 | 0.95 | 308.5 | 0.6938 | 0.00 | 0.05 | 47.2 | 21 |
| T3 w0.1 | math/nothink | 10 | 0.80 | 655.3 | 0.4704 | 0.00 | 0.20 | 49.28 | 3 |
| T3 w0.1 | math/think | 10 | 1.00 | 452.6 | 0.5439 | 0.00 | 0.00 | 45.15 | 2 |
| T3 w0.1 | qa/nothink | 8 | 1.00 | 6.6 | 1.0 | 0.00 | 0.00 | None | 8 |
| T3 w0.1 | code/nothink | 5 | 1.00 | 86.2 | 0.8338 | 0.00 | 0.00 | 53.35 | 4 |
| T3 w0.1 | code/think | 2 | 1.00 | 171.5 | 0.7851 | 0.00 | 0.00 | 48.0 | 0 |
| T3 w0.1 | json/nothink | 4 | 1.00 | 31.5 | 0.7944 | 0.00 | 0.00 | None | 4 |
| T3 w0.15 | all | 39 | 0.97 | 299.9 | 0.6931 | 0.00 | 0.03 | 48.29 | 20 |
| T3 w0.15 | math/nothink | 10 | 0.90 | 628.3 | 0.4661 | 0.00 | 0.10 | 49.16 | 2 |
| T3 w0.15 | math/think | 10 | 1.00 | 446.2 | 0.5454 | 0.00 | 0.00 | 45.26 | 3 |
| T3 w0.15 | qa/nothink | 8 | 1.00 | 6.6 | 1.0 | 0.00 | 0.00 | None | 7 |
| T3 w0.15 | code/nothink | 5 | 1.00 | 86.2 | 0.8338 | 0.00 | 0.00 | 54.14 | 4 |
| T3 w0.15 | code/think | 2 | 1.00 | 171.5 | 0.7851 | 0.00 | 0.00 | 49.01 | 0 |
| T3 w0.15 | json/nothink | 4 | 1.00 | 31.5 | 0.7944 | 0.00 | 0.00 | None | 4 |
| T3 w0.25 | all | 39 | 0.97 | 303.4 | 0.695 | 0.00 | 0.03 | 48.49 | 16 |
| T3 w0.25 | math/nothink | 10 | 0.90 | 646.2 | 0.4659 | 0.00 | 0.10 | 48.29 | 2 |
| T3 w0.25 | math/think | 10 | 1.00 | 443.1 | 0.5438 | 0.00 | 0.00 | 46.43 | 0 |
| T3 w0.25 | qa/nothink | 8 | 1.00 | 6.6 | 1.0 | 0.00 | 0.00 | None | 7 |
| T3 w0.25 | code/nothink | 5 | 1.00 | 86.2 | 0.8338 | 0.00 | 0.00 | 54.05 | 4 |
| T3 w0.25 | code/think | 2 | 1.00 | 171.5 | 0.7851 | 0.00 | 0.00 | 49.65 | 0 |
| T3 w0.25 | json/nothink | 4 | 1.00 | 28.5 | 0.8171 | 0.00 | 0.00 | None | 3 |
| T3 w0.1 first | all | 39 | 1.00 | 302.7 | 0.6922 | 0.00 | 0.00 | 47.83 | 20 |
| T3 w0.1 first | math/nothink | 10 | 1.00 | 622.7 | 0.4672 | 0.00 | 0.00 | 49.59 | 2 |
| T3 w0.1 first | math/think | 10 | 1.00 | 462 | 0.5376 | 0.00 | 0.00 | 45.17 | 3 |
| T3 w0.1 first | qa/nothink | 8 | 1.00 | 6.5 | 1.0 | 0.00 | 0.00 | None | 7 |
| T3 w0.1 first | code/nothink | 5 | 1.00 | 86.2 | 0.8338 | 0.00 | 0.00 | 54.48 | 4 |
| T3 w0.1 first | code/think | 2 | 1.00 | 175 | 0.7998 | 0.00 | 0.00 | 49.89 | 1 |
| T3 w0.1 first | json/nothink | 4 | 1.00 | 31.5 | 0.7944 | 0.00 | 0.00 | None | 3 |
| T3 w0.15 first | all | 39 | 1.00 | 303.8 | 0.6915 | 0.00 | 0.00 | 48.07 | 18 |
| T3 w0.15 first | math/nothink | 10 | 1.00 | 633.2 | 0.4619 | 0.00 | 0.00 | 48.55 | 2 |
| T3 w0.15 first | math/think | 10 | 1.00 | 454.9 | 0.5404 | 0.00 | 0.00 | 45.22 | 2 |
| T3 w0.15 first | qa/nothink | 8 | 1.00 | 6.5 | 1.0 | 0.00 | 0.00 | None | 7 |
| T3 w0.15 first | code/nothink | 5 | 1.00 | 86.2 | 0.8338 | 0.00 | 0.00 | 54.32 | 4 |
| T3 w0.15 first | code/think | 2 | 1.00 | 180 | 0.799 | 0.00 | 0.00 | 47.53 | 0 |
| T3 w0.15 first | json/nothink | 4 | 1.00 | 31.5 | 0.7944 | 0.00 | 0.00 | None | 3 |
| T3 w0.25 first | all | 39 | 1.00 | 290.5 | 0.6972 | 0.00 | 0.00 | 48.5 | 16 |
| T3 w0.25 first | math/nothink | 10 | 1.00 | 601.7 | 0.4681 | 0.00 | 0.00 | 49.18 | 2 |
| T3 w0.25 first | math/think | 10 | 1.00 | 439.1 | 0.5424 | 0.00 | 0.00 | 45.33 | 2 |
| T3 w0.25 first | qa/nothink | 8 | 1.00 | 6.5 | 1.0 | 0.00 | 0.00 | None | 7 |
| T3 w0.25 first | code/nothink | 5 | 1.00 | 82.8 | 0.8497 | 0.00 | 0.00 | 54.92 | 3 |
| T3 w0.25 first | code/think | 2 | 1.00 | 171.5 | 0.7851 | 0.00 | 0.00 | 49.78 | 0 |
| T3 w0.25 first | json/nothink | 4 | 1.00 | 28.5 | 0.8171 | 0.00 | 0.00 | None | 2 |
| T4 w0 | all | 39 | 0.95 | 318.2 | 0.6935 | 0.00 | 0.05 | 39.01 | 39 |
| T4 w0 | math/nothink | 10 | 0.80 | 695.3 | 0.4623 | 0.00 | 0.20 | 39.7 | 10 |
| T4 w0 | math/think | 10 | 1.00 | 449.4 | 0.5454 | 0.00 | 0.00 | 38.6 | 10 |
| T4 w0 | qa/nothink | 8 | 1.00 | 5.1 | 1.0 | 0.00 | 0.00 | None | 8 |
| T4 w0 | code/nothink | 5 | 1.00 | 84.4 | 0.8324 | 0.00 | 0.00 | 49.25 | 5 |
| T4 w0 | code/think | 2 | 1.00 | 187 | 0.8143 | 0.00 | 0.00 | 36.14 | 2 |
| T4 w0 | json/nothink | 4 | 1.00 | 31.5 | 0.7944 | 0.00 | 0.00 | None | 4 |
| T4 w0.1 | all | 39 | 0.97 | 321.4 | 0.6917 | 0.00 | 0.03 | 39.83 | 20 |
| T4 w0.1 | math/nothink | 10 | 0.90 | 688 | 0.457 | 0.00 | 0.10 | 39.94 | 3 |
| T4 w0.1 | math/think | 10 | 1.00 | 471 | 0.5397 | 0.00 | 0.00 | 39.17 | 3 |
| T4 w0.1 | qa/nothink | 8 | 1.00 | 6.1 | 1.0 | 0.00 | 0.00 | None | 6 |
| T4 w0.1 | code/nothink | 5 | 1.00 | 80.8 | 0.8463 | 0.00 | 0.00 | 48.26 | 4 |
| T4 w0.1 | code/think | 2 | 1.00 | 182 | 0.8005 | 0.00 | 0.00 | 37.2 | 1 |
| T4 w0.1 | json/nothink | 4 | 1.00 | 31.5 | 0.7944 | 0.00 | 0.00 | None | 3 |
| T4 w0.15 | all | 39 | 0.95 | 306.3 | 0.6931 | 0.00 | 0.05 | 40.23 | 19 |
| T4 w0.15 | math/nothink | 10 | 0.80 | 665.7 | 0.4598 | 0.00 | 0.20 | 40.71 | 3 |
| T4 w0.15 | math/think | 10 | 1.00 | 431.2 | 0.5552 | 0.00 | 0.00 | 38.73 | 2 |
| T4 w0.15 | qa/nothink | 8 | 1.00 | 6.1 | 1.0 | 0.00 | 0.00 | None | 6 |
| T4 w0.15 | code/nothink | 5 | 1.00 | 80.8 | 0.8463 | 0.00 | 0.00 | 47.99 | 4 |
| T4 w0.15 | code/think | 2 | 1.00 | 182 | 0.8005 | 0.00 | 0.00 | 37.35 | 1 |
| T4 w0.15 | json/nothink | 4 | 1.00 | 40.2 | 0.7625 | 0.00 | 0.00 | 44.81 | 3 |
| T4 w0.25 | all | 39 | 0.97 | 314.8 | 0.6909 | 0.00 | 0.03 | 39.5 | 16 |
| T4 w0.25 | math/nothink | 10 | 0.90 | 674.3 | 0.4548 | 0.00 | 0.10 | 39.79 | 2 |
| T4 w0.25 | math/think | 10 | 1.00 | 453.8 | 0.55 | 0.00 | 0.00 | 38.49 | 1 |
| T4 w0.25 | qa/nothink | 8 | 1.00 | 6.1 | 1.0 | 0.00 | 0.00 | None | 5 |
| T4 w0.25 | code/nothink | 5 | 1.00 | 80.8 | 0.8463 | 0.00 | 0.00 | 48.84 | 4 |
| T4 w0.25 | code/think | 2 | 1.00 | 191.5 | 0.8084 | 0.00 | 0.00 | 35.83 | 1 |
| T4 w0.25 | json/nothink | 4 | 1.00 | 40.2 | 0.7625 | 0.00 | 0.00 | 47.0 | 3 |
| T4 w0.1 first | all | 39 | 0.95 | 316.8 | 0.6953 | 0.00 | 0.05 | 39.63 | 23 |
| T4 w0.1 first | math/nothink | 10 | 0.80 | 668.9 | 0.4704 | 0.00 | 0.20 | 39.85 | 5 |
| T4 w0.1 first | math/think | 10 | 1.00 | 471.7 | 0.5377 | 0.00 | 0.00 | 38.58 | 3 |
| T4 w0.1 first | qa/nothink | 8 | 1.00 | 5.2 | 1.0 | 0.00 | 0.00 | None | 7 |
| T4 w0.1 first | code/nothink | 5 | 1.00 | 80.8 | 0.8463 | 0.00 | 0.00 | 48.68 | 3 |
| T4 w0.1 first | code/think | 2 | 1.00 | 188 | 0.8132 | 0.00 | 0.00 | 37.24 | 1 |
| T4 w0.1 first | json/nothink | 4 | 1.00 | 31.5 | 0.7944 | 0.00 | 0.00 | None | 4 |
| T4 w0.15 first | all | 39 | 0.95 | 316.4 | 0.697 | 0.00 | 0.05 | 39.79 | 23 |
| T4 w0.15 first | math/nothink | 10 | 0.80 | 675.4 | 0.4742 | 0.00 | 0.20 | 39.69 | 4 |
| T4 w0.15 first | math/think | 10 | 1.00 | 464.9 | 0.5437 | 0.00 | 0.00 | 39.38 | 3 |
| T4 w0.15 first | qa/nothink | 8 | 1.00 | 5.2 | 1.0 | 0.00 | 0.00 | None | 7 |
| T4 w0.15 first | code/nothink | 5 | 1.00 | 80.8 | 0.8463 | 0.00 | 0.00 | 48.41 | 4 |
| T4 w0.15 first | code/think | 2 | 1.00 | 182.5 | 0.7988 | 0.00 | 0.00 | 37.24 | 1 |
| T4 w0.15 first | json/nothink | 4 | 1.00 | 31.5 | 0.7944 | 0.00 | 0.00 | None | 4 |
| T4 w0.25 first | all | 39 | 0.95 | 310.3 | 0.6982 | 0.00 | 0.05 | 38.97 | 17 |
| T4 w0.25 first | math/nothink | 10 | 0.80 | 676.2 | 0.4618 | 0.00 | 0.20 | 40.24 | 2 |
| T4 w0.25 first | math/think | 10 | 1.00 | 438.6 | 0.5593 | 0.00 | 0.00 | 38.19 | 2 |
| T4 w0.25 first | qa/nothink | 8 | 1.00 | 5.2 | 1.0 | 0.00 | 0.00 | None | 7 |
| T4 w0.25 first | code/nothink | 5 | 1.00 | 80.8 | 0.8463 | 0.00 | 0.00 | 48.41 | 3 |
| T4 w0.25 first | code/think | 2 | 1.00 | 190 | 0.8046 | 0.00 | 0.00 | 36.26 | 0 |
| T4 w0.25 first | json/nothink | 4 | 1.00 | 31.5 | 0.7944 | 0.00 | 0.00 | None | 3 |
