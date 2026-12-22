# Quality receipt: pass

- reference: `0ulp_default` on DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw@8aa45ea4118eefed38765e226634c1ea4e34279a, Apple-M5-Ultra-256GB, engine 290298511250, binary d8c039ad55cc
- optin: `plain_fp32_decode` on DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw@8aa45ea4118eefed38765e226634c1ea4e34279a, Apple-M5-Ultra-256GB, engine 290298511250, binary d8c039ad55cc
- pack sha256 c292c380bcb46731, 23 items; paths: prompt; required coverage 100%

## prompt path

| domain | eligible | KL at | top-1 at | restarts | unresolved | KL mean | KL p99 | KL max | top-1 | nll delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 192 | 192 | 192 | 0 | 0 | 0 | 0 | 0 | 100.00% | 0 |
| prose | 192 | 192 | 192 | 0 | 0 | 0 | 0 | 0 | 100.00% | 0 |
| json | 192 | 192 | 192 | 0 | 0 | 0 | 0 | 0 | 100.00% | 0 |
| math | 192 | 192 | 192 | 0 | 0 | 0 | 0 | 0 | 100.00% | 0 |
| multilingual | 256 | 256 | 256 | 0 | 0 | 0 | 0 | 0 | 100.00% | 0 |

## Tool-call margins

| probe | path | token | reference margin | opt-in margin | status | flipped |
| --- | --- | --- | ---: | ---: | --- | --- |
| tool-billing | prompt | `_in` | 4.215 | 4.215 | scored | False |
| tool-forecast | prompt | `fore` | 15.3 | 15.3 | wide | False |
| tool-currency | prompt | `CH` | 15.13 | 15.13 | wide | False |
| tool-timer | prompt | `set` | 4.999 | 4.999 | scored | False |

## Needle recall

| needle | tokens | reference | opt-in |
| --- | ---: | --- | --- |
| needle-4096 | 4096 | True | True |
| needle-16384 | 16384 | True | True |
| needle-32768 | 32768 | True | True |

## Checks

- 17 of 17 checks pass; ungated: none
