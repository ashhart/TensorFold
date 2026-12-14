# Quality receipt: ungated

- reference: `TF_CUDA_VOLTA_FP16=0,tp4,context-36864,no-drafts,shard-head,chunk-3072` on Qwen/Qwen3.8-Flash-Next-NVFP4@660414e83007, 4x-tesla-v100-sxm2-32gb, engine 28a96fb87460, binary a694ebf7c4b1
- optin: `TF_CUDA_VOLTA_FP16=1,tp4,context-36864,no-drafts,shard-head,chunk-3072` on Qwen/Qwen3.8-Flash-Next-NVFP4@660414e83007, 4x-tesla-v100-sxm2-32gb, engine 28a96fb87460, binary a694ebf7c4b1
- pack sha256 323a0f91d063443a, 23 items; paths: prompt, decode; required coverage 100%

## prompt path

| domain | eligible | KL at | top-1 at | restarts | unresolved | KL mean | KL p99 | KL max | top-1 | nll delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 192 | 192 | 192 | 0 | 0 | inf | inf | inf | 98.96% | 0.0005188 |
| prose | 192 | 192 | 192 | 0 | 0 | 0.002538 | 0.02392 | 0.02412 | 96.35% | 0.004236 |
| json | 192 | 192 | 192 | 0 | 0 | inf | inf | inf | 99.48% | 0.002788 |
| math | 192 | 192 | 192 | 0 | 0 | inf | inf | inf | 99.48% | 0.0004432 |
| multilingual | 256 | 256 | 256 | 0 | 0 | inf | 0.09155 | inf | 98.44% | 0.002562 |

## decode path

| domain | eligible | KL at | top-1 at | restarts | unresolved | KL mean | KL p99 | KL max | top-1 | nll delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 189 | 87 | 187 | 2 | 100 | 0.0004269 | 0.01133 | 0.01133 | 98.93% | n/a |
| prose | 189 | 110 | 182 | 7 | 72 | 0.002393 | 0.01475 | 0.02392 | 96.70% | n/a |
| json | 189 | 51 | 188 | 1 | 137 | inf | inf | inf | 99.47% | n/a |
| math | 189 | 101 | 188 | 1 | 87 | inf | 0.004178 | inf | 99.47% | n/a |
| multilingual | 252 | 131 | 248 | 4 | 117 | inf | 0.01625 | inf | 98.39% | n/a |

## Tool-call margins

| probe | path | token | reference margin | opt-in margin | status | flipped |
| --- | --- | --- | ---: | ---: | --- | --- |
| tool-billing | prompt | `_in` | 14 | 12.75 | unbounded | False |
| tool-billing | decode | `_in` | 14 | 12.25 | unbounded | False |
| tool-forecast | prompt | `_fore` | 7.5 | 9.375 | unbounded | False |
| tool-forecast | decode | `_fore` | 7.5 | 9.125 | unbounded | False |
| tool-currency | prompt | `CHF` | 10.5 | 10.13 | unbounded | False |
| tool-currency | decode | `CHF` | 10.5 | 10.25 | unbounded | False |
| tool-timer | prompt | `=set` | 2.375 | 4 | unbounded | False |
| tool-timer | decode | `=set` | 2.375 | 3.75 | unbounded | False |

## Needle recall

| needle | tokens | reference | opt-in |
| --- | ---: | --- | --- |
| needle-4096 | 4096 | True | True |
| needle-16384 | 16384 | True | True |
| needle-32768 | 32768 | True | True |

## Checks

- 0 of 0 checks pass; ungated: max_kl_mean, max_kl_p99, max_recall_losses, max_tool_flips, min_top1
