# Qwen3.8-27B Metal: two row blocks for one read of 5-, 6- and 8-bit weights

Main `a9dce22ffeba1167578f51e1d14881fe5e904e0f` against `b48aac0c4f37cdde7ec39f8136b2df6eff42518d`, 1 January 2027. Runs alternate base, head, head, base.
Drafter `z-lab/Qwen3.8-27B-DFlash2` at `50307d4c4cde6860d4eee73e2547cd786fe8e8a4`. Zig 0.17.0, Xcode 27.2, `-Dcpu=apple_m1`.
M5 Max: 32 GPU cores, 36 GB, macOS 27.3.1. M5 Ultra: 80 GPU cores, 256 GB, macOS 27.2.1.
**Every token hash is equal on base and head.**

## One request, `perf_receipt.py run --draft --check-draft`

One request stays below 17 rows, so these receipts show equal tokens and an unchanged speed.

| Checkpoint | Mac | main | This PR | Change | Noise, base against base |
|---|---|---:|---:|---:|---:|
| `TensorFold/Qwen3.8-27B-MLX-8bit` | M5 Ultra | 129.3 tok/s | 129.4 tok/s | +0.1 % | 0.02 % |
| `TensorFold/Qwen3.8-27B-MLX-6bit` | M5 Ultra | 163.4 tok/s | 164.2 tok/s | +0.5 % | 0.00 % |
| `TensorFold/Qwen3.8-27B-oQ2` | M5 Ultra | 118.7 tok/s | 118.9 tok/s | +0.1 % | 0.05 % |
| `TensorFold/Qwen3.8-27B-oQ2` | M5 Max | 68.4 tok/s | 68.3 tok/s | -0.1 % | 0.10 % |

## Requests at once, total tok/s

Every reply equals its run alone and `"draft": false`.

| `TensorFold/Qwen3.8-27B-MLX-8bit` on M5 Ultra, requests at once | main | This PR | Change |
|---|---:|---:|---:|
| 1, chat, greedy | 117.8 | 117.8 | +0.1 % |
| 1, code, greedy | 148.6 | 148.6 | 0.0 % |
| 2, chat, greedy | 184.4 | 182.6 | -1.0 % |
| 2, code, greedy | 226.2 | 232.9 | **+3.0 %** |
| 4, chat, greedy | 252.1 | 294.0 | **+16.7 %** |
| 4, code, greedy | 296.1 | 357.9 | **+20.9 %** |
| 8, chat, greedy | 294.1 | 394.5 | **+34.1 %** |
| 8, code, greedy | 295.9 | 462.4 | **+56.2 %** |
| 1, chat, temperature 0.7 | 95.7 | 95.7 | 0.0 % |
| 1, code, temperature 0.7 | 182.9 | 183.1 | +0.1 % |
| 2, chat, temperature 0.7 | 152.1 | 157.6 | **+3.6 %** |
| 2, code, temperature 0.7 | 239.6 | 267.6 | **+11.7 %** |
| 4, chat, temperature 0.7 | 218.7 | 242.6 | **+11.0 %** |
| 4, code, temperature 0.7 | 282.2 | 361.9 | **+28.3 %** |
| 8, chat, temperature 0.7 | 244.1 | 333.8 | **+36.7 %** |
| 8, code, temperature 0.7 | 322.9 | 425.5 | **+31.8 %** |

| `TensorFold/Qwen3.8-27B-MLX-6bit` on M5 Ultra, requests at once | main | This PR | Change |
|---|---:|---:|---:|
| 1, chat, greedy | 131.7 | 132.0 | +0.2 % |
| 1, code, greedy | 212.5 | 213.0 | +0.2 % |
| 2, chat, greedy | 201.5 | 200.2 | -0.7 % |
| 2, code, greedy | 307.4 | 315.1 | **+2.5 %** |
| 4, chat, greedy | 287.7 | 308.3 | **+7.2 %** |
| 4, code, greedy | 373.9 | 452.0 | **+20.9 %** |
| 8, chat, greedy | 335.8 | 405.1 | **+20.6 %** |
| 8, code, greedy | 425.4 | 523.0 | **+23.0 %** |
| 1, chat, temperature 0.7 | 114.8 | 115.0 | +0.2 % |
| 1, code, temperature 0.7 | 191.9 | 192.1 | +0.1 % |
| 2, chat, temperature 0.7 | 185.6 | 187.1 | +0.8 % |
| 2, code, temperature 0.7 | 277.6 | 279.2 | +0.6 % |
| 4, chat, temperature 0.7 | 260.9 | 275.2 | **+5.5 %** |
| 4, code, temperature 0.7 | 344.1 | 408.5 | **+18.7 %** |
| 8, chat, temperature 0.7 | 282.7 | 365.3 | **+29.2 %** |
| 8, code, temperature 0.7 | 387.7 | 469.5 | **+21.1 %** |

| `TensorFold/Qwen3.8-27B-oQ2` on M5 Ultra, requests at once | main | This PR | Change |
|---|---:|---:|---:|
| 1, chat, greedy | 87.3 | 87.2 | -0.2 % |
| 1, code, greedy | 184.1 | 184.1 | 0.0 % |
| 2, chat, greedy | 142.4 | 142.3 | -0.1 % |
| 2, code, greedy | 245.9 | 247.3 | +0.6 % |
| 4, chat, greedy | 224.7 | 224.6 | 0.0 % |
| 4, code, greedy | 330.1 | 329.9 | 0.0 % |
| 8, chat, greedy | 259.2 | 249.0 | -3.9 % |
| 8, code, greedy | 391.1 | 376.8 | -3.7 % |
| 1, chat, temperature 0.7 | 86.2 | 86.5 | +0.5 % |
| 1, code, temperature 0.7 | 96.3 | 96.4 | +0.1 % |
| 2, chat, temperature 0.7 | 124.5 | 125.3 | +0.7 % |
| 2, code, temperature 0.7 | 145.6 | 144.8 | -0.5 % |
| 4, chat, temperature 0.7 | 185.1 | 185.3 | +0.2 % |
| 4, code, temperature 0.7 | 205.2 | 204.9 | -0.1 % |
| 8, chat, temperature 0.7 | 218.1 | 212.2 | -2.7 % |
| 8, code, temperature 0.7 | 266.3 | 267.2 | +0.4 % |

| `TensorFold/Qwen3.8-27B-oQ2` on M5 Max, requests at once | main | This PR | Change |
|---|---:|---:|---:|
| 1, chat, greedy | 50.6 | 50.4 | -0.4 % |
| 1, code, greedy | 105.5 | 105.1 | -0.4 % |
| 4, chat, greedy | 134.1 | 133.6 | -0.4 % |
| 4, code, greedy | 203.2 | 199.8 | -1.6 % |
| 1, chat, temperature 0.7 | 49.8 | 49.0 | -1.7 % |
| 1, code, temperature 0.7 | 54.5 | 54.3 | -0.3 % |
| 4, chat, temperature 0.7 | 111.0 | 109.9 | -0.9 % |
| 4, code, temperature 0.7 | 119.7 | 119.2 | -0.4 % |

| `Jundot/Qwen3.8-27B-oQ4e-mtp` on M5 Ultra, requests at once | main | This PR | Change |
|---|---:|---:|---:|
| 1, chat, greedy | 136.1 | 136.2 | +0.1 % |
| 1, code, greedy | 220.0 | 219.9 | 0.0 % |
| 2, chat, greedy | 206.8 | 207.1 | +0.1 % |
| 2, code, greedy | 304.9 | 306.3 | +0.4 % |
| 4, chat, greedy | 274.9 | 274.6 | -0.1 % |
| 4, code, greedy | 385.0 | 394.8 | **+2.5 %** |
| 8, chat, greedy | 338.5 | 329.0 | -2.8 % |
| 8, code, greedy | 435.0 | 454.9 | **+4.6 %** |
| 1, chat, temperature 0.7 | 161.1 | 161.3 | +0.2 % |
| 1, code, temperature 0.7 | 223.6 | 223.4 | -0.1 % |
| 2, chat, temperature 0.7 | 203.6 | 204.7 | +0.5 % |
| 2, code, temperature 0.7 | 289.8 | 289.1 | -0.2 % |
| 4, chat, temperature 0.7 | 266.4 | 266.9 | +0.2 % |
| 4, code, temperature 0.7 | 351.7 | 347.4 | -1.2 % |
| 8, chat, temperature 0.7 | 290.3 | 306.6 | **+5.6 %** |
| 8, code, temperature 0.7 | 391.4 | 402.6 | **+2.9 %** |

Cells where the two servers of a build differ by more than 5 %:

- 8 chat requests, greedy, `TensorFold/Qwen3.8-27B-MLX-8bit` on M5 Ultra: main 326.6 and 261.5, here 393.6 and 395.3
- 2 code requests, temperature 0.7, `TensorFold/Qwen3.8-27B-MLX-8bit` on M5 Ultra: main 239.6 and 239.5, here 258.4 and 276.9
- 8 chat requests, greedy, `TensorFold/Qwen3.8-27B-MLX-6bit` on M5 Ultra: main 337.6 and 334.0, here 387.0 and 423.1
- 8 chat requests, greedy, `TensorFold/Qwen3.8-27B-oQ2` on M5 Ultra: main 249.3 and 269.1, here 249.1 and 248.9
- 8 code requests, greedy, `TensorFold/Qwen3.8-27B-oQ2` on M5 Ultra: main 405.8 and 376.5, here 404.0 and 349.6
- 8 chat requests, greedy, `Jundot/Qwen3.8-27B-oQ4e-mtp` on M5 Ultra: main 338.4 and 338.6, here 344.7 and 313.4

With 8 requests oQ2 and oQ4e ran again on eight servers each in alternating order, with the same replies on both builds:

| Checkpoint | 8 requests at once | main | This PR | Change | Four servers, main | This PR |
|---|---:|---:|---:|---:|---:|---:|
| `TensorFold/Qwen3.8-27B-oQ2` | chat, greedy | 235.6 | 243.8 | **+3.5 %** | 234.9 to 236.3 | 235.2 to 269.0 |
| `TensorFold/Qwen3.8-27B-oQ2` | code, greedy | 377.9 | 366.0 | -3.1 % | 348.2 to 407.1 | 348.4 to 405.3 |
| `TensorFold/Qwen3.8-27B-oQ2` | chat, temperature 0.7 | 215.4 | 215.5 | 0.0 % | 213.9 to 216.7 | 214.0 to 217.9 |
| `TensorFold/Qwen3.8-27B-oQ2` | code, temperature 0.7 | 265.1 | 264.2 | -0.3 % | 261.2 to 267.2 | 261.6 to 266.8 |
| `Jundot/Qwen3.8-27B-oQ4e-mtp` | chat, greedy | 322.5 | 349.1 | **+8.2 %** | 307.0 to 363.8 | 316.9 to 373.6 |
| `Jundot/Qwen3.8-27B-oQ4e-mtp` | code, greedy | 437.6 | 463.7 | **+6.0 %** | 430.6 to 457.6 | 448.2 to 478.3 |
| `Jundot/Qwen3.8-27B-oQ4e-mtp` | chat, temperature 0.7 | 293.9 | 301.6 | **+2.6 %** | 289.7 to 300.4 | 298.9 to 304.4 |
| `Jundot/Qwen3.8-27B-oQ4e-mtp` | code, temperature 0.7 | 393.3 | 406.0 | **+3.2 %** | 389.1 to 397.4 | 402.5 to 409.3 |

On the M5 Max decoded rows stay in single blocks. The first oQ2 run still came out 0.3 to 1.7 % lower there, so it ran again with an exact copy of main as a third build, two servers a build greedy and four at temperature 0.7, with the same replies on all three:

| oQ2 on M5 Max, requests at once | First run, this PR | Control, this PR | Control, copy of main | Control, servers of main, tok/s |
|---|---:|---:|---:|---:|
| 1, chat, greedy | -0.4 % | 0.0 % | +0.1 % | 50.4 to 50.6 |
| 1, code, greedy | -0.4 % | 0.0 % | +0.1 % | 105.2 to 105.4 |
| 4, chat, greedy | -0.4 % | -0.1 % | +0.1 % | 133.8 to 134.0 |
| 4, code, greedy | -1.6 % | +2.6 % | +4.2 % | 192.4 to 197.2 |
| 1, chat, temperature 0.7 | -1.7 % | 0.0 % | +0.1 % | 50.0 to 50.1 |
| 1, code, temperature 0.7 | -0.3 % | -0.1 % | -0.1 % | 55.2 to 55.4 |
| 4, chat, temperature 0.7 | -0.9 % | +0.2 % | +0.1 % | 110.8 to 112.3 |
| 4, code, temperature 0.7 | -0.4 % | -1.0 % | -0.4 % | 118.4 to 120.2 |

## 8 greedy requests again, 12 repeats a build

8 greedy requests fall into a slower or a faster rhythm from one repeat to the next, on both builds, with the same tokens. Two repeats a server are too few for that, so that load ran again with 12 repeats on one server a build. The slowest repeat here is faster than the fastest one on main in all four rows:

| Checkpoint | 8 greedy requests | main | This PR | Change | Groups on main (repeats) | Groups here (repeats) |
|---|---:|---:|---:|---:|---:|---:|
| `TensorFold/Qwen3.8-27B-MLX-8bit` | chat | 286.9 | 378.3 | **+31.9 %** | 267.2 (8) and 326.1 (4) | 371.1 (10) and 413.8 (2) |
| `TensorFold/Qwen3.8-27B-MLX-8bit` | code | 331.5 | 461.0 | **+39.1 %** | 293.8 (5) and 358.4 (7) | 461.0 (12) |
| `TensorFold/Qwen3.8-27B-MLX-6bit` | chat | 319.8 | 403.7 | **+26.2 %** | 304.0 (9) and 367.2 (3) | 384.8 (6) and 422.5 (6) |
| `TensorFold/Qwen3.8-27B-MLX-6bit` | code | 407.5 | 527.8 | **+29.5 %** | 384.8 (8) and 452.9 (4) | 502.0 (5) and 546.1 (7) |

Mean total tok/s, `repeats-m5-ultra.json` has every repeat.

## With the optional tuner, `--myelin`

`ashhart/tf-myelin` v0.3.0, both builds with `-Dmyelin=true`, started with `--myelin --myelin-no-cache`, Hive off, M5 Ultra, `TensorFold/Qwen3.8-27B-MLX-8bit` with the drafter. Each server was tuned first, then the tuned kernels were switched on and off through `/v1/myelin/mode`. Two servers on main and four here, two of them started with a prompt of 10 tokens, plus one more here with 16 requests. All tokens are the same on both builds, with the tuned kernels on and off.

Myelin keeps the first kernel it sees for a shape as its reference. For the output head that is the single-block kernel, because a prompt asks for the logits of one row. After a first prompt of at most 16 tokens it is the single-block kernel for every matrix. The server was still no slower with the tuned kernels on. Rounds of more than 64 rows with several requests, and an M5 Max, were not run with `--myelin`.

| Build | 8 greedy requests | Tuned kernels off (repeats) | On (repeats) | Change |
|---|---:|---:|---:|---:|
| main | chat, slower group | 267.8 (6) | 279.1 (6) | **+4.2 %** |
| main | chat, faster group | 325.5 (3) | 355.8 (3) | **+9.3 %** |
| main | code, slower group | 292.9 (6) | 309.3 (6) | **+5.6 %** |
| main | code, faster group | 354.9 (3) | 387.1 (3) | **+9.1 %** |
| This PR | chat, slower group | 370.9 (5) | 377.9 (6) | **+1.9 %** |
| This PR | chat, faster group | 414.0 (5) | 427.1 (4) | **+3.1 %** |
| This PR | code | 462.3 (10) | 474.2 (10) | **+2.6 %** |
| This PR | chat, 16 requests | 355.2 (3) | 359.8 (3) | **+1.3 %** |
| This PR | code, 16 requests | 353.0 (3) | 357.5 (3) | **+1.3 %** |

## Time to the first token of a cold prompt, no drafter

Two servers a build, six for oQ2 on the M5 Max.

| Checkpoint | Mac | Prompt tokens | main | This PR | Change |
|---|---|---:|---:|---:|---:|
| `TensorFold/Qwen3.8-27B-MLX-8bit` | M5 Ultra | 2,048 | 1.56 s | 1.32 s | **-15.3 %** |
| `TensorFold/Qwen3.8-27B-MLX-8bit` | M5 Ultra | 8,192 | 6.09 s | 5.14 s | **-15.5 %** |
| `TensorFold/Qwen3.8-27B-MLX-6bit` | M5 Ultra | 2,048 | 1.31 s | 1.25 s | **-4.4 %** |
| `TensorFold/Qwen3.8-27B-MLX-6bit` | M5 Ultra | 8,192 | 5.11 s | 4.88 s | **-4.5 %** |
| `TensorFold/Qwen3.8-27B-oQ2` | M5 Ultra | 2,048 | 2.28 s | 2.27 s | -0.4 % |
| `TensorFold/Qwen3.8-27B-oQ2` | M5 Ultra | 8,192 | 8.94 s | 8.90 s | -0.4 % |
| `TensorFold/Qwen3.8-27B-oQ2` | M5 Max | 2,048 | 6.05 s | 6.05 s | +0.1 % |
| `TensorFold/Qwen3.8-27B-oQ2` | M5 Max | 8,192 | 24.28 s | 24.30 s | +0.1 % |
| `Jundot/Qwen3.8-27B-oQ4e-mtp` | M5 Ultra | 2,048 | 1.17 s | 1.15 s | **-1.3 %** |
| `Jundot/Qwen3.8-27B-oQ4e-mtp` | M5 Ultra | 8,192 | 4.59 s | 4.53 s | **-1.3 %** |
| `Jundot/Qwen3.8-27B-oQ4e-mtp` | M5 Max | 2,048 | 2.66 s | 2.65 s | -0.2 % |
| `Jundot/Qwen3.8-27B-oQ4e-mtp` | M5 Max | 8,192 | 10.77 s | 10.74 s | -0.2 % |
| `mlx-community/Qwen3.5-9B-8bit` | M5 Max | 2,048 | 1.13 s | 0.95 s | **-15.3 %** |
| `mlx-community/Qwen3.5-9B-8bit` | M5 Max | 8,192 | 4.42 s | 3.73 s | **-15.6 %** |
| `mlx-community/Qwen3.5-9B-6bit` | M5 Max | 2,048 | 0.93 s | 0.88 s | **-5.7 %** |
| `mlx-community/Qwen3.5-9B-6bit` | M5 Max | 8,192 | 3.67 s | 3.44 s | **-6.1 %** |

Revisions: `TensorFold/Qwen3.8-27B-MLX-8bit` `9ef68bd06f524d972d0e9b16ac0a49963528ed81`, `TensorFold/Qwen3.8-27B-MLX-6bit` `e05430e1ab7050b0b809a56ed2fdfe09570d4449`, `TensorFold/Qwen3.8-27B-oQ2` `086dcb02963aceb5bb170c37b0675868771cd358`, `Jundot/Qwen3.8-27B-oQ4e-mtp` `836759eefbef7ef588a5ffd44cc59a640808f944`, `mlx-community/Qwen3.5-9B-8bit` `16daa4818c54ce5f5436f929d52542eb65bbed9d`, `mlx-community/Qwen3.5-9B-6bit` `76fe4065e622cf34990d3c13ef80ec8531c9a0f7`.
