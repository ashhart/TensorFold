# Clef-2's fused gated delta-net on every SM of a GB10

- Source: `0db5802f363e0bcb96b4cc4635ee282a15403608` on main `e71727bfa15cb0e7eddb7f7e3d19286f16a85845`, 2026-12-31.
- Setup: DGX Spark GB10 (sm_121, 48 SMs), driver 580.196.07, CUDA 13.0.88.
- What changed: `TF_CLEF_FAST_DELTA=1` ran one CTA a value head, 32 of 48 SMs. A head's value columns now split over
  1, 2 or 4 CTAs where a launch has 32, 16 or 8 heads, and helper CTAs make the next chunk, so each case fills all 48.

## The same bytes as main's kernel

`old_new.py` launches main's kernel and this one on the same seeded inputs and hashes every output:
1,176 launches of this one, 0 different ([old-new.json](old-new.json)).

- 1 to 8,192 tokens, every head share of one, two and four ranks, finite inputs and planted NaN and infinities.
- Through the library's own launcher, which chose 1, 2 and 4 CTAs a head, and with each of the three forced.
- The global scratch filled with three byte patterns first, so a read ahead of its write would show.
- Control: other inputs give another hash.

```sh
mkdir old && git archive e71727bfa1 tools/clef2_cuda | tar x -C old   # main's headers
F="-gencode=arch=compute_121a,code=sm_121a -std=c++17 -O3 -Xcompiler=-fPIC --shared --cudart=shared -lcublas"
nvcc $F -DOLD -Iold/tools/clef2_cuda docs/receipts/clef2-delta-all-sm/old_new.cu -o old.so
nvcc $F -Itools/clef2_cuda docs/receipts/clef2-delta-all-sm/old_new.cu -o new.so
python3 docs/receipts/clef2-delta-all-sm/old_new.py ./old.so ./new.so
```

`tf-cuda-test kernel-contract clef_cuda`: 71 kernels: 71 pass gates 1-4, 0 fail, 0 known findings; 71 controls: 71 red
as planted, 0 missed; 0 limit problems. The three kernels take 255 registers a thread and spill none.

## One launch

Device microseconds, medians of 41 launches in the order main, change, change, main. A rank of two launches 16 heads,
a rank of four 8, with `TF_CLEF_FAST_TOKEN_SPLIT=1`.

| Tokens | Heads | CTAs a head | main | this change | speedup |
|---:|---:|---:|---:|---:|---:|
| 658 | 32 | 1 | 289 | 243 | 1.19× |
| 658 | 16 | 2 | 290 | 193 | 1.50× |
| 658 | 8 | 4 | 296 | 162 | 1.82× |
| 1,149 | 32 | 1 | 500 | 399 | 1.25× |
| 1,149 | 16 | 2 | 477 | 313 | 1.52× |
| 1,149 | 8 | 4 | 485 | 263 | 1.84× |
| 3,357 | 32 | 1 | 1,451 | 1,140 | 1.27× |
| 3,357 | 16 | 2 | 1,424 | 915 | 1.56× |
| 3,357 | 8 | 4 | 1,427 | 759 | 1.88× |
| 7,924 | 32 | 1 | 3,392 | 2,610 | 1.30× |
| 7,924 | 16 | 2 | 3,353 | 2,103 | 1.59× |
| 7,924 | 8 | 4 | 3,340 | 1,762 | 1.90× |

## Served decisions

Measured on 2026-12-16, not on this source: `c9cf9ec008` before the change and `35f385f0ab` after it, with the later
dropped `TF_CLEF_FAST_DENSE` unset. The three `chunks` kernels of `35f385f0ab` and of this source compile to the same
instructions (`cuobjdump -sass`); the launcher and comments are what changed since. The BF16 checkpoint is 106 GiB, and
no GB10 at hand had room for it on 2026-12-31.

Cloudflare/clef-2 at `0fe0dd34811ce7402715d7f37ea48ae3147394df`, the four `TF_CLEF_FAST_*` switches of the fast tier on, as in the
archived [receipt](../README.md) `clef2-gb10`, two and four GPUs with the token split; median seconds a decision, before
and after ([served.json](served.json)).

| Input tokens | one GPU | two GPUs | four GPUs |
|---:|---|---|---|
| 658 | 0.202 → 0.199 (1.02×) | 0.138 → 0.136 (1.01×) | 0.103 → 0.099 (1.04×) |
| 1,149 | 0.270 → 0.266 (1.02×) | 0.177 → 0.176 (1.01×) | 0.136 → 0.129 (1.05×) |
| 3,357 | 0.583 → 0.570 (1.02×) | 0.387 → 0.376 (1.03×) | 0.295 → 0.280 (1.05×) |
| 7,924 | 1.263 → 1.236 (1.02×) | 0.851 → 0.822 (1.04×) | 0.658 → 0.615 (1.07×) |
| 96 records, decisions/s | 5.49 → 5.52 | 8.11 → 8.15 | 10.84 → 11.17 |

- The replies to the 96 records of `clef_replay.py` hash the same before and after on one, two and four GPUs.
- The delta-net is a small part of a decision, so one GPU gains about 2%; the ranks of a token split gain more, because
  their 16 or 8 heads used to leave more SMs idle.
