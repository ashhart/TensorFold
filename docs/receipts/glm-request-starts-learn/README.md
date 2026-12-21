# GLM request starts with `--learn-conversations`: GB10 receipt

One GLM-5.3-Flash TP=3 run on three DGX Spark (GB10) boxes, 2026-12-21, control against head, four boots. Why this is not a `tf-receipt-v1`: `tools/perf_receipt.py` starts its servers with the prompt cache disabled and measures a short fixed-prompt pack, so it cannot see a warm-turn or learn-conversations effect, and GLM-5.3-Flash at TP=3 cannot host base and head side by side for its ABBA.

- **Control:** upstream `8fde88be72`. **Head:** this PR on it (code commits `58ece6cde9`, `ab56552aa0`; tree `913783863455512dd43cb7f57277084f61c85986`).
- **Arms:** C1 and C2 are controls (no `TF_GLM_REQUEST_STARTS`), H1 and H2 are the head with `TF_GLM_REQUEST_STARTS=1`. All boots use `--learn-conversations`, KNOBS off, DFlash2, ctx 1048576. `env-*.txt` differ only by that one line.
- **Turns:** a chained conversation of about 113k, 128k, 130k and 131k tokens, greedy, 128 new tokens. H2 is H1 restarted on the same learn directory.

| cell | result |
|---|---|
| Warm turn, ~113k history (t3) | H1 `1118 ms` against C1 `1727` and C2 `1724`: **-35.2%** against the controls' mean. C1 against C2 is -0.2%. |
| Restart resumes from disk (H2-t4) | `cached_tokens=129602`, `resumed_at=129602`, 129602 mod 2048 = 578 (off the grid): `imprint: read 129602 tokens from disk (1299 MiB in 1343 ms)` (`GATE.txt`, `r0-H2-gate.txt`). |
| Exactness | Reply `sha` and `token_sha` are identical across C1, H1 and C2 at t1 to t3, and across C1, C2 and H2 at t4. The 24-prompt digest `19ca017271ee7166` is the same on all four boots. Turn 5 ran on H2 only and has no control. |

H2-t4 took 2452 ms against 1505 and 1501 ms for C1 and C2. That is not a speed comparison: H2 pays the 1299 MiB disk read after a restart and the controls resumed in process. This run shows the restart resumes correctly; it does not measure restart speed.

Files: `rows.jsonl` and `pp-*.jsonl` are the raw turn and prompt rows, `env-*.txt` the engine environment per boot, `images.txt` the image ids, `r0-*.txt` the rank-0 disk lines. Home paths and the rank address are replaced by `<path>`, `<hf>` and `<ip>`; the check sums in `SHA256SUMS` are of the files as shipped here.
