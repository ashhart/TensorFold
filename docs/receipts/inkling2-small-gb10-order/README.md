# Inkling 2 Small grouped EXL3 on GB10

This experiment measures the order of blocks in `tf_exl3_grouped_wide_2`. The two-rank CUDA server requires #4841.
The measurements below use a local integration. The receiving main revision cannot serve this pack yet.
A canonical main-versus-head performance receipt is pending that dependency.

## Reproduce

Use two 128 GB DGX Sparks with two RoCE links, Ubuntu 24.04, CUDA 13.0.88 and Zig 0.17.0.
Use `ajensenwaud/inkspark-2dgx@aa29f3a011b011896826416f03b8ac55d7ec7c6f` on both.
The measured baseline integrated `kortexa-ai/TensorFold@e4069b421ca241ee522680f5e88ab386f960fe62`
on `bf6ef5563698bef178da846a291f5eae3b900603`. The candidate adds only the CUDA source change here.
Neither build includes the wider scratch in #5930.

Build each server with `zig build -Dgpu=spark -Dtarget=aarch64-linux-gnu -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=ReleaseFast -Dstrip=true`.
The measured server SHA-256 values are

- baseline `c967d10518c0c83b00acc3596f37cae9dde2f65bdc3d36038a3871632e2b2a3c`
- candidate `65a3ce5296e548f99be9a3fe8c17e51aa112c6d8967fb192996415e789070f21`

Use the paired #4841 launcher with BF16 KV, RoCE and the same settings on both ranks.
Set `--context 262144 --parallel 1 --prompt-cache-gib 0 --no-drafts --no-thinking`.
Run baseline, candidate, candidate, baseline. Restart both ranks before each run.
Warm each server once with 8,192 input tokens and 16 output tokens.
Send the seven lengths in the order below, generating 64 tokens each.

For each input, repeat these token IDs and truncate to length.

```text
122 353 947 1204 16 453 321 323 1531 256 265 572 18 1949 31 13
```

Send the array as `prompt` to `/v1/completions` with temperature 0, `ignore_eos`, streaming, usage and
`return_token_ids` enabled, and `draft` false. Record engine prefill seconds, client seconds to first output,
engine decode tokens per second and the generated IDs. Each call must report zero cached tokens.

## Results

Run `python3 compare.py` in this directory. It checks the order, cache counts, token digests and all 64 IDs
before comparing the two means. The two shorter controls use the original block order. At 196,608 tokens,
the original scratch budget splits the last 65,536 tokens into shorter forwards that also keep the original order.

| Input tokens | Baseline prefill (s) | Candidate prefill (s) |
| ---: | ---: | ---: |
| 512 | 0.699 | 0.701 |
| 513 | 0.670 | 0.669 |
| 2,048 | 6.365 | 2.390 |
| 8,192 | 21.233 | 9.684 |
| 32,768 | 89.308 | 42.815 |
| 65,536 | 184.466 | 81.434 |
| 196,608 | 562.451 | 332.862 |

These synthetic prompts exercise prefill. At 196,608 tokens, mean decode was 20.83 and 20.80 tokens/s.
No decode improvement is claimed.
