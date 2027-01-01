# Agnes 3.1 Pro

Agnes 3.1 Pro (`agnes_pro`) is the [Flash Next](qwen3.8-flash-next.md) architecture with 56 layers, its own layer type
names, and YaRN x4 over 262,144 positions at every prompt length. Native Metal serves MLX affine conversions of it.

```bash
hf download rbourgeat/Agnes-3.1-Pro-oQ4e --revision 5676ec435fa098f9e261a0c5c2e24a8c8e0cb802 \
  --local-dir ~/models/Agnes-3.1-Pro-oQ4e
tensorfold serve ~/models/Agnes-3.1-Pro-oQ4e --context 65536
```

The repository also holds shards its index does not name; only the 23 `model-*-of-00023.safetensors` files are read.
`--context` goes up to the config's 1,000,000 positions, memory permitting; 65,536 is the longest window checked.

## Drafting

The checkpoint declares an MTP head but ships no weights for one. The DFlash2 drafter made for it reads the outputs of
layers 5, 15, 33, 43 and 53, and needs one stream and no prompt cache:

```bash
hf download Dyluhn/Agnes-3.1-Pro-DFlash2 --local-dir ~/models/Agnes-3.1-Pro-DFlash2
tensorfold serve ~/models/Agnes-3.1-Pro-oQ4e --context 65536 --parallel 1 --prompt-cache-gib 0 \
  --drafter ~/models/Agnes-3.1-Pro-DFlash2
```

Drafts pay on code, JSON and maths. On free prose they can be slower than serving without the drafter.

## Limits

Images, `--speed-up` (two Macs), `--ssd-experts` and `--learn` are not supported for this model. CUDA, HIP and XPU refuse
it.
