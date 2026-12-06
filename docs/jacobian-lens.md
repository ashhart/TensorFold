# Jacobian lens readout

A Jacobian lens reads a middle layer's residual as the token the model is about to say: `softmax(W_U @ rms_norm(J_l @ h))`.
TensorFold only taps the rows it already computes and writes them with `--record`; fitting stays outside the engine.

## Lens file

The lens is a safetensors file with one `J.<layer>` tensor per layer:

- `J.<layer>`: `BF16`, shape `[d, d]`, where `d` is the served model's hidden size.
- `__metadata__`: `format` (`tensorfold-jacobian-lens-v1`), `model_id` (the checkpoint's `owner/name`), `revision`, and `hidden_size`.
- Layers are canonical decimal indices (`J.15`, not `J.015`) in ascending order, and every layer must exist in the model.

The server reads only the header, before loading weights or accepting a request, and refuses the lens by name on a malformed header, a model or revision mismatch, a width mismatch, an out-of-range, duplicate or unsorted layer, an empty layer set, or a tensor that is not BF16 `[d, d]`. The full-file weights are never allocated.

## Recording

```sh
tensorfold serve ORG/MODEL --record rows/ --record-lens lens.safetensors
```

Without a lens, `--record` keeps its existing taps (a drafter's on Qwen3.5 CUDA; a Qwen3.5 without a drafter has none and is refused). `--record-lens` requires `--record` and replaces the tap list with the lens's layers. On Qwen3.5 CUDA the lens may name every layer the model has; with `--drafter` it must name exactly the drafter's tap layers, since those rings are the rows recording reads back. Recording has no effect on tokens, and `--record` without a lens behaves as before.

Each stream under `rows/<pid>-<k>/` holds `<n>.tok` (u32 token ids), `<n>.pos` (u32 positions), `<n>.kind` (u8 reply-row flags), `<n>.st` (BF16 rows), and `<n>.json`. The summary's `taps` list is the tap order: each `.st` row is `len(taps)` BF16 hidden vectors in that order. A lens recording also writes `<n>.lens.json` with its `model_id`, `revision`, `hidden_size` and `taps`, so older readers of `<n>.json` are unchanged.

## Offline readout

`tools/jacobian_lens_readout.py` runs separately from the server and uses NumPy plus the Python standard library only:

```sh
python tools/jacobian_lens_readout.py \
  --recording rows/1234-1/0 \
  --model /path/to/model-dir \
  --lens lens.safetensors \
  --top-k 5 --format jsonl
```

`--logit-lens` reads every layer as `J = I` without a lens file. `--recording` may be one stream's base name or a folder of streams; `--layers` picks a subset; `--rms-eps` overrides `config.json`'s `rms_norm_eps`; `--format text` prints a readable summary. The tool reads the final RMSNorm weight and the unembedding matrix (`lm_head`, or tied `embed_tokens`) from the checkpoint's safetensors, applies `1 + w` to zero-centered Qwen3.5/Gemma HF and ModelOpt norm weights, and reads token labels from `tokenizer.json` (including `added_tokens`) or `vocab.json` when present. It refuses a lens or recording fitted for another model, revision or width, and a layer the recording does not hold. Output rows are layer-major: one JSON object a (stream, row, position, layer) with its top-k token ids, probabilities and labels.

No fitting code and no served readout route are part of TensorFold.
