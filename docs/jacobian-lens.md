# Offline Jacobian-lens readout

`tools/jacobian_lens_readout.py` is a standalone, host-only CLI for issue #3788. It reads a compatible
completed `--record` stream folder, a local Jacobian lens safetensors file and a local plain HF Qwen3.5
checkpoint's final norm and unembedding, then emits top-k token predictions for every recorded row and
selected tapped layer. It uses only the Python standard library and NumPy. It does not import the engine,
run a model, use a GPU, open a tokenizer, construct a fitter, download weights, or claim device precision.

This slice is the offline reader only. Nothing on the served path changes, and the tool is not a server
readout or a live capture command.

## Usage

```sh
python3 tools/jacobian_lens_readout.py --recording rows/1234-0/0 \
  --model checkpoint --model-id example/model --revision abc123 \
  --lens lens.safetensors --top-k 5
```

Required arguments:

- `--recording BASE|N.json|RUN_DIR` selects one completed stream prefix (the path without its extension,
  or its `.json` summary), or one run directory containing direct canonical numeric stream summaries (`0` or
  a nonzero decimal without leading zeros). Directory streams are sorted numerically. Unrelated files and
  `.top` files are ignored. A directory with no numeric summaries is refused, noncanonical numeric names
  such as `03` are refused, and an orphan numeric `.st`, `.tok`, `.pos` or `.kind` without its exact summary
  is refused so incomplete streams cannot silently disappear. Search is never recursive across process
  directories.
- `--model DIR` points at a local plain HF Qwen3.5 checkpoint directory.
- `--lens FILE` points at a local Jacobian lens safetensors file.

Optional arguments:

- `--model-id ID` and `--revision REV` are independent target declarations. They are required for the
  corresponding value when the root `config.json` does not declare it. A CLI value that conflicts with a
  config declaration is refused. The lens is never used as its own target. Ordinary HF configs may omit both
  fields; in that case the caller supplies the checkpoint provenance, ideally an immutable commit. This does
  not authenticate the weight files.
- `--top-k K` defaults to 5 and must be between 1 and `vocab_size` inclusive.
- `--layers L[,L...]` restricts output to unique canonical nonnegative decimal layer indices. The default is
  every tap of every selected stream. Every requested layer must be tapped in every selected stream and have
  a `J` matrix. A full lens with extra matrices for a smaller recording is allowed. Without a filter, any
  tapped layer missing its matrix is refused. All lens headers and tap bounds are checked even with a filter.

Exit status is 0 for success and `--help`, 2 for command syntax errors, and 1 for input, I/O, validation,
missing NumPy or numeric failures. Preflight validates the config, lens, model tensor descriptors, every
selected stream and the layer selection before emitting anything or projecting a row. A late I/O or numeric
error can leave partial stdout; discard output whenever the exit status is nonzero. Stdout carries JSON Lines
only; warnings and short errors go to stderr. Argparse abbreviations are disabled, and argparse help/message
writes propagate write errors instead of swallowing them. Stdout bytes, including argparse help/messages and
JSONL rows, go through an explicit UTF-8 byte writer that loops `os.write` over short writes and EINTR and
raises an I/O error on no progress, so byte-limited or truncated stdout never returns success and no output
remains in Python's stdout buffer. Stdout write and final-flush errors on every exit path, including
`--help`/argparse `SystemExit`, normal output, and error returns, are caught: a closed pipe prints a short
`BrokenPipe` error, other stdout errors such as `OSError` print a short `IOError` error, the stdout descriptor
is redirected to `/dev/null` to prevent a second shutdown flush error, and the process exits 1 without a
traceback. When stdout is healthy, the original status is preserved: 0 for help or success, 2 for syntax
errors, and 1 for validation, I/O or numeric errors.

## Output schema

One JSON object is emitted per selected stream, selected layer and recorded row, in numeric stream order,
numeric layer order, then file row order:

```json
{"stream":"0","row":0,"position":7,"token":3,"kind":0,"layer":2,"top":[[0,0.25]]}
```

- `stream` is the numeric stream basename as a string, and `row` is zero-based within that stream's file.
- `position`, `token` and `kind` describe the input row exactly as recorded: `position` is the absolute cache
  position, `token` is the context token ID, and `kind` is 0 for a position below `prompt_len` and 1
  otherwise.
- `layer` is the numeric zero-based tapped layer. The tap's original slot in the summary is used to read its
  row bytes, never the tap's sorted rank.
- `top` contains `[token_id, probability]` pairs ranked by descending logits, with exact ties broken toward
  the lower token ID. Probabilities are full-vocabulary float64 softmax values from the float32 logits, never
  renormalized over `k`. Numbers are finite JSON values with no display rounding.

The prediction at position `p` is a readout of that recorded row, conceptually for `p + 1`, never a
comparison with the observed token at `p`. No comparison with `.top` is performed and `.top` is not needed.

## Recording contract

The reader follows `zig/src/core/lanes/recorder.zig` output. In a run directory `DIR/<pid>-<k>/`, streams are
`<n>.*` starting at `n = 0`; the summary `<n>.json` is written when the stream closes. A selected stream must
have a UTF-8 JSON object summary with:

- positive integers `rows` and `row_bytes`, and nonnegative integers `first_row` and `prompt_len`;
- a nonempty list of unique nonnegative integer `taps` in `[0, num_hidden_layers)`;
- `dtype` exactly `"bf16"` and `row_bytes = 2 * T * hidden_size` for `T = len(taps)`;
- no non-null `gap`; a missing or null `gap` is accepted, while a non-null gap raises `RecordingGap` with its
  reason (including `"a one-token round"`);
- optional `model_id`, `revision` and `hidden_size` fields, each cross-checked against the target when present.

Booleans are rejected as dimensions or indices. `top_k` is ignored. Zero-row summaries and empty runs are
refused. A stream's summary does not establish family, normalization, model identity or revision: the caller
must verify that the bytes are compatible with this reader.

Files are native little-endian bytes with no prefixes, padding or trailing partial writes. Exact sizes are
required:

| Suffix | Bytes | Interpretation |
| --- | ---: | --- |
| `.tok` | `4 * rows` | little-endian u32 context token IDs, each below `vocab_size` |
| `.pos` | `4 * rows` | little-endian u32 cache positions equal to `first_row + row`, with no wrap |
| `.kind` | `rows` | u8, 0 for position below `prompt_len`, 1 otherwise |
| `.st` | `rows * row_bytes` | raw BF16, C order `[rows, T, hidden]`, byte offset `2 * ((r * T + t) * hidden + c)` |
| `.top` | optional | ignored by this tool |

The recorder copies backend bytes verbatim. The supported residual interpretation is the Qwen3.5 tap
captured after block `i` when `t == i`, before final norm (`cuda_forward.zig` `captureTap` and
`qwen35_rows.cuh` `tf_q35_tap`). Layer indices are zero-based; the hidden width is always `H`
(`hidden_size`), with the kernel writing BF16 values of merged `H`, or BF16 `(H + R)` when pending, both
`H` wide. The recorder's device ring is `[position % capacity, tap slot, channel]`, so a compatible `.st` file must
already be linearized into committed row order. This tool does not reconstruct a ring, shift layer numbers,
or infer residual status from width alone. Cached prefix rows are absent; the first prompt row present can
have a nonzero position.

## Lens contract

Lens files are safetensors files. The reader reads the first 8 bytes as a little-endian unsigned `Q` header
length `N`, requires `0 < N <= 100000000` and `8 + N <= file size`, and decodes exactly `N` bytes of UTF-8
JSON object, accepting trailing spaces and unpadded headers. Duplicate JSON keys are rejected. Each tensor
entry has `dtype`, `shape` and `data_offsets`; dimensions and offsets must be nonnegative integers,
`begin <= end <= payload_size`, and the byte count must equal the product of the shape times the element
size. Invalid JSON, bad offsets, overlapping tensors, short reads and out-of-file ranges are refused as
`BadSafetensors`. Tensor layout is contiguous C order and little-endian.

Lens admission mirrors `zig/src/core/jacobian_lens.zig` `readLayers`:

- `__metadata__` must be an object with nonempty string `model_id`, `revision` and `fit_settings`. Extra
  metadata is allowed and `fit_settings` is opaque. Missing, empty or mistyped fields raise
  `BadLensMetadata`.
- `model_id` and `revision` must exactly equal the target strings, or the tool raises `LensModelMismatch` or
  `LensRevisionMismatch`.
- At least one tensor is required (`EmptyLens`). Every nonmetadata key must fully match ASCII
  `J[.](0|[1-9][0-9]*)` with a suffix fitting u32 (`BadLensLayerName`). Layer names such as `J.02`, non-ASCII
  digits and overflow are refused.
- Every tensor layer must be below `num_hidden_layers` (`LensLayerOutOfRange`), use BF16 only
  (`LensDTypeMismatch`), and have rank 2 with shape `[d, d]` (`LensWidthMismatch`). Sparse and unsorted keys
  are accepted; validated matrices are loaded one at a time.

## Qwen3.5 checkpoint contract

The local model directory must contain `config.json` with root `model_type` exactly `qwen3_5`. When
`text_config` is present it must be an object and supplies the geometry; otherwise the root supplies it. The
text config must provide positive integers `hidden_size` (`d`), `num_hidden_layers` (`L`) and `vocab_size`
(`V`), and a finite positive `rms_norm_eps`. Epsilon is never guessed from lens `fit_settings`.

`tie_word_embeddings` follows `qwen3_5/config.zig`: read a boolean from `text_config` then root, absent means
false, non-booleans and root/text disagreements are refused as `BadTiedHead` with the config path in the
diagnostic. Quantized formats (`quantization`, `quantization_config`) are refused by name with
`UnsupportedModel`. Recognized logit scaling keys are `logit_scale`, `logits_scale`, `logit_scaling`,
`logits_scaling` and `output_multiplier`; any present non-null value other than 1 is refused by name.
Recognized softcap keys are `logit_softcap`, `logits_softcap`, `logit_softcapping`, `final_logit_softcap`,
`final_logit_softcapping` and `softcap`; any present non-null value other than 0 is refused by name. Missing,
null and trivial identity values are accepted so legitimate configs load. Unsupported output or norm bias
tensors (`lm_head.bias`, `model.norm.bias`, their text/language_model-prefixed variants and tied embedding
biases) are refused by name as `UnsupportedModel` in both single-file and indexed layouts rather than
ignored. A generic LayerNorm, bias, gain override or extra logit scale is not supported.

Weights come from `model.safetensors` or, when present (preferred), `model.safetensors.index.json`'s
`weight_map` mapping keys to local shard basenames. Index JSON must be valid with no duplicate keys, every
referenced name must be a plain basename without absolute or traversal paths, and required keys must resolve
to shards that actually contain them; otherwise `BadShardIndex` is raised. Headers are read once per needed
shard and tensor bytes are read by seek/tile rather than loading whole shards.

Plain HF layouts:

- Prefixed layout: `model.language_model.norm.weight` of shape `[d]`; when untied, `lm_head.weight` of shape
  `[V, d]`; when tied, `model.language_model.embed_tokens.weight` of shape `[V, d]`.
- Plain text-only layout: `model.norm.weight` of shape `[d]`; when untied, `lm_head.weight`; when tied,
  `model.embed_tokens.weight` of shape `[V, d]`.

Both layouts present is an ambiguous layout and is refused. A missing norm, head or tied embedding raises
`MissingModelTensor`; embeddings are never silently substituted for a missing untied head, and an
`lm_head` is never silently substituted for a missing tied embedding. MLX-style `language_model.model.*`
keys (whose norm is already shifted), packed heads, adapters and quantized weight names are excluded. Only
consumed tensors are validated; their shapes must match (`ModelShapeMismatch`), and only BF16, F16 and F32 are
supported (`ModelDTypeMismatch`). BF16 values are converted by shifting the native uint32 of each `<u2` word
left 16 and viewing as native float32; F16/F32 are cast to float32. Nonfinite inputs or intermediates raise
`NonFiniteReadout`.

## Projection and ranking math

Jacobian matrices are stored as `J[output, input]` of shape `[d, d]`. For each recorded raw row vector `h`:

1. `x = J @ h` using float32 dot products (equivalently batched `H @ J.T`).
2. `y = x / sqrt(mean(x * x) + eps) * (1 + raw_norm_weight)` using float32 RMS reduction and gains. HF
   Qwen3.5 stores the offset from unit gain, so `1 + raw_norm_weight` is applied once after the Jacobian.
3. `logits = W @ y` using float32 dot products against the unembedding `W` read in vocabulary tiles (4096
   rows per tile).
4. Stable full-vocabulary softmax is computed in float64 from those float32 logits by subtracting the maximum
   before `exp` and dividing by the full sum. Ranking is descending logits with exact ties going to lower
   token ID, implemented as stable argsort of negative logits in original ID order.

Converted RMS epsilon must remain finite and positive in float32. Nonfinite projection values, RMS squares,
mean reductions, denominators, normalized quotients, gains, logits or probabilities raise
`NonFiniteReadout`; NumPy runtime warnings are suppressed and finite inputs that overflow float32 squares are
refused instead of producing a uniform distribution. This is an offline estimate. It makes no device
bit-equivalence or model quality claim; the logit lens is the identity-Jacobian control.

## Errors

Errors are short single-line stderr messages with a category, path and offending key/layer or expected and
actual values, with no traceback for malformed inputs. All input JSON (configs, shard indexes, safetensors
headers and recording summaries) refuses duplicate keys, nonstandard constants and JSON nesting deeper than
128 under the corresponding input error category. Categories include:

- Config and identity: `BadModelConfig`, `UnsupportedModel`, `BadTiedHead`, `MissingModelIdentity`,
  `ModelIdentityConflict`.
- Lens: `BadSafetensors`, `BadLensMetadata`, `LensModelMismatch`, `LensRevisionMismatch`, `EmptyLens`,
  `BadLensLayerName`, `LensLayerOutOfRange`, `LensDTypeMismatch`, `LensWidthMismatch`.
- Model tensors: `MissingModelTensor`, `ModelShapeMismatch`, `ModelDTypeMismatch`, `BadShardIndex`.
- Recording and selection: `BadRecordingSummary`, `RecordingGap`, `RecordingDTypeMismatch`,
  `RecordingWidthMismatch`, `RecordingLayerOutOfRange`, `RecordingIdentityMismatch`, `BadRecordingSize`,
  `BadRecordingToken`, `BadRecordingPosition`, `BadRecordingKind`, `MissingRecordedLayer`,
  `MissingLensLayer`.
- CLI and numeric: `BadTopK`, `BadLayerFilter`, `MissingNumPy`, `NonFiniteReadout`, `BrokenPipe`.

Main's recorder summaries contain no recorded model identity. When selected streams lack recorded
`model_id`/`revision`, the tool warns once on stderr that checkpoint provenance must be verified by the
caller. Recordings supplied by other tools may include those fields; mismatches raise
`RecordingIdentityMismatch`.

## Memory bounds and synthetic validation

Recordings are mapped read-only during output. JSON summary files are read whole, while `.st`, `.tok`, `.pos`
and `.kind` files are checked in chunks during preflight. Lens matrices are read one at a time, the
unembedding is streamed in vocabulary tiles, and JSON is written row by row without collecting all output.
The tool avoids widening an entire large unembedding or materializing every Jacobian.

`tools/tests/test_jacobian_lens_readout.py` is a standard-library `unittest` suite that uses synthetic
temporary fixtures only: no checked-in weights, no GPU, no model download and no engine import. It checks
known-answer top-k results, schema and ordering, single-base/summary/directory selection, layer filters and
defaults, epsilon and nonuniform-gain effects, a planted transposed-`J` negative control, indexed split tied
model tensors with F16/F32 dtypes, identity-`J` readout, high-magnitude stable softmax, vocabulary crossing
the tile boundary, and table-driven refusals with no stdout on preflight failure. The class skips cleanly at
class level when NumPy is unavailable.

With the cached offline NumPy 2.5.5 environment on Python 3.12:

```sh
/opt/homebrew/bin/uv run --offline --no-project --python /opt/homebrew/bin/python3.12 \
  --with numpy==2.5.5 python -B -m unittest discover -s tools/tests \
  -p 'test_jacobian_lens_readout.py' -v
/opt/homebrew/bin/uv run --offline --no-project --python /opt/homebrew/bin/python3.12 \
  --with numpy==2.5.5 python -B tools/jacobian_lens_readout.py --help
```

A system Python without NumPy discovers the suite and skips cleanly:

```sh
/usr/bin/python3 -B -m unittest discover -s tools/tests -p 'test_jacobian_lens_readout.py' -v
```

These synthetic tests establish only the tool's parsing, math and refusal behavior. No real-model readout
receipts, checkpoint quality numbers or GPU results are claimed here.

## Assumptions, limits and remaining gaps

- **No CUDA `--record` lens selection or Qwen tap readback.** `--record` still records its existing taps from
  the CUDA Nemotron path; Qwen3.5 CUDA does not expose host-ready rows for this reader, and the engine tap cap
  and drafted-wrapper forwarding remain open. Compatible streams must be synthetic or supplied externally.
- **No live capture.** The tool reads completed streams only; it does not reconstruct rings, infer residual
  status from width, or append uncommitted sampled tokens.
- **No real-model receipts.** Real Qwen3.5 checkpoint readouts, quality comparisons (BF16 vs NVFP4) and
  device or speed gates remain to be run elsewhere; nothing here qualifies a GPU or checkpoint.
- **Identity is declarative, not authenticated.** Recorded identity fields and CLI/config provenance are
  declarations only; a recording without identity requires caller verification, ideally against an immutable
  commit.
- **Fitting stays external.** This repository does not fit Jacobian lenses; the matrix producer and its
  calibration data are outside TensorFold.
- **Served readout is excluded.** No `/v1/lens` route or logprob field, no server changes and no inference
  behavior changes are proposed by this tool.
- **Restricted model formats.** Only little-endian recordings and plain HF Qwen3.5 dense configs with
  RMSNorm `(1 + w)` gain and BF16/F16/F32 consumed tensors are supported. Quantized weights, MLX shifted
  norms, packed heads, adapters, generic LayerNorm/bias/gain overrides and nontrivial logit scaling or
  softcaps are refused rather than approximated.
- **Offline estimate precision.** Projection and norms use float32; stable full-vocabulary softmax uses
  float64 probabilities, while descending ranking uses the float32 logits with exact ties toward the lower
  token ID. #6880 used float64 throughout. Results are not expected to be bit-identical to device logits, and
  `.top` logprob rows are never compared.
