# Cohere Transcribe 2.0 (`cohere_asr_v2`)

Host only: nothing is served, no kernel is added, and the server still answers that no TensorFold release serves
`cohere_asr_v2` checkpoints. `--myelin-day0` refuses them by their `encoder_config`: Day-0 runs decoder-only text
models.

| Checkpoint | Parameters (BF16) | Stored |
| --- | --- | --- |
| [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 2,147,302,279 | 4.00 GiB |
| [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 456,018,823 | 0.85 GiB |

The model is `CohereAsrV2ForConditionalGeneration`: a Conformer encoder over 128 log-mel bins (a 2D-convolution
subsampler by 8, then Macaron blocks with rotary, q/k-normed self-attention and a depthwise convolution module),
a linear projection to the decoder's width, and a Transformer decoder with causal GQA self-attention,
cross-attention over the encoder and a tied head. Two fp32 alignment heads give word timestamps.

## What the host package checks

`zig/src/families/cohere_asr_v2/`:

- `config.zig` admits both releases' `config.json` with their own values and refuses, by key: another model type
  (Cohere ASR v1 named as such), a dtype other than `bfloat16`, rotary other than full `default`, an activation the
  reference does not run, a key no module reads, and geometry the reference cannot run (an even convolution kernel,
  a subsampling factor that is not a power of two, mel bins the subsampler's linear does not match, heads that do
  not group, layers past the encoder). Keys the releases omit are not defaulted, except those the reference reads
  with a fixed default: the subsampler's and the boundary head's activations and the encoder's `head_dim`.
- `layout.zig` names every stored tensor with its shape; its total plus the NeMo featurizer the releases also store
  (128 x 257 + 400 values, dropped on load) is each release's Hub parameter count. A header with a missing, extra,
  retyped or reshaped tensor is refused by name; a tied checkpoint that stores `proj_out.weight` must store the
  embedding's bytes.
- `detect.zig` classifies a `config.json` without refusing it: v2 when every marker present (`model_type`, the one
  listed architecture, `encoder_config.model_type`) names v2, v1 by its own names, conflicting when markers
  disagree, and `other` for every other model and for text that does not parse. It gives each claimed kind a
  one-line refusal. No serving path calls it yet.
- `frontend.zig` admits `preprocessor_config.json`: `sampling_rate` must be 16 kHz and `feature_size` the encoder's
  `num_mel_bins`; `n_fft`, `hop_length` and `win_length`, when present, must be the shared host front end's
  (`core/mel.zig`: 512, 160, 400). Keys it does not read are left alone until the processor's reference is staged.
  It also checks a stored featurizer against that geometry (filterbank `[1, mels, n_fft / 2 + 1]`, window
  `[win_length]`), and refuses a request's audio at any other rate, because nothing resamples.
- `index.zig` checks a sharded checkpoint's `model.safetensors.index.json` before any shard is opened. Every tensor
  must map to one `.safetensors` file beside the index, nothing else may be mapped (the featurizer, BatchNorm step
  counters and a tied `proj_out.weight` excepted), and a stated `total_size` may not be below the map's BF16 bytes.
- `encoder.zig`, `decoder.zig` and `alignment.zig` run the forward with each op's value in float64, stored where and
  as a torch BF16 forward with eager attention stores it: bf16 activations and logits, fp32 alignment heads.
  Padding follows the reference's masks; the decoder keeps self-attention keys and projects cross-attention keys
  once.
- `oracle.zig` is a second transliteration in the reference's own layouts, without a cache. The tests require the
  two to agree byte for byte on two synthetic checkpoints (the release's flags, and every flag flipped), padded and
  not, and require cached greedy decoding to equal a full rerun at every step.

```sh
zig build test-cohere-asr-v2-host
```

## Not in this package

The log-mel computation and the prompt template (the processor's side), a checkpoint loader from disk, kernels and
serving. Agreement with torch's own kernels is not yet measured on the released weights: torch sums in fp32 and
takes its rotary table from its own `pow` and `cos`, so a value that lands on a bf16 rounding boundary can differ.
That check needs the release's weights and stage dumps from the reference.
