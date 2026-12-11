# Qwen4 EXL3 CUDA qualification

[The GB10 receipt](gb10.json) records the implementation commit, checkpoint revisions, inputs, token IDs, reference margins and errors. The comparison uses one stream and a 1,048,576-token context. TensorFold stores plain FP16 linear weights as supplied and uses BF16 activations and KV.

## Reproduce the fidelity check

Use the ExLlamaV3 revision in the receipt and the same local EXL3 snapshot for both engines. Run each GPU process in sequence so it can use the whole device. The reference script serializes the input IDs and saves the full vocabulary logits for each prefix.

```sh
python3 tools/zig/qwen4_exl3_fidelity.py reference "$SNAPSHOT" "$EVIDENCE"
tf-cuda-test qwen4-exl3-logits "$SNAPSHOT" "$EVIDENCE"
```

Start the CUDA server for the free-running comparison.

```sh
TF_QWEN4_CUDA_EXL3=1 tensorfold-native serve "$SNAPSHOT" --name qwen4 --backend cuda --host 127.0.0.1 \
  --port 8888 --context 1048576 --parallel 1 --no-drafts --no-update-check
```

With the server running, collect its greedy continuations, then compare the saved arrays.

```sh
python3 tools/zig/qwen4_exl3_fidelity.py served "$EVIDENCE" http://127.0.0.1:8888 qwen4
python3 tools/zig/qwen4_exl3_fidelity.py compare "$EVIDENCE"
```

The test requires identical greedy continuations. At each teacher-forced step both engines receive the reference prefix. The comparison reports the maximum absolute logit error across the vocabulary and the top-token agreement for reference margins above 1.0. The absolute error limit of 0.5 and margin threshold were selected before the run. A failed gate produces exit status 1.

### Repeat the reference in fresh processes

The [repeatability measurements](reference-controls.json) cover the same four prompts and checkpoint on GB10. Two default ExLlamaV3 runs returned different fifth tokens for the code prompt (63 and 760). The largest score difference on their common histories was 4.14453125. The arithmetic and geography scores matched byte for byte across the two runs. TensorFold exceeded the 0.5 limit on both of those prompts.

The reference tool also supports a fixed prefill chunk size for diagnosis. Each invocation below starts a fresh reference process. Both keep the 1,048,576-token cache and use the original prompts and decoding settings.

```sh
python3 tools/zig/qwen4_exl3_fidelity.py reference "$SNAPSHOT" "$EVIDENCE/chunk-run-1" --prefill-chunk 16
python3 tools/zig/qwen4_exl3_fidelity.py reference "$SNAPSHOT" "$EVIDENCE/chunk-run-2" --prefill-chunk 16
```

Three runs of the standalone 16-token diagnostic produced identical scores across 25 steps and 248,320 vocabulary entries. Two runs of the command above disagreed on the fifth code token and differed by up to 4.845703125 on common histories. Against the standalone fixture, the CUDA server matched all four greedy continuations and all 25 teacher-forced choices. Its maximum absolute error was 5.28125. The original single-call qualification and its limits remain the review criteria.

A separate control rounded the attention and MLP inputs through BF16 inside ExLlamaV3 while keeping the token histories fixed. Rounding just the first block changed a final logit by 4.0546875. Rounding all 40 blocks changed a code token and produced a maximum error of 5.08203125. Repeating the unmodified forward in that same process reproduced every score. This isolates one precision loss in the native path, where these boundaries currently carry BF16.

## Existing formats and long retrieval

The TFQ5 and TFP6 checks replayed the same four input token sequences on the base and candidate builds. Each request used its reference continuation length as the token budget. The receipt includes the output of both builds for each checkpoint.

For the EXL3 long requests, the prompt put one key after the first 256 numbered inventory records, repeated the filler block, and asked for the key at the end. The server tokenizer verified each input length before submission. A pass requires the expected key, normal stop and a reported prompt-token count equal to the target. The receipt also records whether the answer matched the key exactly, including formatting.

```sh
python3 tools/zig/qwen4_exl3_retrieval.py http://127.0.0.1:8888 qwen4
```

## CUDA kernels

Run `tf-cuda-test qwen4-exl3-contract` on a CUDA build with controls. This uses the repository contract runner's non-finite, repeatability, shape, accumulation and live launch checks for the FP16 projection and FP32 expert combine. The scoped command initializes the Qwen4 fixtures directly. During this qualification, the unscoped runner aborted during unrelated Inkling2 fixture registration. [Complete device output](kernel-contract.txt)

The eight negative controls each failed at their intended gate. Launch records were measured for SM 80, 86, 89, 120 and 121 with CUDA 13.0. Device execution was on SM 121. The production `q4_mix_exl3` SM 121 disassembly matched the image embedded in the checkpoint-tested executable after the control variants were added.
