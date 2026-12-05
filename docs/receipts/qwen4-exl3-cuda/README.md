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
tensorfold-native serve "$SNAPSHOT" --name qwen4 --backend cuda --host 127.0.0.1 \
  --port 8888 --context 1048576 --parallel 1 --no-drafts --no-update-check
```

With the server running, collect its greedy continuations, then compare the saved arrays.

```sh
python3 tools/zig/qwen4_exl3_fidelity.py served "$EVIDENCE" http://127.0.0.1:8888 qwen4
python3 tools/zig/qwen4_exl3_fidelity.py compare "$EVIDENCE"
```

The test requires identical greedy continuations. At each teacher-forced step both engines receive the reference prefix. The comparison reports the maximum absolute logit error across the vocabulary and the top-token agreement for reference margins above 1.0. The absolute error limit of 0.5 and margin threshold were selected before the run. A failed gate produces exit status 1.

## Existing formats and long retrieval

The TFQ5 and TFP6 checks replayed the same four input token sequences on the base and candidate builds. Each request used its reference continuation length as the token budget. The receipt includes the output of both builds for each checkpoint.

For the EXL3 long requests, the prompt put one key after the first 256 numbered inventory records, repeated the filler block, and asked for the key at the end. The server tokenizer verified each input length before submission. A pass requires the expected key, normal stop and a reported prompt-token count equal to the target. The receipt also records whether the answer matched the key exactly, including formatting.

```sh
python3 tools/zig/qwen4_exl3_retrieval.py http://127.0.0.1:8888 qwen4
```

## CUDA kernels

Run `tf-cuda-test qwen4-exl3-contract` on a CUDA build with controls. This uses the repository contract runner's non-finite, repeatability, shape, accumulation and live launch checks for the FP16 projection and FP32 expert combine. The scoped command initializes the Qwen4 fixtures directly. During this qualification, the unscoped runner aborted during unrelated Inkling2 fixture registration. [Complete device output](kernel-contract.txt)

The eight negative controls each failed at their intended gate. Launch records were measured for SM 80, 86, 89, 120 and 121 with CUDA 13.0. Device execution was on SM 121. The production `q4_mix_exl3` SM 121 disassembly matched the image embedded in the checkpoint-tested executable after the control variants were added.
