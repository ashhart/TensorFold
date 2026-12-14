# Clef-2 decisions on GB10

## Current BF16 validation

Two DGX Sparks independently served [Cloudflare/clef-2 at 0fe0dd34](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df) on Linux SM121 with Zig 0.17.0 and CUDA 13.0. Each process used a single text lane, no drafts, an 8,192-token context and `TF_QWEN4_FAST_PROJ=1`. The default Spark build installs `libclef_cuda.so` next to the executable. Keep both files together. The BF16 decision path uses CUDA and cuBLAS without LibTorch or a precision flag. BF16 admission rejects other builds and a mismatch between the planned and loaded expert layout. The module requires the matching CUDA runtime and cuBLAS. These results do not cover TFQ weights, other GPU targets, generation or multimodal inputs.

Use the bundled Qwen4 Ultra tokenizer assets with the published BF16 snapshot. The runtime checks ranks and metadata against known hashes. Both the CUDA kernel and the Zig launcher need to come from the same revision.

```sh
zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc -j6
TF_QWEN4_FAST_PROJ=1 zig-out/native/bin/tensorfold-native serve "$SNAPSHOT" --name Cloudflare/clef-2 --backend cuda \
  --host 127.0.0.1 --port 8888 --no-drafts --parallel 1 --no-update-check

# In a second shell
python3 tools/clef2_smoke.py --check-reference
```

The two servers matched all 185 reference decisions. None of 450 raw scores crossed 0.5. Six repeat requests per server and the ordered responses across machines matched exactly. Both passed five smoke decisions, three refusal checks and the seven selected regression questions. The two response hashes use `sha256(json.dumps(replies, sort_keys=True).encode())` over the raw answers in fixture order.

| Records | Top matches | Crossings | Mean KL, nats | Max absolute shift | Response SHA-256 |
|---|---:|---:|---:|---:|---|
| Original 32 | 89/89 | 0/210 | 0.000002896 | 0.002254 | `db8e63a8c940e2e2362a7056e95fe9e5b8c1fc4f793288fcaa708f74323e162f` |
| Independent 32 | 96/96 | 0/240 | 0.000004605 | 0.003652 | `a48f1846bec7ba0bba21f21250c9a34faa0017b9bef04f40907bb0e690ccf986` |

The tested server at `411183c0` had SHA-256 `14724e8baea829c1d9babe5cc4218bad57ee9cb2c16c75ec6cd9ee4d5237d0b2` and the library had SHA-256 `ce423d06882baff0d899b661e58f5bef9363c3a7f0ba9a941ba2f138a4a69031`. Both processes mapped this library and cuBLAS. The server used packed experts. A separate comparison at `312bfdba` with unpacked weights matched 202 intermediate tensors and the BF16 handoff exactly for each of 64 records, including 8,192 tokens. After the loader and ABI changes, the compiled host code section and disassembled device instructions of the backbone matched the earlier library. Both final servers reproduced both previous response hashes. The API still has small probability differences after the joint head. The full comparison used local fixtures. The seven focused cases below are included in the checkout. The two original urgency levels now read 0.521152 for Today and 0.512514 for Can wait, against 0.519546 and 0.513817 in the reference.

## Run the regression checks

Run `python3 tools/clef2_smoke.py --check-reference` against the local server. The ordinary smoke test checks basic API behavior. This additional check exercises seven selected score questions where the native CUDA path differed from the pinned reference. It exits nonzero if the highest probability level changes or an individual level crosses 0.5. It checks every level before reporting the result. These cases were selected after observing failures. They cannot estimate an error rate.

The comparison uses the checkpoint revision above, the published record encoder and joint head, Transformers 5.27.0 with SDPA, and PyTorch 2.14.1+cu130 with CUDA BF16 autocast. Each record is evaluated separately without padding or cached state. The reference probabilities in the test are rounded to nine decimal places. The threshold is a diagnostic for raw options. It does not apply to the aggregate score, and it does not define an accepted error tolerance.

## Earlier baseline at 9183e762

The local integration at `963cc168` combines the CUDA decision branch and the host build fix with `9183e762`. The GB10 server was built with `zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc -j6`. Its SHA-256 was `3a6a41a9fb33cfbbed0eb7f05b4dec42954a84d84689451c08ab946f62da1d67`. The API used the same BF16 checkpoint, one lane, no drafting, 8,192 tokens and `TF_QWEN4_FAST_PROJ=1`. The process owning the loopback socket was checked at the beginning and end.

The original 32 records included five invoices of 2,048 through 2,051 and 8,192 tokens. An independent set added 16 support and 16 delivery records, including Hindi and Chinese. The reference was computed separately. All 64 native replies matched the previous native build at `87630999`, including the following discrepancies against the reference.

| Set | Top matches | Raw options crossing 0.5 | Mean KL, nats | Max absolute probability shift |
|---|---:|---:|---:|---:|
| Original | 89/89 | 2/210 | 0.003686 | 0.208158 |
| Independent | 95/96 | 4/240 | 0.004371 | 0.259899 |

The earlier build chose Can wait on the chargeback question. The full-record build restored Today. The largest shift was on a delivery confirmation, where the probability of true rose from 0.206946 to 0.466846. The seven targeted checks now cover the changed ranking and all six crossings.

## What changed in the backbone

The first input mixer on the maintenance record already differed in 122 of 616,448 BF16 elements. Replaying reference rows rounded to BF16 through the CUDA joint head preserved the threshold decisions. The BF16 implementation keeps the same joint head and computes complete records in a separate CUDA module. It uses FP32 residuals after the first block, 64-token gated delta solves, ordered expert mixing and BF16 products for sparse selection. Restoring the sparse selection arithmetic removed an intermediate difference on the 8,192-token record.

## Kernel and host validation

The SM121 runner loaded the same 35 compiled Clef kernels as the server library. All symbol names and register and shared-memory records matched. Two injection cases exercise separate rounding rules on one specialization. Each positive case has a deliberately broken control. The first filter covers the backbone, the complete joint head and the K32 registration prerequisite. The second selects the lexical launch by symbol as well, so the limits audit covers all 35 backbone kernels and the updated lexical kernel.

The debug CUDA runner included the independent NVFP4 K32 registration fix `1adab0de`. It selects up, down and the control by name during initialization. The same fix is needed even for filtered runs because the runner constructs every group before filtering. It changes no serving code. The runner was linked with the build’s Zig arguments and the matching versioned joint image. A stale image from before the layout change was rejected at symbol lookup.

```sh
zig build install-cuda-contract-runner -Dsm=121 -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=debug -j6
zig-out/bin/tf-cuda-test kernel-contract clef_cuda 'joint schema' 'K32 tile' --jobs 6
zig-out/bin/tf-cuda-test kernel-contract clef_cuda tf_js_lex_sums_v2 \
  'control shapes: joint schema lex sums' 'control shapes: joint schema row-major lex sums' --jobs 5
```

```text
(filtered) SUMMARY 53 kernels: 53 pass gates 1-4, 0 fail, 0 known findings; 52 controls: 52 red as planted, 0 missed; 0 limit problems; gates 173321 ms, limits 22 ms
(filtered) SUMMARY 38 kernels: 38 pass gates 1-4, 0 fail, 0 known findings; 38 controls: 38 red as planted, 0 missed; 0 limit problems; gates 147613 ms, limits 15 ms
```

The direct layout test matched both table formats at widths 2,048 and 4,096 and detected the wrong layout at each width. NVCC reported 34/42/42/36/36 registers for the lexical kernel on SM80/86/89/120/121, with no local or shared bytes. Only SM121 ran on hardware.

The host suite covering contract gates, image lookup, Qwen4 and CUDA body checks passed 963/963. After hardening admission and versioning the lexical kernel, the focused host and cross-build run passed 416/416. The standalone admission, geometry, indexing and layout tests passed 4/4.
