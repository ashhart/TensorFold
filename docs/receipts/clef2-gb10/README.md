# Clef-2 decisions on GB10

## Reproduce the 96-record BF16 check

Run the server as shown below with the pinned BF16 checkpoint and the library from the same build. In another shell, run the following command from the repository root with Python 3.10 or later.

```sh
python3 -I -B docs/receipts/clef2-gb10/clef_replay.py
```

The standard-library client sends synthetic records only to the local decision endpoint on port 8888. The fixture contains the questions, compact states, token counts and reference distributions. The client checks fixture identity, request order, option mapping, answers, usage, stability and the three ordered response hashes below. It reports changes in top options, crossings of 0.5 and the proposed 0.005 maximum absolute shift separately. A mismatch exits nonzero.

On Linux aarch64 GB10 at `d56a7e6b0`, a fresh offline reference run reproduced all 185 stored distributions from the first two sets exactly and recomputed the third set. The release server matched the three response hashes below, with 281/281 top choices and no crossings across 722 options. The largest shift was 0.004191935 on the refund option. The proposed bound still needs maintainer sign-off. The serve command, weights, software versions and numerical scope are unchanged from the receipt below.

| Rebuilt artifact | SHA-256 |
|---|---|
| Server owning the socket before and after replay | `edfcbd1605c675b655e9be1e0e12836b61fe1e2ab8f4b619233e44fe98112424` |
| Adjacent library verified in process maps | `102a78c87e86e7fdd9226d24b59568fe78d7e8802d11ddb17c09f27ed0de429c` |
| Joint image embedded in server and test runner | `6c1b36f0619c56c046b2eaae15c8e522157cbf5070d2d9c83d90c07db1c6a63b` |

For ordinary Qwen4-35B-A3B TFQ-Ultra generation, the lexical parent `73573fe15` and `d56a7e6b0` both ran with the projection override unset. Both produced identical greedy token IDs and text on 10- and 236-token prompts before and after a counted streaming disconnect. Neither loaded the Clef library. On the decision service, disconnecting an active 8,192-token request and then replaying 258 and 2,049 tokens reproduced both replies on the same process.

## BF16 execution at `65f68acb7`

The CUDA decision build used `65f68acb7d980de07bb1dbe4d61de16478af0292` on top of lexical parent `73573fe158b606a42059c40de4e31343c5c21a83`. The server and Windows cross-build used these sources directly. The separate K32 prerequisite below applies only to the contract runner.

A DGX Spark served [Cloudflare/clef-2 at 0fe0dd34](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df) on Linux SM121 with Zig 0.17.0 and CUDA 13.0. Each process used a single text lane, no drafts, an 8,192-token context and `TF_QWEN4_FAST_PROJ=1`. The default Spark build installs `libclef_cuda.so` next to the executable. Keep both files together. The BF16 decision path uses CUDA and cuBLAS without LibTorch or a precision flag. BF16 admission rejects other builds and a mismatch between the planned and loaded expert layout. The module requires the matching CUDA runtime and cuBLAS. These results do not cover TFQ weights, other GPU targets, generation or multimodal inputs.

Use the bundled Qwen4 Ultra tokenizer assets with the published BF16 snapshot. The runtime checks ranks and metadata against known hashes. Both the CUDA kernel and the Zig launcher need to come from the same revision.

```sh
zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc -j6
TF_QWEN4_FAST_PROJ=1 zig-out/native/bin/tensorfold-native serve "$SNAPSHOT" --name Cloudflare/clef-2 --backend cuda \
  --host 127.0.0.1 --port 8888 --no-drafts --parallel 1 --no-update-check

# In a second shell
python3 tools/clef2_smoke.py --check-reference
```

The full run used three local suites of 32 records each. Across 281 questions, every highest-probability option matched. None of the 722 raw options crossed 0.5. All three ordered response hashes matched earlier runs, including answers, probabilities and usage. Three requests per suite repeated exactly. The hashes use `sha256(json.dumps(replies, sort_keys=True).encode())` in fixture order.

The proposed regression limits for these fixtures are zero top changes, zero crossings of the raw option threshold `p >= 0.5` and absolute probability error at most 0.005. The largest observed change was 0.004192 on a refund option, from 0.491203 to 0.495395. The limits are proposed for review. Other thresholds, inputs and aggregate scores need separate qualification.

| Records | Top matches | Crossings | Mean KL, nats | Max absolute shift | Response SHA-256 |
|---|---:|---:|---:|---:|---|
| Original 32 | 89/89 | 0/210 | 0.000002896 | 0.002254 | `db8e63a8c940e2e2362a7056e95fe9e5b8c1fc4f793288fcaa708f74323e162f` |
| Independent 32 | 96/96 | 0/240 | 0.000004605 | 0.003652 | `a48f1846bec7ba0bba21f21250c9a34faa0017b9bef04f40907bb0e690ccf986` |
| Scheduling and returns 32 | 96/96 | 0/272 | 0.000004359 | 0.004192 | `73ddc024d90f8a90a0b54a6a64ee005f84921f0fca204f1598ab5be8c78bedfa` |

The API used packed experts. The reference probe used the same shared library before the Zig cleanup change. With unpacked reference weights the same library matched 202 intermediate tensors and the BF16 handoff exactly on each of the 96 records, including 8,192 tokens. The packed joint head returned identical logits for all 210 options in the original set when consuming 16 rows at a time or the entire record.

### Artifacts

| Artifact | SHA-256 |
|---|---|
| SM121 server | `cecefc492c36192dd5a8d48cd9f55e12bdde9401346fa6a1a54052a865f77f94` |
| Mapped `libclef_cuda.so` | `4a7c866d7944ed1622582a7a8fb0d4c7067228be8f3a22e63bcc0e5f2fdc13e9` |
| SM121 joint image in server and runner | `6c1b36f0619c56c046b2eaae15c8e522157cbf5070d2d9c83d90c07db1c6a63b` |
| SM121 Clef contract image | `01790bc8990fefdb6f9718f37edaac619708414a1122fb859578384b957c0eb2` |
| SM121 contract runner | `c4b7f71df4b64292d357dc1ad9d0d1daf6dea6f3719abde6b0b819d0f81b6a39` |
| Windows x86-64 SM120 executable | `470fb1a0ba05c5adda4a6875fcd4458afe5e4c5adeda412f24be425b8b4b5bc4` |
| SM120 joint image in both Windows executables | `1bd9c8d4dc514abad47d147b841fb8522c5d70c9838252cb631aca45f4bf69e1` |

### Failure and lifetime checks

An ABI 1 library in place of the required ABI 2 library caused a clean startup refusal with `IncompatibleClefPrecision` and exit code 1. The host test injects the attachment error twice and checks owner release each time. Before the hook initialization fix the same test crashed in `reclaimDrained`. The lane tests cover cancellation, failed consumption, ordered borrowed rows, release before reuse and rejection of incomplete readouts. The CUDA probe rejected an invalid expert shape, lengths 0 and 8,193, missing bindings and re-entry while rows were borrowed. Subsequent valid records matched after clearing the owner.

The HTTP smoke passed five decisions, three invalid requests and exact replay. All seven selected score regressions passed. The checkout includes the focused smoke fixtures. The full local suites measure behavior on those records and cannot establish general calibration.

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

The SM121 runner exercised all 35 Clef kernel specializations from the server library's translation unit. All symbol names and register and shared-memory records matched. Two injection cases exercise separate rounding rules on one specialization. Each positive case has a deliberately broken control. The first filter covers the backbone, the complete joint head and the K32 registration prerequisite. The second selects the lexical launch by symbol as well, so the limits audit covers all 35 backbone kernels and the updated lexical kernel.

The debug CUDA runner used local execution revision `7bc4ac48a007ac020005af1f8119cdf41170020e`. Its only change from the tested server sources was the [K32 registration fix from #6337](https://github.com/ashhart/TensorFold/pull/6337/commits/3fa64a8114d7f8b020912b6394927c71981c6888). It selects up, down and the control by name during initialization. The same fix is needed even for filtered runs because the runner constructs every group before filtering. It changes no serving code. The final runner and executables were linked by replaying the build's Zig arguments with matching NVCC images. The library and images were reused across the host cleanup fix, which changed only the Zig host and its test. A stale image from before the layout change was rejected at symbol lookup.

```sh
# Apply the independent K32 registration fix to the runner checkout first.
zig build install-cuda-contract-runner -Dsm=121 -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=debug -j6
zig-out/bin/tf-cuda-test kernel-contract clef_cuda 'joint schema' 'K32 tile' --jobs 6
zig-out/bin/tf-cuda-test kernel-contract clef_cuda tf_js_lex_sums_v2 \
  'control shapes: joint schema lex sums' 'control shapes: joint schema row-major lex sums' --jobs 5
```

```text
(filtered) SUMMARY 53 kernels: 53 pass gates 1-4, 0 fail, 0 known findings; 52 controls: 52 red as planted, 0 missed; 0 limit problems; gates 170428 ms, limits 23 ms
(filtered) SUMMARY 38 kernels: 38 pass gates 1-4, 0 fail, 0 known findings; 38 controls: 38 red as planted, 0 missed; 0 limit problems; gates 145771 ms, limits 15 ms
```

The direct layout test matched both table formats at widths 2,048 and 4,096 and detected the wrong layout at each width. NVCC reported 34/42/42/36/36 registers for the lexical kernel on SM80/86/89/120/121, with no local or shared bytes. Only SM121 ran on hardware.

The host and cross-compile suite passed 162/162 steps with 1,094 tests passing and one skipped. All five standalone precision tests passed on macOS. The Windows CUDA products for the parent and child both linked with the versioned lexical image. The Windows check covers compilation and linking only. The full-record BF16 module requires Linux SM121.

```sh
zig build -Dgpu=sm_120 -Dtarget=x86_64-windows-gnu -Dcpu=x86_64_v4 -Dnvcc=/usr/local/cuda/bin/nvcc -j5
bash zig/tests/cuda/joint_lex_abi.sh
```

The ABI test also ran with a five-argument image built from `cbb2e25b9`. Symbol lookup refused it before launch. The current image produced 64 exact row-major sums. Across the two layout fixtures the packed outputs matched all 24,576 FP32 values from that earlier kernel byte for byte.
