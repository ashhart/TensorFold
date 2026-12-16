# Clef-2 decisions on GB10

## Images and video with BF16 CUDA

Use the pinned checkpoint, tokenizer and single-lane serve command below with `--vision` added. Send `images` and `videos` as optional arrays of inline data URLs alongside `state` and `questions` at `/v1/systemone`. The processor places all images first, then the clips in order, then the state. Only the state can be truncated. Media and the question schema must fit the 8,192-token record. The default image budget is 4,096 tokens shared across up to four images. Remote URLs are refused.

The image check uses Python's standard library and PNG. The video check also runs the image checks and uses GStreamer's `gst-launch-1.0` with VP8 and WebM on the client and TensorFold's `libtfvideo` on the server.

```sh
python3 -I -B tools/clef2_smoke.py --check-vision
python3 -I -B tools/clef2_smoke.py --check-video --check-reference --prefill
python3 -I -B docs/receipts/clef2-gb10/clef_replay.py
```

The reference used the publisher's processor and BF16 model at `0fe0dd34`. Each pair has the same text and token IDs. Changing the pixels reverses the expected choice. The two-second clips show two black frames followed by two white frames at 2 fps, or the reverse. In mixed records a red square precedes the clip.

| Inputs | Tokens per record | Expected choices in order | Absolute probability difference, rounded up |
|---|---:|---|---:|
| One 256 × 256 square | 196 | red, blue | 0.000085 |
| Two squares in opposite orders | 263 | blue, red | 0.000212 |
| One 64 × 64 WebM clip | 157 | white, black | 0.000155 |
| Square and clip | 223 | white, black | 0.000223 |

On a GB10, all eight visual choices and token counts matched. The largest visual probability shift was 0.000222474. The text-only control took 129 tokens and differed by 0.003048 at most. Replays were identical after switching media and rejecting malformed input. A record with a red image and 9,500 repetitions of ` event` retained the image and the question at 8,192 tokens. After disconnecting another such request, the original short image record reproduced its entire reply. Earlier exploratory checks also covered JPEG and WebP, portrait and landscape layouts, and left/right and top/bottom questions. These synthetic controls do not establish general visual accuracy, quantized support or multi-rank parity.

### Parent and candidate on one DGX Spark

I built both revisions with Zig 0.17.0 and CUDA 13.0.88 on Linux aarch64. I used the BF16 settings below with `--context 8192`, running each configuration on its own. With the candidate smoke client, the parent and the default candidate both returned 400 for the same valid image. The candidate with `--vision` passed the image and video checks. All three configurations reproduced all three 32-record response hashes and the five-boundary prefill hash below. Across 281 questions and 722 options there were zero changed top choices, zero crossings at 0.5 and no unstable repeats.

The table gives one end-to-end loopback measurement in seconds per length from `--prefill`. The route returns decisions directly, with zero generated tokens. These are observations from a warmed service, with no speedup claim.

| Revision and mode | 2,048 | 2,049 | 2,050 | 2,051 | 8,192 |
|---|---:|---:|---:|---:|---:|
| `8f9a66a9d` default | 1.098 | 1.048 | 1.047 | 1.042 | 4.940 |
| `4731241e7` default | 1.088 | 1.042 | 1.047 | 1.044 | 4.939 |
| `4731241e7` with `--vision` | 1.118 | 1.044 | 1.054 | 1.039 | 4.924 |

| Revision | Running executable SHA-256 | Mapped `libclef_cuda.so` SHA-256 |
|---|---|---|
| `8f9a66a9d` | `f0b14bd22cafa2446a7787419e158ac8ebad02e66bf1c0566c52d80ab30fa32c` | `55ec8a2ccc7a91c78577e367de992adc66ae92984e8be80f13ea7e12b586d421` |
| `4731241e7` | `9272e75fa86036170e7f8a2298eacd22ec593a0df4177e51dff2d79abae85524` | `12c70b36a2c8105ab5af682742380cf5d7747491926dbf51ded364bb5526226b` |

## Comparing Metal decisions to GB10

I used the same BF16 checkpoint at `0fe0dd34811ce7402715d7f37ea48ae3147394df` on an Apple M5 Max with 128 GiB unified memory, macOS 27.2.1 (26B131), Zig 0.17.0 and Apple Metal compiler 32023.922. Set `MODEL` to the existing snapshot path. Build with the Metal toolchain available through `xcrun` and start the server with the video decoder installed beside it.

```sh
zig build native -Doptimize=ReleaseFast -j8
unset TF_QWEN4_Q8_BACKBONE
TF_METAL4=1 zig-out/native/bin/tensorfold-native serve "$MODEL" \
  --name Cloudflare/clef-2 --host 127.0.0.1 --port 8888 --no-update-check \
  --parallel 1 --context 8192 --no-drafts --vision
```

Run these clients from the repository root in a second terminal. The VP8 fixtures use GStreamer or FFmpeg locally.

```sh
python3 -I -B tools/clef2_smoke.py --check-reference --check-cuda-vision --prefill
python3 -I -B docs/receipts/clef2-gb10/clef_replay.py
```

The optional `--check-cuda-vision` check compares the complete text control and eight visual responses against GB10 at `0a2500466`. Adding `--prefill` checks all five prefill boundaries as well. Either mismatch exits nonzero. Both backends returned SHA-256 `f4d1b769a1b9e730fbca30ff464a0bc8e92f3b2c4cded53b0b11ca52b2f12eea` for the ordered array serialized with `json.dumps(replies, sort_keys=True, allow_nan=False)`. The largest visual shift from the publisher's BF16 probabilities was 0.000222474. The ordinary image and video checks still use the tolerance and replay checks above.

I tested the production code at `f07a98977` with the additional host tests at `12cce0f32`. Metal reproduced all three GB10 response checksums across 96 records, 281 questions and 722 options. All nine repeats were stable. No top choice changed or probability crossed 0.5 relative to the publisher reference. The largest absolute difference was 0.004191935. The five boundary responses reproduced `1a4ae00e91e652cbc83fde25f33f1006c7c6879c727d265f32aad872514c9cdc`. I sent the 258-token control (`original[0]`), disconnected 1.5 seconds into the 8,192-token request (`original[31]`), then sent the control again. Both complete control replies were identical.

With `--vision` enabled, I sent `original[0]` and `original[1]` separately, then released two clients together from a barrier on three runs. All six queued replies were identical to their solo controls on the single lane. The ordered pair had SHA-256 `5bae4a5cf9fe16da2e8f2f4c43157f95c002c97ca8294ef53c25caeea875b116` using `clef_replay.digest(pair, ordered=False)` to sort object keys.

With `--vision` omitted, the text smoke test passed. A valid red PNG from the visual controls returned HTTP 400. The 129-token text control matched its complete reply before the refusal.

The ReleaseFast executable had SHA-256 `2d828f832f65bc120956da8dced2cb064e2754dddc06ae12405589a7cf0157dc`. A single warmed loopback replay took 21.839, 22.570, 23.919, 24.658 and 103.499 seconds respectively for 2,048, 2,049, 2,050, 2,051 and 8,192 input tokens. These times include the decision head. No tokens were generated. As negative controls I added a field to a copy of the 129-token reply and, separately, to the 2,049-token reply. Both hash checks rejected the changed records with choices and probabilities intact.

These checks cover the System One responses for the pinned synthetic inputs. Intermediate tensors can differ despite identical replies. This comparison does not establish parity for quantized checkpoints, generation, arbitrary media or other GPU and library versions.

### Focused Metal checks

Stop the server before running these checks. The offline compiler checks the launch limits for three M1 and three M2 targets. Only the M5 Max ran the kernels.

```sh
zig build test-clef2-metal-host -Dcpu=apple_m1 --summary all
zig build test-qwen4-readout-host test-qwen4-host test-qwen4-metal-stages-host \
  test-golden test-steer test-kernel-contract -Dcpu=apple_m1 -j6 --summary all
zig test -framework Accelerate -lc --dep core -Mroot=zig/src/core/joint_schema/accelerate_test.zig \
  --dep sys --dep bf16_round -Mcore=zig/src/core/root.zig \
  -Mbf16_round=zig/src/core/bf16_round.zig -Msys=zig/src/platform/sys.zig
zig build tf-kernel-contract -Dcpu=apple_m1
(
  set -e
  offline=$(mktemp -d)
  trap 'rm -rf "$offline"' EXIT
  for seed in 27491 48879; do
    zig-out/bin/tf-kernel-contract --only 'metal clef2' --offline "$offline" --seed "$seed"
  done
)
```

From fresh build caches, the Clef-2 host step passed 72 tests and the Qwen4, golden, steering and contract steps passed 1,093 tests. The standalone Accelerate test passed. The native admission checks cover ordinary checkpoints without a joint head and reject drafts, multiple lanes and TFP6 before loading Clef-2 weights. Both contract seeds exited 0. All 31 Clef-2 kernels passed gates 1 through 4, all 31 planted errors were detected and there were no launch limit violations. This result covers the filtered contract only.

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

## CUDA BF16 decision prefill

The baseline is the decision engine at `d56a7e6b0c37609d52e1c64f55c68fcd429c817f`. The candidate is `181d3cc7547cfeb0019d4b3052a22a81e694570f`. The ordinary generation build on main at `cbb2e25b9` does not expose this Clef readout.

In the full-record path, the precision module computes all BF16 rows before the lane passes them to the joint head in order. The earlier windowed engine's wide-prefill code is bypassed. The candidate keeps the stacked BF16 experts in checkpoint order on the device. This avoids packing them at load and unpacking both matrices of each active expert on every decision. The head still consumes up to 16 rows per step. Generation and quantized loaders retain their existing layouts and windows.

### Matched release runs

Both builds used the same Linux GB10, Zig 0.17.0, CUDA 13.0.88 and checkpoint from the BF16 execution section. Build and serve each as above. Use the candidate's smoke client against both servers by running `python3 tools/clef2_smoke.py --check-reference --prefill`. The smoke command checks the selected regressions and emits the five-record digest. The timing experiment separately measured complete loopback requests, including the head and response. It used one warm-up invoice, then the rows below in order, reverse order and finally within the original 32-record suite. Times are median seconds with minimum and maximum in parentheses. The baseline ran first. Some ranges overlap and the 8,192-token gain is small.

| Input tokens | Parent | Candidate | Median speedup |
|---:|---:|---:|---:|
| 258 | 0.46408 (0.4622–0.48031) | 0.38834 (0.38384–0.41593) | 1.195× |
| 1690 | 1.05333 (1.03288–1.34567) | 0.88283 (0.88211–1.24578) | 1.193× |
| 2048 | 1.12501 (1.12222–1.20916) | 1.02307 (1.01538–1.15223) | 1.100× |
| 2049 | 1.13308 (1.13287–1.17545) | 1.04568 (1.02642–1.06611) | 1.084× |
| 2050 | 1.14762 (1.13404–1.15984) | 1.04961 (1.03346–1.06703) | 1.093× |
| 2051 | 1.14523 (1.13671–1.16433) | 1.04529 (1.03946–1.06551) | 1.096× |
| 8192 | 4.99184 (4.99035–5.03839) | 4.91032 (4.90695–4.97056) | 1.017× |

The process high-water mark including model loading was 47.65 GiB on the parent and 54.92 GiB on the candidate. During requests the maximum sampled RSS was 2.54 and 2.23 GiB respectively. The system minimum available memory was 48.12 and 48.33 GiB. These are Linux host readings at 50 ms intervals on a shared-memory machine. They cannot isolate device allocations.

| SHA-256 | Parent | Candidate |
|---|---|---|
| Serving executable | `edfcbd1605c675b655e9be1e0e12836b61fe1e2ab8f4b619233e44fe98112424` | `092dd0d7d4ad4602caf9678bdc86c881a104fdb9e5a8aa6a49651a1c525349c6` |
| Mapped library | `102a78c87e86e7fdd9226d24b59568fe78d7e8802d11ddb17c09f27ed0de429c` | `b3e97311351b3dd039dd94abdfaf3a32a6c575607017522f661c90f6e0c2ff46` |

The two libraries came from identical CUDA sources. The SHA-256 of `cuobjdump --dump-sass` output was `bf7a005958901a78d89b4163a27f152f0b91f58ddaf92144875c1fa0ca45e69a` for both. The embedded lexical image in both servers matched the SM121 joint image above.

### Decision and generation checks

The release replies matched exactly across all three 32-record sets above, including all raw probabilities, answers and usage. The five boundary replies together hashed to `1a4ae00e91e652cbc83fde25f33f1006c7c6879c727d265f32aad872514c9cdc` with the smoke command. Both services reproduced the 258- and 2,049-token replies after disconnecting an active 8,192-token decision.

Ordinary Qwen4-35B-A3B generation used the TFQ-Ultra checkpoint at `0af8c5821b3f428dc3a5dce9c856ad9da8c14777` with the fast-projection override unset. Both builds and the lexical parent at `73573fe15` produced identical greedy text and token IDs on 10- and 236-token prompts. Each recorded one streaming disconnect after three nonempty chunks, returned to idle and reproduced both generations on the same instance.

Separate probe runs used the same executables and a diagnostic library. Their responses matched the uninstrumented runs at all five lengths. All 154 payloads per length matched byte for byte, covering prompt IDs, 30 convolution tails, the FP32 and BF16 carries at 30 recurrent layers, PLE n-gram history and convolution tail, and every BF16 readout row. Production skips the final update when no subsequent block consumes it. The probe additionally computed that update on independent scratch space and compared the diagnostic terminal states in both precisions. No probe timings enter the table.

| Tokens | Rows covered by the last live carry | Response SHA-256 | State manifest SHA-256 |
|---:|---:|---|---|
| 2048 | 1984 | `e308f47bc923df9341bdc17a4d630aea7fd55adf307fd468a73f699131ec775f` | `beb3945c78cdfaf2b5aa975a2b85a9fedf24ccc165b8611376099ba514f9b879` |
| 2049 | 2048 | `e7e3b2f7b798720cc0b281f993226299fc6ca41511667e1b28894c6bf81c3673` | `388278e6ea04ba4d4f4fe121dd688c08f57b50cf3486088d1220260090bd0113` |
| 2050 | 2048 | `866b864c6c237586737f2ba4d8b2c75d1f34114ff7543afaddd12888ac90bb62` | `b9c0ccaf00543f5e28b3a518c95b133e4039203ef7bd321687d83e7072738bdd` |
| 2051 | 2048 | `229645620664bd64f31cca02c37e9a7a63caa95cea71ad2ea9425e5683e686e8` | `59aba174fa8202a647633563eee60e7e384782fbe88f2e5ec565a726456107b7` |
| 8192 | 8128 | `dc0eceea7fe8c1075d7bf8251d0551c2463cc3ee0e23a0c1e265b7df15d943d3` | `6edb57767eb7cab9cffc72bb1efadf64e4aeb3324fbaac4ce655429967432e8f` |

Response digests use the same sorted JSON as the smoke client. For each state group, concatenate the raw bytes in layer order and take SHA-256. The manifest digest hashes the sorted JSON mapping of group names to hex digests. The groups are `ids`, `conv_bf16`, `carry_fp32`, `carry_bf16`, `diagnostic_final_fp32`, `diagnostic_final_bf16`, `ple_ngram_ids`, `ple_conv_bf16` and `readout_bf16`.

### Build and device coverage

The candidate passed all 173 host and cross-build steps with 1,143 tests passing and one skipped. The SM121 diagnostic runner used the same CUDA sources and launcher code, with the separate K32 registration change at `3fa64a811` applied to the test registry only. The two filters from the kernel and host section above passed 53/53 and 38/38 kernels, catching all 52 and 38 respective controls. A further filter for `'Qwen4 GDN' 'Qwen4 PLE' qwen4_gdn qwen4_ple` passed 16/16 kernels and caught all 56 controls. No live resource records differed. The filters overlap. The fast-projection suite passed 127 byte-for-byte cases.
