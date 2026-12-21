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
## Exact attention chunks, warp mixer RMS and resident host tables

The candidate adds three changes to the decision engine above, at `5c797a44f`. Attention chunks launch only the positions that still have keys, and a position finishes in the chunk that holds its last keys. From four rows on, the hyper-connection RMS runs a warp per item, and combine recomputes the normalised values from the residual. `clef_finish_bind` prefaults the embedding and PLE n-gram tables after binding. Every reply is bit for bit unchanged.

### Matched release runs

Both builds used the same Linux GB10, Zig 0.17.0, CUDA 13.0.88, build command, checkpoint and serve command as the BF16 execution section. The baseline is `5c797a44f`, and the candidate is its child with the three commits. Visits ran in the order baseline, candidate, candidate, baseline. Each visit started a fresh process after evicting the checkpoint's pages with `posix_fadvise(POSIX_FADV_DONTNEED)`. Warm timings followed a read of the embedding and PLE shard files on both builds, so the baseline is not charged for page faults there.

```sh
python3 -I -B docs/receipts/clef2-gb10/clef_replay.py
python3 tools/clef2_smoke.py --check-reference --prefill
python3 -I -B docs/receipts/clef2-gb10/clef_time.py --cold 2048   # first, right after the server is ready
python3 -I -B docs/receipts/clef2-gb10/clef_time.py --cold 8192
python3 -I -B docs/receipts/clef2-gb10/clef_time.py --reps 3
python3 -I -B docs/receipts/clef2-gb10/clef_time.py --sweep
```

`clef_time.py` reuses the replay fixture's records. It sends one warm-up, then passes in forward, reverse and forward order, and reports the median, minimum and maximum of complete loopback requests. The table shows each visit's median.

| Input tokens | Baseline, visits 1 / 4 | Candidate, visits 2 / 3 | Speedup |
|---:|---:|---:|---:|
| 258 | 0.3680 / 0.3680 | 0.3645 / 0.3612 | 1.01× |
| 1690 | 0.8783 / 0.8801 | 0.8207 / 0.8219 | 1.07× |
| 2048 | 1.0163 / 1.0090 | 0.9274 / 0.9359 | 1.09× |
| 2049 | 1.0236 / 1.0220 | 0.9362 / 0.9420 | 1.09× |
| 2050 | 1.0200 / 1.0202 | 0.9389 / 0.9417 | 1.08× |
| 2051 | 1.0186 / 1.0207 | 0.9340 / 0.9431 | 1.09× |
| 8192 | 4.9085 / 4.8809 | 3.8422 / 3.8615 | 1.27× |

The 96 records back to back took 45.384 and 45.241 s on the baseline, or 2.115 and 2.122 decisions/s, against 43.370 and 43.330 s on the candidate, or 2.214 and 2.216 decisions/s. Most of these records are short: they total 46,687 input tokens.

| First requests after ready, seconds | Baseline, visits 1 / 4 | Candidate, visits 2 / 3 |
|---|---:|---:|
| 2,048 tokens, first then second | 2.1538, 1.0172 / 2.1089, 1.0045 | 1.4925, 0.9303 / 1.4563, 0.9225 |
| 8,192 tokens next, first then second | 4.9398, 4.8911 / 4.9405, 4.8860 | 3.8848, 3.8335 / 3.9179, 3.8542 |
| Page cache when ready | 0.9 / 0.5 GiB | 39.7 / 39.6 GiB |
| Ready after process start | 61.5 / 56.4 s | 75.5 / 76.6 s |
| Process high-water RSS | 55.4 / 57.1 GiB | 57.1 / 57.1 GiB |

On the baseline the first new record faults its PLE rows in from disk. Both builds still pay a smaller first-request cost that does not depend on the tables. The prefault adds about 17 s to startup. The tables are mapped file pages, so the kernel can still reclaim them under memory pressure. Admission is unchanged.

All three ordered response hashes matched the receipt on both builds (`db8e63a8…`, `a48f1846…`, `73ddc024…`), with no top changes, crossings or unstable repeats. The largest shift was 0.004191935 on the refund option. The smoke client passed on both builds with the boundary digest `1a4ae00e91e652cbc83fde25f33f1006c7c6879c727d265f32aad872514c9cdc`.

| SHA-256 | Baseline | Candidate |
|---|---|---|
| Serving executable | `38288c9a2c350fd4c186a39ff0b28c72890eac4194fe1562e3dd2ed1735baccd` | `2b52660230f2d458633b988b69a9fba9fd4141ce889b664b79bf21f858e640cc` |
| Mapped library | `a5b01ef1a2a1cd187a1bc125b9ce26ba9bb9c749e2de1d4c397a260ae565eed8` | `a32e23356a93d22916c5bd7beccdee9bb9af54ea13fa2126a36d1bfa41dbac71` |

### Kernel coverage

The contract registers `expert.normalize_warp`, `expert.combine_fused_bf16` and `expert.combine_fused_f32`. The block-form `expert.normalize` case now runs the one-to-three-row launches it still serves. The attention cases launch the chunk-start grids, require rows before the chunk to keep their inputs or poisoned outputs, and check positions that finish in a middle chunk. The softmax and combine records follow the recompiled kernels. The runner again needs the K32 registration fix `3fa64a811`, as above, in the runner checkout only.

```sh
zig build install-cuda-contract-runner -Dsm=121 -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=debug -j8
zig-out/bin/tf-cuda-test kernel-contract clef_cuda --jobs 6
```

```text
(filtered) SUMMARY 39 kernels: 39 pass gates 1-4, 0 fail, 0 known findings; 39 controls: 39 red as planted, 0 missed; 0 limit problems; gates 56145 ms, limits 53 ms
```

With the baseline's `attention.cuh` in the same runner, the updated cases failed as expected. Softmax, combine and both `tile_mma` cases failed the shapes gate at 129 positions with the chunk at 128. Softmax and combine also failed the sums gate, and their register records showed the baseline's 29 and 23. Only SM121 ran on hardware.

### On main at `dd2860f5c`

The three changes on main after the folded inject, the fast tier and the two- and four-rank split. The warp mixer RMS
reached main with the folded inject. Here it adds the `combine_fused` records and the `normalize_warp` and
`combine_fused` cases from four rows. Attention grids keep the KV-group dimension. New softmax and combine shapes
launch one group through offset views, as an exact-split rank does. `clef_finish_bind` is optional, so the library
ABI stays 3.

Same GB10, checkpoint and serve command, with visits main, candidate, candidate, main. `clef_time.py --reps 3`
medians, in seconds:

| Input tokens | Main, visits 1 / 4 | Candidate, visits 2 / 3 | Speedup |
|---:|---:|---:|---:|
| 258 | 0.3631 / 0.3650 | 0.3665 / 0.3641 | 1.00× |
| 1690 | 0.8327 / 0.8315 | 0.7837 / 0.7797 | 1.06× |
| 2048 | 0.9343 / 0.9480 | 0.8798 / 0.8723 | 1.07× |
| 2049 | 0.9464 / 0.9633 | 0.8903 / 0.8844 | 1.08× |
| 2050 | 0.9549 / 0.9597 | 0.8896 / 0.8849 | 1.08× |
| 2051 | 0.9592 / 0.9570 | 0.8875 / 0.8846 | 1.08× |
| 8192 | 4.5964 / 4.6304 | 3.6810 / 3.6612 | 1.26× |

The 96-record sweep took 44.194 and 44.863 s on main, against 42.657 and 42.759 s. The first 2,048-token request
after ready took 2.105 and 2.142 s on main, against 1.476 and 1.495 s. Ready took 75.5 and 68.4 s, against 98.9 and
97.4 s (about 25 s longer here than on the earlier unmerged tree, where main loaded fewer layers/tables). Visits ran
without root `drop_caches`; the loader's `fadvise(DONTNEED)` drops mapped files on bind, though main's first visit
started with warm page cache from prior runs (24.2 GiB vs 1.1 GiB on visit 4).

All four visits matched the three ordered reply hashes (`db8e63a8…`, `a48f1846…`, `73ddc024…`) and the boundary
digest `1a4ae00e…`, with identical replay output. With `--vision`, both builds passed the image checks with identical
shifts. The fast tier gave the same hashes on both builds: `140ec98e…`, `af19c884…`, `c8ee600e…` with all four
switches, and `808937a4…`, `e2dbf619…`, `4a78060e…` without `TF_CLEF_FAST_ATTENTION`. With flash attention the
8,192-token median stayed within 1%. Without it, the median fell from 3.4956 to 2.5458 s.

The Clef contract passed 69 of 69 kernels on SM121, with every control red and no limit problems. With main's
`attention.cuh`, softmax, combine and both `tile_mma` cases failed the shapes gate at 129 positions.

## Inject folded into the next mix, and decision slots leased without zeroing

Two more bit-exact changes to the decision path above.

- **The residual inject runs inside the next mix's normalization.** After every attention, delta-net and MoE block,
  `residual::inject` read and wrote the n × 8192 FP32 streams, and the next hyper-connection mix read them again to
  normalize them. Without tracing, the inject now waits and runs inside the next mix's normalization
  (`expert.inject_normalize`): h receives the same values and the RMS reduction the same products in the same order.
  Mixes also write their BF16 rows directly instead of FP32 rows and a cast, which rounds the same way. Tracing keeps
  the old sequence.
- **A decision leases its slot without zeroing the state.** Each decision leased an engine slot, and the lease zeroed
  the slot's recurrent state frames, 1.16 GB on the engine's stream: about 6 ms with every SM busy, ahead of the
  library's first kernel. A decision on lent rows never runs a forward pass on its slot, so nothing reads that state.
  The joint readout now says when it lends its rows, and the lanes adapter skips that one zeroing for such a lease;
  every other lease zeroes as before.

### Checks

`clef_replay.py` matched all three ordered reply hashes (`db8e63a8…`, `a48f1846…`, `73ddc024…`) on the parent and on
this change, with no top changes, crossings or unstable repeats.

### Matched runs

Same GB10, build command, checkpoint and serve command as above; the parent is #8149. `clef_time.py --reps 3`:

| Input tokens | #8149 | This change | #8149 → This change |
|---:|---:|---:|---:|
| 258 | 0.3642 | 0.3587 | 1.02× |
| 1690 | 0.8160 | 0.7866 | 1.04× |
| 2048 | 0.9353 | 0.8912 | 1.05× |
| 2051 | 0.9462 | 0.9013 | 1.05× |
| 8192 | 3.8349 | 3.7205 | 1.03× |

`clef_time.py --sweep` (96 records, 46,687 input tokens): #8149 2.20; This change 2.26 decisions/s.

The kernel contract registers `expert.inject_normalize_bf16` and `expert.inject_normalize_f32`. Their cases compare
the fused kernel with `residual.inject` followed by `expert.normalize_warp` byte for byte, with a planted control.

## The opt-in fast tier: MXFP8 or MXFP4 experts and flash attention

The fast tier is opt-in, approximate and outside the exact receipts. The server calls the library's
`clef_configure` only when a `TF_CLEF_FAST_*` switch is set, so with every switch off the decision path is the one
above, byte for byte.

- `TF_CLEF_FAST_EXPERTS=1` runs the routed experts as one grouped block-scaled MXFP8 GEMM a projection (E4M3 with a
  power-of-two scale per 32 inputs, FP32 sums), from the library's own tile-by-tile copy made at bind; the engine
  frees its BF16 experts. `=4` stores the expert weights as MXFP4 (E2M1, same scales) with MXFP8 activations. Routing,
  row placement and the tile list stay on the device.
- `TF_CLEF_FAST_ATTENTION=1` runs each full-attention layer's scores, causal and sparse-index mask, online softmax,
  values and output gate as one flash kernel (16 positions × 8 query heads a block, 32-key tiles), and the QSA
  indexer as one (4n × 128) by (128 × groups) GEMM instead of n batched small ones.

### Checks

- Every fast switch off: `clef_replay.py` matches all three ordered reply hashes.
- Agreement on 246 choice questions of our own (34 base cases and 172 more requests), against llama.cpp BF16 and
  against this engine's exact path, and drift in the chosen option's probability:

| | Picked the same option (of 246) | Drift mean / p95 / max | Flips (near-ties) | Base cases right / same |
|---|---:|---|---|---:|
| MXFP8 + flash vs llama.cpp BF16 | 242 | 0.022 / 0.079 / 0.193 | 4 (4) | 31/34, 34/34 |
| MXFP8 + flash vs TF exact path | 241 | 0.024 / 0.087 / 0.175 | 5 (5) | 31/34, 34/34 |
| MXFP4 + flash vs llama.cpp BF16 | 235 | 0.039 / 0.142 / 0.354 | 11 (10) | 31/34, 34/34 |
| MXFP4 + flash vs TF exact path | 236 | 0.036 / 0.136 / 0.408 | 10 (8) | 31/34, 34/34 |

In brackets: flips whose reference probability for its own pick is 0.35–0.65 (near-ties).

- Against the pinned Transformers reference (`clef_replay.py`), mean KL original / holdout / fresh: MXFP8 + flash 0.0037 / 0.0032 / 0.0055; MXFP4 + flash 0.0064 / 0.0123 / 0.0081.
- The fast tier repeats its ordered reply hashes run to run.

### Matched runs

`clef_time.py --reps 3` on the same GB10, the exact path against the fast tier:

| Input tokens | Exact | MXFP8 + flash | MXFP4 + flash | Exact → MXFP8 + flash | Exact → MXFP4 + flash |
|---:|---:|---:|---:|---:|---:|
| 258 | 0.3587 | 0.1714 | 0.1355 | 2.09× | 2.65× |
| 1690 | 0.7866 | 0.4945 | 0.4580 | 1.59× | 1.72× |
| 2048 | 0.8912 | 0.5740 | 0.5401 | 1.55× | 1.65× |
| 2051 | 0.9013 | 0.5847 | 0.5514 | 1.54× | 1.63× |
| 8192 | 3.7205 | 2.0679 | 2.0265 | 1.80× | 1.84× |

`clef_time.py --sweep`: Exact 2.26; MXFP8 + flash 4.42; MXFP4 + flash 5.38 decisions/s.

## The fast tier: one-launch gated delta-net and fused hyper-connection mixes

Two more opt-in fast-tier switches, outside the exact receipts like the ones above.

- `TF_CLEF_FAST_DELTA=1` replaces the gated delta-net's chunk loop (about 13 launches a 64-token chunk, with cuBLAS
  products and a batched TRSM) with one kernel a layer. A block owns one value head and walks the chunks in order,
  keeping the FP32 recurrent state in registers; it rounds to BF16 at the same points as the loop.
- `TF_CLEF_FAST_MIX=1` runs each hyper-connection mix of four rows or more as two kernels (`mix_fast.down`,
  `mix_fast.up_combine`) in place of the normalization, the inject and mixer GEMMs, the activation and the combine.
  The streams are read twice instead of three times, and the projections never reach memory. A row's bytes do not
  depend on the launch's row count.

### Checks

- Every fast switch off: `clef_replay.py` matches all three ordered reply hashes.
- All four fast switches on, the same 246 questions as above:

| | Picked the same option (of 246) | Drift mean / p95 / max | Flips (near-ties) | Base cases right / same |
|---|---:|---|---|---:|
| All four vs llama.cpp BF16 | 239 | 0.025 / 0.084 / 0.183 | 7 (7) | 31/34, 34/34 |
| All four vs TF exact path | 240 | 0.027 / 0.112 / 0.236 | 6 (6) | 31/34, 34/34 |

In brackets: flips whose reference probability for its own pick is 0.35–0.65 (near-ties).

- Against the pinned reference, mean KL original / holdout / fresh: All four 0.0034 / 0.0046 / 0.0070. The hashes repeat run to run.

### Matched runs

`clef_time.py --reps 3`, experts and attention fast (the section above) against all four switches:

| Input tokens | Experts + attention | All four | Experts + attention → All four |
|---:|---:|---:|---:|
| 258 | 0.1714 | 0.1505 | 1.14× |
| 1690 | 0.4945 | 0.3419 | 1.45× |
| 2048 | 0.5740 | 0.3825 | 1.50× |
| 2051 | 0.5847 | 0.3844 | 1.52× |
| 8192 | 2.0679 | 1.2849 | 1.61× |

`clef_time.py --sweep`: Experts + attention 4.42; All four 5.49 decisions/s.

## Two and four ranks: one record split across DGX Sparks, bit for bit

`serve --tp 2|4` runs one decision record on two or four GB10s, one process each, over the fabric's tensor-parallel
session. Every rank loads the whole checkpoint. For every record, rank 0 sends the ids over the plan link, and all
ranks run the forward. Each rank runs its share of the record's work in three places, and the ranks gather the result
rows:

- **Routed experts:** each MoE layer deals its experts to the lightest rank, from routing counts every rank already
  holds. The rows go out in four pieces, each as soon as its experts finish, while the shared expert runs.
- **Indexed attention:** one KV group (eight query heads) on each of ranks 0 and 1.
- **Gated delta layers:** 16 or 8 of the 32 value heads (and their key heads) a rank.

The rest (projections, hyper-connection mixers, PLE, routing, the shared expert, residuals) runs on every rank. Every
expert GEMM, attention head and recurrence sees the same inputs as on one rank, so the result rows are bit for bit the
single-rank rows. No kernel changed for this.

The fast tier runs split the same way and stays byte-identical to the one-rank fast tier: rank r of N holds and runs
experts [r·256/N, (r+1)·256/N) (it quantizes only its own), the flash kernel runs by KV group and, at four ranks, by
cost-balanced query tiles, and every rank runs the whole one-launch delta-net. This split is slower than one GB10,
because the routed rows (16 KB a token a layer) outweigh the MXFP8 expert GEMMs; it is the reference a faster split
can be checked against.

### Setup

The same DGX Sparks, OS, driver and CUDA as above, with NCCL 2.30.7.

- **Two ranks:** one 200G QSFP cable joins ConnectX-7 port 0 on each box, both PCI functions of the port on their own
  /24, RoCE v2 on both (`NET/IB/0` and `NET/IB/1`).
- **Four ranks:** four boxes cabled in a ring with no switch, each node's two ports facing its two neighbours. Stock
  NCCL sends on the receive-side NIC there, so these runs use NCCL 2.30.7 with a three-line patch to
  `ncclTopoGetNetDev` (opt-in `NCCL_RING_SEND_OUT_NIC=1`: with one GPU a node, the send side uses the graph channel's
  out NIC) and per-host ring graph files (receive on the port facing the previous rank, send on the next). The
  communicator is admitted on its collective echoes with `TF_CUDA_PEER_RING=1`, a separate fabric change; a switch
  needs none of this.

```sh
# every rank: the same build, checkpoint path and owner-only key file; the highest rank first, rank 0 last
export TF_QWEN4_FAST_PROJ=1 TF_RANK_SECRET_FILE=$PWD/rank.key NCCL_IB_GID_INDEX=3 NCCL_MAX_NCHANNELS=4 NCCL_PROTO=Simple
# two ranks over one cable:
export NCCL_SOCKET_IFNAME=<cable netdev> NCCL_IB_HCA=<both functions of the port>
# four ranks on the ring:
export TF_NCCL_LIB=/path/to/patched/libnccl.so.2 TF_CUDA_PEER_RING=1 NCCL_RING_SEND_OUT_NIC=1
export NCCL_SOCKET_IFNAME=<LAN netdev> NCCL_IB_HCA=<all four functions> NCCL_IB_MERGE_NICS=0 NCCL_ALGO=Ring
export NCCL_MIN_NCHANNELS=4 NCCL_GRAPH_FILE=/path/to/graph-$(hostname)-c4.xml
zig-out/native/bin/tensorfold-native serve ~/clef2-bf16/clef-2 --name Cloudflare/clef-2 --backend cuda \
  --host 127.0.0.1 --port 8888 --no-drafts --parallel 1 --no-update-check --tp N --rank R --master RANK0_ADDR
```

Before the first record the ranks check that their `config.json`, shard index, `joint_head_config.json`, server and
library hashes agree, and so do their weights (each shard's and the joint head's size, safetensors header and 64
sampled 4 KiB blocks), their CUDA runtime, driver, cuBLAS and cublasLt versions and GPU (name, compute capability,
SMs, L2), their fast-tier switches (`TF_CLEF_FAST_*`) and `--tp`. Every rank refuses a mismatch and names the field.

A record whose ids are out of range, or whose router scores are not finite, is refused by every rank at the same
exchange, and the ranks go on. Any other failure on one rank (a CUDA error, a failed exchange) ends every rank through
the session's fail-fast exit, so the split needs `TF_TP_FAILFAST` on (its default) and refuses to start without it.

### Checks

- `clef_replay.py` against rank 0 matched all three ordered reply hashes (`db8e63a8…`, `a48f1846…`, `73ddc024…`) at
  two and four ranks.
- With `TF_CLEF_FAST_{EXPERTS,ATTENTION,DELTA,MIX}=1`, two and four ranks gave the one-rank fast tier's ordered reply
  hashes (`140ec98e…`, `af19c884…`, `c8ee600e…`), and the 246 questions returned the same probabilities as one rank (206/206 requests return the same option probabilities to four decimals at two and at four ranks).

### Matched runs

`clef_time.py --reps 3`, the same build on one, two and four GB10s:

| Input tokens | 1 rank, exact | 2, exact | 4, exact | 1 rank, fast | 2, fast | 4, fast | 1 rank, exact → 2, exact | 1 rank, exact → 4, exact | 1 rank, fast → 2, fast | 1 rank, fast → 4, fast |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 258 | 0.3587 | 0.2279 | 0.1600 | 0.1505 | 0.1150 | 0.0991 | 1.57× | 2.24× | 1.31× | 1.52× |
| 1690 | 0.7866 | 0.6135 | 0.5586 | 0.3419 | 0.3471 | 0.3814 | 1.28× | 1.41× | 0.99× | 0.90× |
| 2048 | 0.8912 | 0.6959 | 0.6841 | 0.3825 | 0.4017 | 0.4559 | 1.28× | 1.30× | 0.95× | 0.84× |
| 2051 | 0.9013 | 0.7035 | 0.6832 | 0.3844 | 0.3955 | 0.4549 | 1.28× | 1.32× | 0.97× | 0.85× |
| 8192 | 3.7205 | 2.8375 | 2.9925 | 1.2849 | 1.4216 | 1.6136 | 1.31× | 1.24× | 0.90× | 0.80× |

`clef_time.py --sweep` (96 records, 46,687 input tokens): 1 rank, exact 2.26; 2, exact 3.38; 4, exact 4.34; 1 rank, fast 5.49; 2, fast 6.56; 4, fast 6.99 decisions/s.

## The fast tier split by tokens

With the fast experts and `--tp 2|4`, the split stays the byte-identical one above by default. `TF_CLEF_FAST_TOKEN_SPLIT=1`
(opt-in) shards the per-token work by tokens instead (vLLM's EP + HC-SP layout):

- From layer 1 on, rank r owns rows [r·s, r·s + s), s = ceil(n/N), of every per-token buffer. Hyper-connection
  mixes, output projections, the shared expert and the injects run on the rank's own rows.
- **Experts:** each rank scores and MXFP8-quantizes its own rows; one grouped all-gather brings every row's values,
  scales and router logits (2,624 bytes a row). Each rank runs its experts, planned on the device over its own expert
  range, for every row and reduces them into BF16 partial sums; a reduce-scatter returns each rank its own rows. Layer
  0, before the rows shard, all-reduces the partial sums instead.
- **Gated delta-net, by heads:** column bands of the in-projections (the rank's own rows first, while the other rows
  arrive), the recurrence for the rank's heads, its slice of the output projection, then a reduce-scatter.
- **Attention:** each rank projects only the queries its flash share reads (KV group and, at four ranks, query tiles)
  and its heads' output columns, then the ranks reduce-scatter the sums.
- **PLE:** each rank runs its own rows plus the nine-row convolution halo before them.

It is not byte-identical to one rank: the expert partial sums add in another order and round once per rank, and
cuBLAS picks its GEMM algorithm by row count, so a projection over a rank's rows can round differently from the same
rows of the whole matrix. It is deterministic: the ordered reply hashes repeat run to run.

### Checks

- Every fast switch off: `clef_replay.py` matches all three ordered reply hashes at two and four ranks.
- Without `TF_CLEF_FAST_TOKEN_SPLIT` (the default): two and four ranks give the one-rank fast tier's hashes.
- Token split, `TF_CLEF_FAST_{EXPERTS,ATTENTION,DELTA,MIX,TOKEN_SPLIT}=1`, on the 246 questions:

| | Picked the same option (of 246) | Drift mean / p95 / max | Flips (near-ties) | Base cases right / same |
|---|---:|---|---|---:|
| Two ranks vs llama.cpp BF16 | 240 | 0.024 / 0.078 / 0.158 | 6 (6) | 31/34, 34/34 |
| Two ranks vs TF exact path | 241 | 0.024 / 0.099 / 0.190 | 5 (5) | 31/34, 34/34 |
| Four ranks vs llama.cpp BF16 | 241 | 0.023 / 0.091 / 0.229 | 5 (5) | 31/34, 34/34 |
| Four ranks vs TF exact path | 240 | 0.025 / 0.084 / 0.228 | 6 (6) | 31/34, 34/34 |

In brackets: flips whose reference probability for its own pick is 0.35–0.65 (near-ties).

- Against the pinned reference, mean KL original / holdout / fresh: Two ranks 0.0037 / 0.0036 / 0.0059; Four ranks 0.0028 / 0.0031 / 0.0067.

### Matched runs

`clef_time.py --reps 3`, the exact split (above) against the token split, `NCCL_PROTO=Simple`:

| Input tokens | 2, exact split | 2, token split | 4, exact split | 4, token split | 2, exact split → 2, token split | 4, exact split → 4, token split |
|---:|---:|---:|---:|---:|---:|---:|
| 258 | 0.1150 | 0.1015 | 0.0991 | 0.0759 | 1.13× | 1.31× |
| 1690 | 0.3471 | 0.2231 | 0.3814 | 0.1715 | 1.56× | 2.22× |
| 2048 | 0.4017 | 0.2586 | 0.4559 | 0.1974 | 1.55× | 2.31× |
| 2051 | 0.3955 | 0.2587 | 0.4549 | 0.1970 | 1.53× | 2.31× |
| 8192 | 1.4216 | 0.8791 | 1.6136 | 0.6780 | 1.62× | 2.38× |

`clef_time.py --sweep`: 2, exact split 6.56; 2, token split 8.11; 4, exact split 6.99; 4, token split 10.84 decisions/s.
