# Clef-2 decisions on GB10

## Current BF16 validation

Two DGX Sparks independently served [Cloudflare/clef-2 at 0fe0dd34](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df) on Linux SM121 with Zig 0.17.0 and CUDA 13.0. Each process used a single text lane, no drafts, an 8,192-token context and `TF_QWEN4_FAST_PROJ=1`. The default Spark build installs `libclef_cuda.so` next to the executable. Keep both files together. The BF16 decision path uses CUDA and cuBLAS without LibTorch or a precision flag. The module is specific to the supported BF16 configuration. These results do not cover TFQ weights, other GPU targets, generation or multimodal inputs.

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

The tested server at `312bfdba` had SHA-256 `f756642591d8b359f3800f343a4a70d90fbc589a88490bf3783cf594024c06fa` and the library had SHA-256 `305ccf4e942c7a924714927bcd081e1727470e701b9baabf9bff7d4f9226647d`. Both processes mapped this library and cuBLAS. The server used packed experts. A separate comparison with unpacked weights matched 202 intermediate tensors and the BF16 handoff exactly for each of 64 records, including 8,192 tokens. The API still has small probability differences after the joint head. The full comparison used local fixtures. The seven focused cases below are included in the checkout.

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

The chargeback question changed from Today to Can wait. The largest shift was on a delivery confirmation, where the probability of true rose from 0.206946 to 0.466846. The ordinary smoke test and six repeats passed. The explicit reference check failed with one changed ranking and six crossings. Threshold-sensitive use remains unqualified.

## What changed in the backbone

The first input mixer on the maintenance record already differed in 122 of 616,448 BF16 elements. Replaying reference rows rounded to BF16 through the CUDA joint head preserved the threshold decisions. The BF16 implementation keeps the same joint head and computes complete records in a separate CUDA module. It uses FP32 residuals after the first block, 64-token gated delta solves, ordered expert mixing and BF16 products for sparse selection. Restoring the sparse selection arithmetic removed an intermediate difference on the 8,192-token record.

## Historical feasibility run at 4c86d83a

Seven hand-written records included one invoice, five support requests and one delayed shipment update. The reference used Transformers 5.27.0 and PyTorch 2.14.1+cu130 with the release tokenizer, record encoder, ClefModel and joint head. A custom loader read the BF16 n-gram table by shard, leaving unused MTP weights out. Each score question was evaluated by its most probable level. These checks describe agreement with the reference, not task accuracy.

| Check | Observed |
|---|---|
| Token IDs on distinct encoder fragments | 43/43 identical |
| Top option | 19/19 equal |
| Mean and maximum KL from reference, nats | 0.000559 and 0.003257 |
| Largest absolute probability change | 0.03194 |
| Repeated invoice after other records | Identical raw probabilities |
| Six short requests, 258–313 tokens | 4.77–4.90 seconds each |
| Longest request, 1,690 tokens | 25.02 seconds |

Timings are single loopback HTTP observations including prefill and the head. No throughput claim or cross-engine benchmark is implied. The engine selected 8,192 tokens by default. There is no full-window or multimodal result. The largest drift occurred on an ambiguous urgency question, where the highest score level moved from 0.5195 to 0.4876. A threshold of 0.5 would change the action even though the ranking held. Broader calibration tests are needed before using this build for threshold-based automation.
