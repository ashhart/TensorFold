# Clef-2 decisions on one GB10

Local feasibility test using the native CUDA backend at TensorFold base `4c86d83a8e597c783bd0d5505dab4b428e2acdbf` with the Clef-2 changes before rebasing onto main. The model was [Cloudflare/clef-2, revision 0fe0dd34](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df). Text and JSON only. The binary used Zig 0.17.0, CUDA 13.0 and the Spark target.

Use the bundled Qwen4 Ultra tokenizer assets with the published BF16 snapshot. The runtime checks ranks and metadata against known hashes. Both the CUDA kernel and the Zig launcher need to come from the same revision.

```sh
tensorfold-native serve "$SNAPSHOT" --name Cloudflare/clef-2 --backend cuda \
  --host 127.0.0.1 --port 8888 --no-drafts --parallel 1 --no-update-check
python3 tools/clef2_smoke.py
```

The smoke test checks two prompts, three question types, three rejected requests and a repeated prompt. The server returned HTTP 400 for images, empty questions and chat. The 258-token invoice produced 0.9977 for overdue and 0.9983 for the proposition that the total exceeded USD 1,000.

## Reproduce the accuracy failures

Run `python3 tools/clef2_smoke.py --check-reference` against the local server. The ordinary smoke test checks basic API behavior. This additional check exercises seven selected score questions where the native CUDA path differed from the pinned reference. It exits nonzero if the highest probability level changes or an individual level crosses 0.5. It checks every level before reporting the result. These cases were selected after observing failures. They cannot estimate an error rate.

The comparison uses the checkpoint revision above, the published record encoder and joint head, Transformers 5.27.0 with SDPA, and PyTorch 2.14.1+cu130 with CUDA BF16 autocast. Each record is evaluated separately without padding or cached state. The reference probabilities in the test are rounded to nine decimal places. The threshold is a diagnostic for raw options. It does not apply to the aggregate score, and it does not define an accepted error tolerance.

## Native regression on main at 9183e762

The local integration at `963cc168` combines the CUDA decision branch and the host build fix with `9183e762`. The GB10 server was built with `zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc -j6`. Its SHA-256 was `3a6a41a9fb33cfbbed0eb7f05b4dec42954a84d84689451c08ab946f62da1d67`. The API used the same BF16 checkpoint, one lane, no drafting, 8,192 tokens and `TF_QWEN4_FAST_PROJ=1`. The process owning the loopback socket was checked at the beginning and end.

The original 32 records included five invoices of 2,048 through 2,051 and 8,192 tokens. An independent set added 16 support and 16 delivery records, including Hindi and Chinese. The reference was computed separately. All 64 native replies matched the previous native build at `87630999`, including the following discrepancies against the reference.

| Set | Top matches | Raw options crossing 0.5 | Mean KL, nats | Max absolute probability shift |
|---|---:|---:|---:|---:|
| Original | 89/89 | 2/210 | 0.003686 | 0.208158 |
| Independent | 95/96 | 4/240 | 0.004371 | 0.259899 |

The chargeback question changed from Today to Can wait. The largest shift was on a delivery confirmation, where the probability of true rose from 0.206946 to 0.466846. The ordinary smoke test and six repeats passed. The explicit reference check failed with one changed ranking and six crossings. Threshold-sensitive use remains unqualified.

## Original local comparison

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
