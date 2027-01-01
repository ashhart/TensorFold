# ERNIE 5.5 Flash Preview on CUDA

The native CUDA build serves Baidu's ERNIE-5.5-Flash-Preview at two tensor-parallel ranks, one GB10 each, in
[1.4.1](../../CHANGELOG.md#141): the release as stored ([#6679](https://github.com/ashhart/TensorFold/pull/6679)), its
bundled DSpark draft under `--drafter` ([#6655](https://github.com/ashhart/TensorFold/pull/6655)), and routed experts
from TFQ v6 shards where its folder holds them ([#6789](https://github.com/ashhart/TensorFold/pull/6789)). Rank 0 serves
HTTP and rank 1 replays rank 0's model calls; each rank holds half of the routed experts. The family's kernels are in
the [ERNIE 5.5 kernel contract](../kernel-contract-ernie5_5.md).

## Checkpoint

Tested revision: `baidu/ERNIE-5.5-Flash-Preview` at `ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, 128 safetensors files,
154.5 GiB. The projections are FP8 E4M3 in 128 x 128 blocks and the routed experts MXFP4; the loader refuses other
quantizations. The model has 43 layers, 37 with HCA attention and 6 with DSA: a dense feed-forward in layer 0 and a
latent MoE in the other 42, each with 512 routed experts (10 a token) and a shared expert. The bundled DSpark draft has
3 layers, tapping the target's layers 40 to 42.

## Run

Both ranks take the same arguments: `--tp 2` with `--rank 0` or `--rank 1`, and `--master` with `--master-port` naming
rank 0's address and port on the link between the hosts. `--tp` takes 1 or 2 for this family. Cross-host ranks need the
same owner-only secret file on both hosts ([rank authentication](../../SECURITY.md#ranks-on-more-than-one-host)); the
key and NCCL's link variables are as in the [GLM-5.3-Flash CUDA recipe](glm-5.3-flash-cuda.md#run). On two GB10s,
with 192.0.2.1 as rank 0's address on their direct link:

```bash
hf download baidu/ERNIE-5.5-Flash-Preview --revision ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe --local-dir ~/models/ernie55
# on rank 0; copy rank.key privately to rank 1
umask 077
head -c 32 /dev/urandom | base64 > rank.key
# on both hosts
chmod 600 rank.key
# on rank 1
tensorfold serve ~/models/ernie55 --tp 2 --rank 1 --master 192.0.2.1 --master-port 29583 \
  --rank-secret "$PWD/rank.key" --context 65536 --parallel 2 --drafter ~/models/ernie55
# on rank 0 (192.0.2.1)
tensorfold serve ~/models/ernie55 --tp 2 --rank 0 --master 192.0.2.1 --master-port 29583 \
  --rank-secret "$PWD/rank.key" --context 65536 --parallel 2 --drafter ~/models/ernie55
```

`--drafter` naming the same folder adds the bundled DSpark draft; without it the server drafts only by copying. At
start the ranks compare the checkpoint's digest, its config and index, the binary, the context and the chunk, and
refuse when they differ. Each rank hashes the release's 128 safetensors files for that digest (154.5 GiB in 39.7 s and
42.3 s on the two GB10s with none cached; a later start reuses the cached file digests), and
`TENSORFOLD_CHECKPOINT_SHA256` names the digest instead ([environment](../environment.md)). The served model ID is the
folder's name, `ernie55` here; `--name` sets another.

Rank 1 polls for rank 0's next model call for up to 100 ms before it sleeps, so it holds one CPU core while a request
decodes. `TF_TP_PLAN_LINK=tcp` makes it sleep at once; `TF_TP_PLAN_LINK=rdma` polls for `TF_TP_PLAN_SPIN_US`.
On two GB10s over ConnectX-7, enabling both PCIe RDMA functions (`NCCL_IB_HCA==rocep1s0f0:1,roceP2p1s0f0:1`) uses the full
200 Gb/s cable bandwidth; see [RoCE all-gather](../roce-gather.md#dgx-spark-gb10-dual-hca-connectx-7-setup).

With these settings on `main` at `5db64b793e`, the server loaded in 205.3 s and rank 0 reported `weights 80.31 GiB`,
its DSA rows on 512-position pages (6,912 bytes a token and 183.9 MiB fixed a stream).

## Runtime tuning variables

All ERNIE 5.5 CUDA tuning variables preserve bit-identical tokens and verbatim BF16 KV caches (see
[environment reference](../environment.md)):

| Variable | Values | Default | Effect |
| --- | --- | --- | --- |
| `TF_ERNIE55_BATCH_FFN` | `0` or `1` | `1` | Run dense layer-0 FFN and shared experts in one batched launch across rows; `0` uses per-row launches. |
| `TF_ERNIE55_HEAD_HALVES` | `0` or `1` | `1` at TP=2 | Split verify LM-head rows across both ranks at TP=2; `0` runs the full verify head on both ranks. |
| `TF_ERNIE55_DRAFT_HALVES` | `0` or `1` | `1` at TP=2 | Split DSpark draft-head rows across both ranks at TP=2. |
| `TF_ERNIE55_CONFIDENCE` | `0` or `1` | `1` | Use the checkpoint's confidence head to price greedy verify rows when present. |
| `TF_ERNIE55_L2PF` | `0` or `1` | `1` on GB10 (`sm_121`), `0` elsewhere | Prefetch up to 12 MiB of next-layer weights into L2 during selected TP=2 gathers on a side stream (up to 8 rows). |
| `TF_ERNIE55_PDL` | `0` or `1` | `1` (`sm_90+`) | Use programmatic dependent launches on decode `qmmf` linears; `0` uses plain launches. |

## Requests

Text only. `/v1/models` lists what the server offers: reasoning on by default with the efforts `high`, `medium`, `low`
and `none`, and tools without `tool_choice` `required`; structured output, log probabilities and penalties are not
offered.

## TFQ v6 routed experts

[Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8](https://huggingface.co/Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8)
holds the release's routed experts as TFQ v6 shards, one `moe_L{NN}.tffp6` an MoE layer, every expert at 4.0 bits per
weight and flagged for the A8 route, 126.5 GiB in all. Put them in the release's folder: a layer whose shard is there
takes its routed experts from it on the route its flag names, and the release's MXFP4 experts for that layer are not
loaded.

```bash
hf download Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8 --revision cced8660ebc62149fcdd4fd0edcd78ad8285f9a7 \
  --include "moe_L*.tffp6" --local-dir ~/models/ernie55
```

Serve the folder with the commands above. Each rank's log names the shards (`ernie5_5: TFQ v6 routed experts in 42
layers, 42 of them on the A8 route`); with the same settings the server loaded in 207.0 s and rank 0 reported
`weights 76.64 GiB`. The ranks' digest covers the release's metadata and safetensors files, not the shards; the
repository's `SHA256SUMS` lists each shard's sha256. Its card compares the shards with the release's MXFP4 experts
([At a glance](https://huggingface.co/Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8#at-a-glance),
[Speed](https://huggingface.co/Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8#speed)) and says how to serve the
same weights on the A16 route ([How to use](https://huggingface.co/Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8#how-to-use)).

## Checks on main

On `main` at `5db64b793e`, built from source with nvcc 13.0 for sm_121, two GB10s over a direct link served the release
and then the release with the shards with the commands above. On both, `tools/bench_concurrent.py --levels 2 --tokens
256 --reps 1 --alone --serial` gave every concurrent reply equal to its request alone and every alone reply equal to
`"draft": false`, greedy and sampled, with 163 to 388 drafted tokens accepted a cell and none drafted with
`"draft": false`.

### Verified two-GB10 receipts on `main`

Interleaved ABBA `tools/perf_receipt.py` receipts on two GB10s at TP=2 over RoCE (prompt cache off, verbatim BF16 KV,
identical token hashes across arms):

| Receipt | Weights | Workload | Measured throughput |
| --- | --- | --- | --- |
| [L2 prefetch default](../receipts/ernie5_5-l2-prefetch-default/README.md) | Release FP8 + MXFP4 | 1 stream, plain decode | `17.761 -> 18.388 tok/s` (+3.53%) |
| [HCA one-launch](../receipts/ernie5_5-hca-one-launch/README.md) | Release + TFQ6-Uniform4-A8 experts | 1 stream, standard pack / 2K cold prompts | `19.118 -> 19.354 tok/s` (+1.24%) / `11.840 -> 12.204 tok/s` (+3.07%) |
| [Copy-first draft](../receipts/ernie5_5-copy-first/README.md) & [zero-grant probe](../receipts/ernie5_5-zero-grant-probe/README.md) | Release FP8 + MXFP4 | 4 streams, bundled DSpark draft on | `38.033` to `38.238 tok/s` aggregate across 4 streams (identical tokens) |
