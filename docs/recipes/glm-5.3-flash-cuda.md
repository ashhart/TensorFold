# GLM-5.3-Flash on CUDA

The native CUDA build serves GLM-5.3-Flash at tensor parallel over hosts: from NVIDIA's ModelOpt NVFP4 checkpoint
([1.0.12](../../CHANGELOG.md#1012)), on two ranks from Mia-AiLab's EXL3/TR3 checkpoint
([1.1.0](../../CHANGELOG.md#110), [the checkpoint](glm-5.3-flash.md#exl3)), and in [1.1.5](../../CHANGELOG.md#115) (#1050) from
NVIDIA's FP4-Local checkpoint as stored and from XSFP4, which keeps FP4-Local's tensors outside the routed experts.
Jammed XSFP4, in [1.2.3](../../CHANGELOG.md#123) ([#2041](https://github.com/ashhart/TensorFold/pull/2041)), holds those experts at block 32 in the `csf0_v1` form and loads the same way.
Jammed XSFP4 NZ5, in [1.2.10](../../CHANGELOG.md#1210) ([#2894](https://github.com/ashhart/TensorFold/pull/2894)), is Jammed XSFP4 refitted with E2M1's -0 code read as +5 (`NVFP4_NZ5`) and loads the same way.
A ModelOpt checkpoint may also leave the dense MLPs of layers 0 to 2 as bf16 ([#3680](https://github.com/ashhart/TensorFold/pull/3680)): they are read as stored, as an EXL3 checkpoint's are.
Rank 0 serves HTTP and the other ranks follow its steps, with MTP drafts, concurrent streams and kept prompt states.
The [Python 0.6.6 recipe](glm-5.3-flash.md) belongs to the frozen engine; the native server takes the same `--tp`, `--rank`
and `--master` flags.

## Run

`--rank` of `--tp` places each rank, and `--master` with `--master-port` names rank 0's address and port on the link
between the hosts; they become NCCL's root (`NCCL_COMM_ID`, which may be set instead, and must match when both are)
([placement](../multi-rank-receipts.md)). `TF_GLM_RANK` and `TF_GLM_WORLD` still place a rank as aliases of `--rank` and `--tp` for one release; the start-up warning names the release that refuses them
with the flag to use; a flag and an alias that differ refuse. Give every rank the same arguments: before the weights load
the ranks compare their settings, model and build, and name the field and rank that differ. `--context` takes a
positive limit for GLM. Cross-host ranks also need the same owner-only secret file on every host
([rank authentication](../../SECURITY.md#ranks-on-more-than-one-host)). Generate it once, copy it privately to the other
host, and use that same file on both ranks. On two GB10s, with 192.0.2.1 as rank 0's address on their direct link:

```bash
tensorfold pull nvidia/GLM-5.3-Flash-NVFP4@423acf37583782c51c142d145aef733d72943d93
# on rank 0; copy rank.key privately to rank 1
umask 077
head -c 32 /dev/urandom | base64 > rank.key
# on both hosts
chmod 600 rank.key
# on rank 1
tensorfold serve nvidia/GLM-5.3-Flash-NVFP4 --tp 2 --rank 1 --master 192.0.2.1 --master-port 29583 \
  --rank-secret "$PWD/rank.key" --context 245760 --parallel 1
# on rank 0 (192.0.2.1)
tensorfold serve nvidia/GLM-5.3-Flash-NVFP4 --tp 2 --rank 0 --master 192.0.2.1 --master-port 29583 \
  --rank-secret "$PWD/rank.key" --context 245760 --parallel 1
```

Set `NCCL_SOCKET_IFNAME` and `NCCL_IB_HCA` for the link between the hosts as NCCL documents them. Each rank keeps a
TCP line to rank 0 on the port after the root's (29584 here), opened before NCCL: a rank that fails, refuses or
dies stops the others.

The contributed runs read that revision. The repository's later commit `da920bb0`, which declares the MTP layer as
BF16 in the quantization ignore lists, was not among them. On shipped 1.1.0 these settings loaded the whole checkpoint
in 302.1 s, and rank 0 reported `model 96.11 GiB; 1 stream at once, 3.16 GiB each at a 245760-token window, of 5.8 GiB
left after a 12.2 GiB reserve` and a 5.8 GiB prompt cache
([#1040](https://github.com/ashhart/TensorFold/issues/1040)).

FP4-Local takes the same commands with its own name: `tensorfold pull
nvidia/GLM-5.3-Flash-FP4-Local@76348ddb2be2e35e39ecfc00e75dc07703f4f3d5`, then `nvidia/GLM-5.3-Flash-FP4-Local` on every
rank. Its [receipt on `main`](../receipts/glm-fp4local-3a56d4eb/README.md) (`3a56d4eb92`, two GB10 at TP=2) has drafted
replies equal to plain, concurrent to alone and resumed to cold, 90.2 GiB of model a rank, 23.9 tok/s plain and 34 to 42
drafted at one stream, and about 1,430 prompt tokens a second from 2,048 to 65,536 tokens.

## Requests

- `--vision` on every rank reads images and video: rank 0's tower encodes them and sends their rows and spans to the
  other ranks ([1.1.0](../../CHANGELOG.md#110)). Video needs `libtfvideo`
  ([video](../vision.md#video-on-the-native-server)); without it, `--vision-video-tokens` defaults to 64 rather than
  16,384, so no stream's plan sets aside 128 MiB for video rows that nothing fills. Install it on every rank or none.
  `TF_GLM_VISION_HOST=1` keeps the tower's bf16 weights in pinned
  host memory and copies each part of a pass into one device slot as it runs (240 MiB for GLM-5.3-Flash's tower instead
  of its 1.05 GiB), leaving rank 0 that much more room for KV pages. Checked on two RTX PRO 6000 Blackwell cards.
  `TF_GLM_VISION_FUSED=1` (opt-in) runs the tower's attention as the full-attention kernel the other towers use
  (`vision_kernel` at head dim 64, the same code as RADIO's and MOSS-Image's) instead of two cuBLASLt products
  around a softmax kernel: no scores or weights are written, so a large image's first token comes much sooner.
  That kernel takes its maximum a 64-key tile at a time and sums in another order than cuBLASLt, so a reply to a
  prompt with images can differ from the unset path's; text-only prompts are untouched.
- Nonstreaming `/v1/completions` requests return `prompt_logprobs`, structured output follows its schema with drafts
  on, and required and named tool calls use the model's tool markup ([1.1.1](../../CHANGELOG.md#111): #1016 to #1018).
- `--kv-cache fp8` is an opt-in FP8 latent cache ([1.1.2](../../CHANGELOG.md#112)); BF16 remains the default and the
  only qualified cache. FP8 is lossy, so its replies differ from the BF16 cache's, and a mode that changes tokens is
  not qualified. A diagnostic receipt on FP4-Local at TP=2 on two GB10
  ([receipt](../receipts/glm-kv-fp8-3a56d4eb/README.md)) measures how far it moves: teacher-forced over 360,418
  positions, the mean NLL within 0.06% and the best token the same at 95.5% of positions, a KL over the top 20 of
  0.016 where NVFP4 against FP4-Local is 0.043; a token's cache 6,960 bytes a rank against 13,056 (−47%), beside the
  231 MiB each stream holds either way; cold prompts 3 to 5% slower.
- `TF_GLM_HOST_CACHE=1` on every rank keeps kept prompt states in pinned host memory instead of on the card, so a
  long conversation's next turn resumes when the card has no room left for its state (#1510). `--prompt-cache-gib`
  sizes the host cache on each rank (8 GiB unasked, at most half of the available memory), and the KV pool sets no
  device cache aside. Checked on two RTX PRO 6000 Blackwell cards at TP=2 with the EXL3 4bpw checkpoint.
- A kept state larger than the prompt cache's whole budget is not kept (`kept nothing at … passes the … budget` on the
  log), so a long conversation's next turn runs its prompt again from the start. With KV pages, `TF_KV_SHARE=n` keeps a
  prompt's rows as the pool's pages instead of copying them into the cache, and that log line names it.
- With KV pages (the default at two or more ranks), the pool sets the windows the room holds aside before the prompt
  cache, which gets what they leave of its 16 GiB. `--prompt-cache-gib N` sets N GiB aside first, after the engine's
  own window and a fixed part and page for each other stream, and the pool takes the rest. `TF_KV_SHARE=n` sets its n
  kept states' slots aside in the same place.
- `TF_GLM_PROMPT_TAIL=1` keeps a prompt that names no history, as a `/v1/completions` request's, at its last prompt
  chunk start, as a chat keeps its history's, so the same prompt or a longer one resumes there. Those states share the
  prompt cache's budget with chat states, least recently used out first, so long raw prompts between two chat turns can
  push the chat's state out. Unset or 0, a raw prompt keeps none; GLM refuses any other value at startup. The KV
  pages' store (`TF_KV_SHARE`) keeps a prompt's last page either way.
- `TF_GLM_KV_LIVE_HALF=1` on every rank (opt-in) keeps a prompt state with the live half of the double-buffered KDA
  recurrent state alone. The other half is the state before the last prompt chunk or decode window: the forward reads
  the live half and writes the other, every chunk and every decode window flips them, and a keep waits for an empty
  window, so nothing reads the dead half after a restore, which leaves the slot's own copy untouched. A kept state is
  71 MB a rank smaller on GLM-5.3-Flash at TP=2 (34 KDA layers, 32 heads a rank, fp32 128x128 a head) with replies
  unchanged. Checked on two GB10 at TP=2 with a modified (ablated) EXL3 4bpw checkpoint, drafts off and on
  (`docs/receipts/glm-kv-live-half-d3e06e76/`), and again on the rebased head with the recipe's EXL3/TR3 checkpoint,
  drafts on, against upstream `main` and a run with no prompt cache (`docs/receipts/glm-kv-live-half-555f052d/`).
  Saved conversation images (`--learn-conversations`) record whole or live-half form. Use the same setting on every
  rank and when reopening them: a server refuses the other form before reading state payloads. Existing whole
  images keep their bytes. A live-half image requires uniform KDA copy bits; a mixed-half keep is refused by name.

- `TF_GLM_KV_HOST=1` on every rank (with KV pages, BF16) keeps the KV pages' latent rows in pinned host memory: the
  device keeps the pooled index keys, and each sparse call copies only the rows it picked into device slots. The KV
  pool then costs the card 768 bytes a token instead of 13,056, so a 1,048,576-token window fits beside the weights.
  `TF_GLM_KV_HOST_GIB` sizes the host pages (one full window unasked); `TF_GLM_KV_HOST_SHARED=1` gives the ranks of
  one host a single copy in `/dev/shm`. Checked on two RTX PRO 6000 Blackwell cards at TP=2.
- `TF_KV_SHARE=n` (with KV pages, 64 at most) keeps prompts' rows as the pool's pages, and the startup plan sets aside
  a slot for each of the n kept states' other parts first, where an asked cache goes, as many as fit there; the rest of
  the prompt cache goes to the pool's pages after the windows. Where the room would hold one more whole window, the
  slots come out of it, so the pool holds fewer pages than it would without them. A named `--prompt-cache-gib N`
  bounds the slots too: the startup line names them, and when fewer than n fit, how many, and the
  `--prompt-cache-gib` that holds all n where one does.
- `TF_GLM_GRAPHS=1` on every rank (opt-in) replays the verify windows as CUDA graphs, with replies equal to eager. On
  two GB10s at TP=2, decode went from 81.0 to 82.9 tok/s at one stream and from 135.1 to 140.1 at four, with about
  1.8 GiB less available memory a rank (#2279).
- `TF_GLM_CHUNK_SOLO=4096` on every rank (opt-in) lets a prompt pass take 4,096 rows while no other stream is decoding.
  Unset or `2048`, every pass takes 2,048 rows and nothing extra is held. See [Prompt chunk size](#prompt-chunk-size).
- `TF_GLM_REQUEST_STARTS=1` on rank 0 (opt-in, off by default) cuts each prompt pass at the request's message starts
  too, and every 2,048 rows from the last cut, so a chat's next turn resumes where its previous turn's history ends
  instead of at the last 2,048-row point. Rank 0 sends the cuts to the other ranks. A pass with starts takes no solo
  or batched pass. With a prompt cache it also runs warm turns: 150 ms after a reply, in idle time, rank 0 prefills
  the reply as the next turn's prompt will render it and keeps the states at the next turn's own cuts inside it, so
  after a reply longer than 2,048 tokens the next turn resumes inside the reply. The cuts are the ones above (starts
  at least 256 tokens apart), so a resumed turn chunks as a cold one and its tokens are the same; a request that
  arrives stops the warm pass at its next chunk. Kept states then carry DFlash2's context ring on every rank, so a
  resumed turn drafts from the same window as a fresh one. GLM refuses the switch at startup with `TF_KV_SHARE`
  above 0 or with `--learn-conversations` (#2404, part of #2396; warm turns #3109).
- `TF_GLM_DENSE_BITS=4` (EXL3 at TP=2, off by default) repacks the BF16 dense layers to 4 bits at load. Decode is
  faster (24.8 to 35.0 tok/s in one user's run), but replies differ from the default, so it is lossy and stays opt-in
  (#1761).

## Verified copy drafts

`TF_GLM_COPIES=1` on rank 0 tries the lane host's cost-priced root/context copies, with a four-token history match.
Unset or 0 retains the existing policy. Copies use the normal target verify/partial-keep path and require no external
drafter; `--no-drafts` and `"draft": false` remain plain. MTP uses its timed window prices; DFlash2 keeps its seed
prices. Observed copy rejections can cut an offer to zero rows. The opt-in's head confidence is a maximum prefix;
cost may choose plain.
See [copy pricing and the required TP=2 comparison](cuda-lane-copies.md#glm-on-cuda). On one checkpoint, copies kept
every reply the same token for token, but sped some loads up and slowed others, so the default stays off (#1910).
`Bizuayeu/GLM-5.3-Flash-Jammed-XSFP4`, greedy, two GB10s at TP=2 with `--parallel 4`, main `0fed2e4a5f`: decode
tok/s with copies on against `TF_GLM_COPIES=0`, four fresh launches (off, on, on, off). The on launches turned copies
on through a local default that takes the same path as `TF_GLM_COPIES=1`.

| Load | 1 stream | 4 streams, per stream | 4 streams, aggregate |
| --- | ---: | ---: | ---: |
| A quoted document (~400 tokens back) | +8.1% faster | +0.6% faster | −0.4% slower |
| Code | +2.3% faster | −1.0% slower | −1.5% slower |
| One code prompt on every stream | −0.2% inside | +10.1% faster | +11.0% faster |
| A file edited back | +9.9% faster | +1.5% faster | +2.5% faster |
| Prose | −3.6% slower | +9.7% faster | +6.5% faster |
| Prose after a 31K-token prompt | −0.8% inside | +6.7% faster | +4.0% faster |
| Prose after a 56K-token prompt | −0.6% inside | +6.6% faster | +4.6% faster |

Faster is a copy-on mean above both copy-off launches, slower one below the copy-off mean by more than the copy-off
range (0.25% at least), and inside the rest. Other checkpoints and sampled replies may read differently.

## Window prices

`TF_GLM_MTP_CHAIN=1` on every rank is an unqualified, default-off experiment for native greedy MTP at TP=2.
At depths 2 to 15, intermediate token IDs stay on the device and all rank-pick words are read once at the end.
Each depth still runs the same top-1 or top-1-with-sums kernel, rank gather and MTP forward. The original host scan
still computes the returned IDs and confidence values. Integer comparisons in the intermediate selector preserve
ties, signed zeros, subnormals and the host scan's NaN rule. Sampled or structured drafts, DFlash2, full GLM-5.3,
in-process shares and other rank counts retain their existing paths. The switch is part of rank agreement and the
timing-cache identity. Turning it off requires no new picker symbol in an older kernel image.
No device speed or whole-model equality receipt is recorded for this experiment. Compare main, head with the
switch off and head with it on, at identical checkpoint content and settings, before enabling it by default.

Decode windows reach 32 rows and MTP chains 15 drafts. With drafts and enough scratch context, rank 0 races
classic NVFP4 experts against the factored form, which gives the same bits, over real text on every rank at windows
of 1, 2, 3, 4, 6, 8, 12, 16, 24 and 32 rows. Five untimed sweeps of every width on both forms come first, then each
width's timed windows take the two forms in turn, classic first on even rounds and factored first on odd ones, so
neither form is timed in a load's first seconds, and a drift through the race or a window right after a switch of
form falls on both alike. Each width keeps its faster form, classic unless factored is more than 1% faster, and a
window runs on the form of the narrowest timed width that holds it. `TF_GLM_EXPERT_FORM=classic` or `factored`
names one form for every width instead and skips the race, so launches compare at one form, and a load that times
nothing still runs it (`glm: expert form (untimed)`); a named form's startup line puts `(TF_GLM_EXPERT_FORM)` after
the form's word. MTP prices each width at its kept form's time, with straight lines between them, and a chained
draft step. Its startup line reports `glm: windows (timed)` and the forms: one word when every width shares one,
else the more common form and the widths where the other runs, as in `experts factored, classic at 4 and 6 rows`.
DFlash2 keeps the existing seed forward and step prices in lone and shared rounds; it times only the target
expert-form race and reports `glm: expert form (timed)`. No unused DFlash2 window or draft-step table is measured or
published to the lane core.

The measurements stay in `~/.cache/tensorfold/window-costs`, keyed by the build, GPU/driver, full checkpoint and drafter
identity, drafter precision, rank count, layer limit, L2-prefetch options, loaded NVFP4 decode warps, KDA and matmul
modes, dense/head bits, KV placement, the recorded NCCL channel/P2P settings and a form `TF_GLM_EXPERT_FORM` names, so
a named form never reads the race's record. The DFlash2 form-only records have separate keys from window tables. An
identity too long for its buffer skips both price caches with a log line and still measures the required work; it
never truncates an identity or refuses the model for that reason.

An older TP=2 GB10 receipt, before the unused DFlash2 timing was removed, had one empty-price-cache load of 85.2 s
and other loads of 70-75 s. Its drafter mode is not recorded. That single sample does not estimate this startup path.
A `(kept)` load skips the work its valid record covers. With `--no-drafts` nothing is timed. Timings steer windows
and expert-form choice, never tokens. MTP's lone depth rule uses its measured window and step prices; its shared
rounds retain the prior zero step price. DFlash2 retains the prior 1.6/7 ms step price in lone and shared rounds.
The three-draft shared MTP cap does not apply with `TF_GLM_COPIES=1`.

A host-KV gather wider than 16 rows invalidates the saved narrow row list before overwriting its slots. Otherwise
a later narrow gather could reuse rows from before that wide overwrite. The existing invalidation is retained; the
revised key and fixtures do not change the gather arithmetic.

## Four cards in one host

The following receipt is historical, from 9200a3064 with its experimental window changes. It does not qualify
the current price-cache identity or 32-row contract additions. Its DFlash2 rows were measured with timed DFlash2
lone and shared prices, which this branch no longer applies: DFlash2 keeps main's prices.

NCCL allows direct card-to-card transfers on AMD hosts only up to two GPUs, so set these on every rank at three or more:

```sh
export NCCL_P2P_LEVEL=SYS NCCL_MIN_NCHANNELS=4 NCCL_MAX_NCHANNELS=4 TF_GLM_PREFILL_REDUCE=gather
```

`NCCL_P2P_LEVEL=SYS` takes a 32 MiB all-gather from 8.3 to 36.9 GB/s. `gather` replaces the default `split`, whose direct
exchanges took 86% of a rank's prompt time here, and gives the same tokens. Four channels shorten the small decode
gathers by up to 20%. Without these, the same server managed 166 tok/s on code, 128 on chat and 1,330 on prompts.

Four RTX PRO 6000 Blackwell Max-Q cards at TP=4 (sm_120, 300 W, one Threadripper PRO host), `nvidia/GLM-5.3-Flash-NVFP4`
at revision `09b04e5e`, `--context 245760`, tok/s. Before is `main` at `9200a3064` with the settings above, and after is
the windows, prices and expert race on the same commit. Every reply equalled its `"draft": false` run and every
concurrent one its run alone.

| Drafter | Case | Before | After |
| --- | --- | ---: | ---: |
| MTP head | Code, one stream, greedy | 235.8 | 291.8 |
| MTP head | Chat, one stream, greedy | 146.4 | 190.3 |
| DFlash2 | Code, one stream, greedy | 254.3 | 304.8 |
| DFlash2 | Chat, one stream, greedy | 167.0 | 202.2 |
| DFlash2 | Code, one stream, temperature 1 | 187.7 | 215.2 |
| DFlash2 | Chat, one stream, temperature 1 | 158.3 | 189.1 |
| DFlash2 | Code, 8 streams, eight different prompts | 473.7 | 542.8 |
| DFlash2 | Code, 16 streams | 649.2 | 685.4 |
| DFlash2 | Prose, 8 streams, eight different prompts | 392.7 | 429.7 |
| DFlash2 | Prose, 16 streams | 526.0 | 583.6 |

One-stream runs are `tools/bench_openai.py` at 512 tokens and stream runs `tools/bench_concurrent.py` at 256. DFlash2's
weights are Apache-2.0. After uses `TF_GLM_DRAFT_CONFIDENCE=0.4` and before keeps the default 0.7. Cold prompts
are unchanged at about 4,430 tok/s from 8K to 131K tokens, and a repeated code reply reaches about 850 tok/s with
windows of up to 32 rows. Other GPUs and rank counts are not covered here.

## More ranks

With `TF_GLM_PREFILL_REDUCE=ring`, the startup peer warm-up touches only each rank's next and previous neighbours,
using the existing rank order (#2126). With `gather`, the warm-up is one all-gather of the same size, which connects
the collective gather uses and posts no point-to-point (#2569). The default split mode still warms every peer.
With `TF_GLM_PREFILL_REDUCE=bi` (opt-in, four ranks only; refused at boot otherwise), a split piece's partials are relayed
along both ring directions: the rank behind takes its block backward, the two-ahead owner's block goes forward through one
transit, so a rank sends four blocks in two dependent steps instead of six in three, a third fewer bytes on the same
`ncclSend`/`ncclRecv` to the same neighbours, and warms as `ring` does. Every owner's slot holds the same partial as `ring`'s
relay leaves it, so the unchanged glue folds the same four partials in the same order and output tokens and logits equal
`ring`'s. Fingerprint value 4.

On four GB10s cabled as a switchless ring, each linked only to its two neighbours, TP=4 starts and serves with
`TF_GLM_PREFILL_REDUCE=gather` (#2569). Ring and split don't start there yet: their exchanges are NCCL
point-to-point, and NCCL picks a receive's port by channel rather than by peer, so a receive can wait on the
missing link (#1971). The ring also needs these NCCL settings at start (#1971):

- `NCCL_CUMEM_ENABLE=1` and `NCCL_RUNTIME_CONNECT=1`. The engine sets both to `0` when they're unset. With cuMem
  off, NCCL connects its trees inside init, and a four-rank tree crosses the missing link. The engine turns cuMem
  off by default because NCCL's cuMem buffers wore out GB10's driver pool under load; the ring's runs reported no
  driver errors with it on.
- `NCCL_ALGO=Ring`, and a graph for each rank that receives on the port toward the previous rank and sends toward
  the next.

For switchless RoCE links on separate IPv4 subnets, use NCCL 2.30.7 or later: [subnet-aware
routing](https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/transport/net_ib/connect.cc#L61-L62)
first shipped in [v2.30.7-1](https://github.com/NVIDIA/nccl/commit/5c1c4288e6627e9b442eda997aa6ee9136cda0bd).
Point each rank at a newer `libnccl.so.2` with `LD_LIBRARY_PATH=/path/to/nccl/lib`, retaining other trusted library
directories.
Set `NCCL_IB_SUBNET_AWARE_ROUTING=1` and `NCCL_IB_SUBNET_PREFIX_LEN=24`, keeping the settings above;
the prefix must match the links' IPv4 subnets (24 for /24).
On every rank, check `rank N startup: entering NCCL init (..., NCCL X.Y.Z, ...)` and `NCCL_DEBUG=INFO`
for the selected NIC and subnet-aware overrides.
With gather prefill, replacing 2.28.9 with a build reporting 2.30.7 and enabling these settings fixed startup timeouts
and completed requests.

`TF_GLM_ROCE_MULTI=1` with `TF_TP_ROCE_RELAY=1` relays gathers through both neighbours on such a ring instead of
NCCL (#2352, opt-in, four ranks only). Gathers up to `TF_TP_ROCE_RELAY_MAX_KB` a rank go on the wire (64 KiB by
default, 4 to 1024); larger ones, reductions and exchanges stay on NCCL. On the ring with gather, @Bizuayeu measured
cold 64K prompts in 36.5 s and decode at 73.1 / 60.8 tok/s (code / chat, temperature 0) with the relay off, and
36.7 s and 75.3 / 62.7 tok/s with it on (#2569).

`TF_GLM_LINK_GRAPHS` (opt-in, four ranks only) lets `ring` and `bi` start on such a ring. Set to two NCCL graph files,
the previous link's then the next one's, it makes each rank split a two-rank communicator per neighbour off the world's
and post the modes' sends and receives as in-place `ncclBroadcast`s on that link's own communicator; the rows, the fold
and every kernel are unchanged. A link's graph is a two-rank ring over that one cable: both `<net dev>` of a channel
name the NIC whose cable reaches the neighbour, and the sender is the link's rank 0 (0 in a rank's next-link file, 1 in
its previous-link file); the rest copies NCCL's own ring search (`NCCL_GRAPH_DUMP_FILE`). Beside another mode, at
another world size, set on some ranks only, or with a file that is missing or gives a `gpu` entry the link's other
rank, the start stops. A prompt piece under 512 rows takes the world's all-gather, as `gather` does: the links' relay
lost below that and won above it, so a chunk of 1,152 rows or fewer runs as `gather` and a 2,048-row chunk's three
pieces all take the links (with `TF_GLM_OVERLAP_PIECES` at 6 or more, none do). The links share the world
communicator's NCCL resources (the engine sets `NCCL_COMM_SPLIT_SHARE_RESOURCES=1` when it's unset); with resources of
their own, batched decode ran 1.6 to 2.1% slower. On the ring, against main with gather, `bi` on links took 0.91 and
0.90 of the cold prefill time at 32K and 64K and `ring` on links 1.04 and 1.03, with tokens and prompt logprobs equal;
`bi`'s decode at 1, 4 and 8 streams came within 1% of gather's or above it, and a short prompt's first token within
1.2 ms of main's gather at 14, 32 and 1,024 tokens ([receipt](../receipts/glm-link-ring/README.md)).

`--tp 3` places a third rank the same way. From 1.1.2 the uneven KDA input projections of TP=3 (22, 21 and
21 heads) run instead of being refused; TP=3 device qualification is pending
([#1067](https://github.com/ashhart/TensorFold/issues/1067)). How a prompt's rows reach the other ranks
(`TF_GLM_PREFILL_REDUCE`) and the RoCE gathers (`TF_ROCE`: on at two ranks, `TF_ROCE=1` at three or more) are in
[placement](../multi-rank-receipts.md#the-settings-the-ranks-agreed-on).

## Prompt chunk size

A prompt runs in passes of 2,048 rows. Kept prompt states sit on that grid, and a stream decoding beside a prompt waits
for each pass to end. A pass that takes more rows reads each routed expert's weights fewer times, so a lone prompt
comes sooner. `TF_GLM_CHUNK_SOLO=4096` lets a pass take two of those chunks when no other stream is decoding as it
starts. With one decoding, or with `prompt_logprobs` or image rows, the pass takes 2,048. Beside `--drafter`, DFlash2
reads a solo pass's taps whole and keeps the prompt's last 2,048 rows as before; its tap buffer holds 4,096 rows, 80 MiB
more on each rank. Solo passes take the place of `TF_GLM_PROMPT_PAIR`'s paired steps, whose second set of buffers they
do not hold.

`TF_GLM_PAIR_EXPERTS=1` is an exactness experiment for these paired steps. Both chunks share one grouped route
and 128-pair block-16 NVFP4 expert items per MoE layer; their activations, slot rows and shared-expert combines stay
separate and in the original order. The default-off allocation and 64-pair path are unchanged. At full size, TP=2
uses 324.30 MiB more scratch on each rank. EXL3 and block-32/CSF0 use the original two-pass path. Device timing
and token hashes are still required; no speedup is claimed.

`TF_GLM_PREFILL_OVERLAP=1` is a default-off TP=2 scheduling experiment with DFlash2. Every prompt chunk whose taps
DFlash2 reads runs its tap exchange on the side stream while the main stream queues the final norm and, for the final
chunk, the LM head; the first tap consumer joins the exchange through an event. The exchange inputs, rank order,
reductions and output bytes stay the same. Overlap off keeps the old main-stream order. An error or cancellation after
entering the overlap drains side before returning, so later prompt work and teardown cannot touch taps still in flight.
A/B runs must compare cold prompt timing and token hashes with a fresh server for each value.

The grid does not move, so warm turns resume where they do unset, and streams decoding beside a prompt see the same
passes. Replies are the same bytes either way. Two costs remain:
- A request that arrives during a solo pass waits for that pass to end before its own prompt runs. After that, the
  passes are short again.
- The prompt buffers are sized for 4,096 rows for the whole run: 1.92 GiB more at TP=2 and 1.56 GiB at TP=3 (and
  DFlash2's 80 MiB), which comes out of the room for KV pages and the prompt cache. In the runs below, TP=2's default cache goes from 4.7 to
  2.8 GiB.

| | TP=2 unset | TP=2 `=4096` | TP=3 unset | TP=3 `=4096` |
| --- | --- | --- | --- | --- |
| First token of a cold prompt, 8K / 32K / 128K (s) | 6.08 / 23.94 / 98.16 | 5.72 / 22.22 / 91.33 | 5.00 / 19.61 / 80.26 | 4.64 / 17.99 / 73.45 |
| First token of a warm turn, 10K history + 500 / 1,500 / 3,000 tokens (s) | 1.40 / 2.06 / 2.87 | 1.40 / 2.05 / 2.83 | 1.14 / 1.67 / 2.35 | 1.14 / 1.68 / 2.31 |
| First token of a warm turn, 40K history + 500 / 1,500 / 3,000 tokens (s) | 1.25 / 2.03 / 3.05 | 1.26 / 2.04 / 3.03 | 1.02 / 1.67 / 2.51 | 1.02 / 1.66 / 2.48 |
| Gap between a decoding stream's tokens beside a 32K prompt, median / longest (ms) | 1,474 / 1,749 | 1,478 / 1,751 | 1,219 / 1,444 | 1,219 / 1,459 |
| That stream's tokens during the prompt | 17.0 | 16.5 | 16.0 | 16.5 |
| First token of a short request sent 6 to 8 s into a 32K prompt, mean (lowest to highest) (s) | 1.27 (0.88 to 1.65) | 2.48 (1.35 to 3.47) | 1.24 (0.70 to 1.67) | 1.73 (1.07 to 2.67) |
| That prompt's first token (s) | 23.54 | 23.27 | 19.32 | 18.99 |

Each setting is two fresh servers (one at TP=2 for the cold row), `--parallel 4 --context 524288`, `TF_KV_PAGES=on`,
`Bizuayeu/GLM-5.3-Flash-XSFP4` with its MTP drafts. Cold prompts are Python source at `--prompt-cache-gib 0`, and a
repeated filler line gains 2 to 5% at the same sizes. The other rows ran with the prompt cache on (the default at TP=2,
2 GiB at TP=3). Three rows at TP=2 that waited on the heat guard are left out.

It doesn't pay with every checkpoint. With `nvidia/GLM-5.3-Flash-NVFP4` on two GB10s at `--parallel 1 --context 65536`,
`=4096` made cold prompts slower: 8K and 32K prompts ran 12 to 14% slower (about 1,280 against 1,480 tok/s at 8K), and
the model took 1.9 GiB more at startup. That's two fresh servers each, with the same tokens either way. Leave it unset
there.

At TP=3 with `TF_GLM_ROCE_MULTI=1` (#1524) the gain is a little under half: on three GB10s at `--parallel 8` with
`TF_KV_SHARE=32` and `TENSORFOLD_PREFILL_SHARE=0.7`, not the table's settings, cold Python-source prompts of 8K to
128K tokens came 3.2 to 3.4% sooner with the wire and 7.3 to 8.4% sooner without it, two fresh servers each. The wire's
extra time is in the side stream's exchanges and grows when solo doubles a pass (#1994). `TF_GLM_OVERLAP_PIECES`
(1 to 8, the same on every rank; unset, 8 when `TF_GLM_CHUNK_SOLO=4096` and `TF_GLM_ROCE_MULTI=1` are both set at three
ranks or more, where the wire opens, and 3 otherwise) cuts a prompt chunk's exchanges into that many row pieces.
In a further run
at those settings, solo on the wire came 1.7 to 3.6% sooner at 3 pieces and 6.1 to 7.8% sooner at 8, against the wire
without solo at 3, with the same tokens; in another, 8 pieces without solo stayed within 1% of 3 (#1994).

## Long runs on GB10

Long prompts and long runs of replies heat a GB10. The runbook's [heat bands](../../RUNBOOK.md#linux-and-cuda) (with a
1,035,295-token prompt at TP=3), [CPU pinning](../../RUNBOOK.md#gb10-cpu-pinning-for-long-cuda-runs) and
[GPU clock cap](../../RUNBOOK.md#gb10-gpu-clock-cap-for-long-cuda-runs) each carry a measured GLM-5.3-Flash run.

## Windows past 1,048,576 tokens

GLM-5.3-Flash's attention keeps no rotary positions (`qk_rope_head_dim` is 0, and KDA keeps none), so only its trained
length, config.json's 1,048,576 tokens, bounds the window. `TF_GLM_CONTEXT_CEILING` sets the window `--context` may ask
for and `--context 0` serves. GLM reads it at its open, and the startup log says when the window passes the trained
length, past which the quality is the operator's to check. On three GB10s with `Bizuayeu/GLM-5.3-Flash-XSFP4`,
`TF_GLM_CONTEXT_CEILING=2097152`, `--context 2097152 --parallel 1` and no prompt cache, rank 0 took 4,097 KV pages, and
a 1,996,430-token prompt answered all three of its passphrases.

## Shared KDA operator

`cuda.kda` owns the fused and three-kernel chains and single-layer and batched saved-row replay.
Its current envelope is 128 key and value channels, four convolution taps, BF16 input/output rows and FP32 state
and sums. Heads belong to the caller's rank, including uneven shares. Strides are elements; projections, convolution
commit and checkpoint geometry stay with the family. This extraction does not add a Ling serving path (#850).

The `glm_kda` image retains its six exported symbols, launch bounds and `-O3 --fmad=false` flags.
The arithmetic bodies live in `zig/kernels/cuda/common/kda.cuh`; no reduction or rounding expression changes.
`zig build test-kda-host test-glm-tp3-host` checks launch arguments against the frozen predecessor and GLM's
projection dispatch. Host tests do not prove machine-code identity: before landing, run the complete
[CUDA SASS comparison](cuda-sass-identity.md) against the parent before extraction, then `tf-cuda-test glm-ref`
for the independent FP64, fused/wide and replay checks, and the complete CUDA kernel contract.

## Decode gather post

`TF_GLM_GATHER_POST=1` (default) lets a two-rank RoCE gather fold its FP32 shards rank 0 first and run HC post, or the DSA-only residual add, in the gather tail. The BF16 branch conversion and HC multiply/FMA order match the separate kernels. Decode windows up to 32 rows use this path; prefill, NCCL-only collectives, other rank counts and older images without `roce_gather_post` retain the separate post. Set `TF_GLM_GATHER_POST=0` on every rank to compare them. The switch participates in rank agreement and the lane-cost cache identity.

Before performance qualification, build the CUDA runner with the release nvcc, run the `GLM TP2` replacement contracts and their own-shard-twice controls, and inspect the pending `roce_gather_post` resource record. The contracts seed the real gather protocol on one GPU; they do not replace a two-machine RoCE run. Compare exact tokens for code and chat, one and two streams, with the same checkpoint, prompts, seeds and cache state on both ranks.


## Shared expert during decode

`TF_GLM_SHARED_EXPERT=1` (default) forks the shared gate/up, activation and FP32 down projection onto an owned nonblocking stream, while the router and routed experts run on the main stream. An event forks after the normalized input, and the main stream joins before combination; CUDA graph capture preserves those edges. The FP32 down output is the logical last slot in a separate contiguous allocation, so the combine reads it last with the original weights and FMA order and needs no `put_slot` copy. Routed slots retain their original stride. Direct EXL3 keeps its existing tail combine. Prompt and partial-fill paths keep the original serial implementation.

Set `TF_GLM_SHARED_EXPERT=0` on every rank for the old serial path. This switch also participates in rank agreement and the lane-cost cache identity. TFQ shared projections borrow kernel handles but own private dense scratch with the parent's capacities, split-K choices and row chunking. They cannot overwrite routed-expert rotation or activation scratch. This costs additional device memory when those formats are loaded; reserve and inspect it before serving. There is no allocation inside capture.

Run the `GLM separate shared slot` contract and its omit-shared control, including graph replay, before the same two-rank model/token A/B. The contract covers the slot-layout replacement and event edges with seeded projection outputs; the model A/B must cover real shared and routed projections running concurrently. The new combine resource record remains pending until measured with the release compiler.
