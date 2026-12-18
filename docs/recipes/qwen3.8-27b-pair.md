# Qwen3.8-27B on two Macs over Thunderbolt

Speed-up mode splits one Qwen3.8-27B reply across two Macs over a Thunderbolt 5 cable: both Macs hold the same
`TensorFold/Qwen3.8-27B-MLX-4bit` checkpoint, each serves it from its own directory with its own settings file, and
rank 1 starts before rank 0.
Speed-up mode is opt-in: a one-Mac serve passes no `--speed-up` and keeps its defaults, and both ranks of a pair pass
their settings file.
[Speed-up mode](../speed-up-mode.md) builds the server, sets up MCDMA and writes the two settings files; this
page covers what the 27B pair serves and what it leaves out.
Send requests to rank 0 only; rank 1 holds the other half of the split weights and replays rank 0's rounds.
Rank 1's `/health` answers as rank 0's does, and a request sent to it is refused with
`speed-up mode: this Mac runs rank 0's requests; send requests to rank 0`.

```bash
# rank 1, on the second Mac: start it first
zig-out/native/bin/tensorfold-native serve ~/models/qwen3.8-27b \
  --speed-up rank1.json --port 4101 --parallel 1 --context 32768 --no-update-check
# rank 0, on the first Mac: start it within five minutes of rank 1
zig-out/native/bin/tensorfold-native serve ~/models/qwen3.8-27b \
  --speed-up rank0.json --port 4100 --parallel 1 --context 32768 --no-update-check
```

`--parallel 1` is required: a pair serves one greedy stream, the default `auto` asks for up to eight, and any other
count stops with `--speed-up serves one greedy stream: pass --parallel 1`.
`--context` defaults to 32768 for this model, and `--no-update-check` is the compatibility switch it is on one Mac,
so beyond `--parallel` and the settings file each command is what that Mac runs on its own.

A pair is slower than one Mac at plain decode. On the contributor's two Macs, plain greedy decode ran at 4.58 tokens
a second on the pair against 14.41 on one of the same Macs alone, 3.15 times slower: every token waits on 65
exchanges over the link. With `--drafter` the contributor measured the drafted pair at about 3.5 times the plain pair;
it has not been measured against one Mac that drafts too.

Before either rank serves, the two Macs exchange what their bits come from: the engine build, the GPU family, the
checkpoint, the weight format and the command protocol. When any of these differ, both ranks refuse to start and say
which one, since such a pair would serve tokens that match neither Mac alone. A rank that cannot read its GPU
generation or its checkpoint's identity refuses to start as well, rather than pass that check on a fact it never read.

The link is trusted: rank 1 replays whatever commands rank 0 sends, and neither rank checks who is at the other end.
Run a pair only over a dedicated cable between two Macs you control. Rank 0's API is the ordinary server's, on
127.0.0.1 by default; listening on another address with `--host` is your choice, as it is on one Mac.

Each rank runs every layer. Attention, linear attention, embeddings and norms stay whole on both Macs, as on one, so a
token id means the same thing on both ranks. The MLP's gate and up projections split: each rank computes 8,704 of the
17,408 intermediate rows, and one seam a layer gathers the two bf16 halves, so each rank's down projection reads the
whole 17,408-wide row with the K one Mac uses. The untied lm_head splits by rows, 124,160 of its 248,320 each. That
makes 65 exchanges a token: 64 layers' seams and the head's.
Each projection's output rows are computed on the rank that owns them, with the full-K reduction a single Mac uses, so
no cross-rank partial sum exists. A seam's `pair_gather` carries the two bf16 halves bit-exactly, and the pair needs
no tie policy.
At each decided token each rank takes the argmax over its own half of the 248,320 logits, and `pair_pick` chooses
between the two half-vocab winners; the pair never merges the two halves into one 248,320-row argmax.
A logit that is not finite on either rank is flagged by `pair_argmax` and `pair_pick` answers its sentinel: the request
fails with `error.NonfiniteLogits`, as on one Mac, and a dropped link fails it with `error.PairFailed` rather than
letting a half-vocab argmax stand in for the whole vocabulary's.

`--drafter` runs on a pair: pass the same drafter to both ranks. Both load it and time their draft windows at startup;
rank 0 drafts each round and sends its tree to rank 1, which verifies the same rows and keeps the path rank 0
accepted. `TF_QWEN27_LANES=0` is refused with `--drafter` on a pair, because its serial draft loop sends rank 1 no
rounds.
The pair refuses what it cannot serve rather than quietly serving without it: `--prompt-cache-gib` and `--learn`,
since a pair keeps no prompt states between requests, so each turn prefills its whole conversation, and `--vision`,
because rank 1 replays rank 0's token ids, so an image prompt would run different rows on the two ranks.
A request that samples or carries a grammar is refused too, at the head of prefill with
`speed-up mode: a pair answers greedy only; send the request with sampling and grammar off`,
rather than being answered greedily for one token and failing on the next: a pair serves one greedy stream.
A pair's `/health` says so in its policy line, `speed-up mode: a two-Mac pair, rank 0 answers greedy requests only`;
one Mac's has no policy line.

A pair's logits are byte-identical to one Mac's on the recorded fixtures, so its reply is a single Mac's token for
token. The pair-vs-single gate is `tp_check` (`tf-qwen27-tp-check`), which returns
`error.PairTokensDifferFromSingleMac` on any token difference, with no exemptions. Its `--mode mlp`, the default,
checks the split described above, the one a served pair loads; `--mode full` also splits attention.

The acceptance run replays the checked-in oracle against a served pair: `tools/qwen27/pair_accept.py run` sends
each case twice, and both replies must be identical and match the oracle's `token_sha`; `cold` passes only when
the pair reports no reused prompt tokens. The oracle (`tools/qwen27/qwen38_27b_oracle.json`) is recorded on
`apple-m4`, and `pair_accept.py` refuses a pair when either rank's `/health` reports another GPU family, before it
sends a request: before the M5 the bits come from `simd_qmm` and on the M5 from the lane kernels with their own K
splits, so one family's `token_sha` cannot accept another. Whoever runs a pair on another family re-records the oracle
on rank 0's Mac first, from a single-Mac serve (`tools/qwen27/record_oracle.py` refuses a pair's), then accepts there;
the checked-in record stays `apple-m4`'s.

## Checkpoints a pair takes

A pair takes the MLX affine checkpoints a single Mac takes on Metal, reading the same checkpoint directory on each Mac.
The 4-bit `TensorFold/Qwen3.8-27B-MLX-4bit` stack is the one with a pair receipt: the two-Mac acceptance run and
`tf-qwen27-tp-check` replay one Mac's recorded 4-bit replies against the pair. The 2-, 3-, 5-, 6- and 8-bit affine
group-64 stacks in [the recipe](qwen3.8-27b.md#weights-other-than-4-bit) load through the same readers and split the same way, each rank keeping its rows of the MLP
and head projections while the K split stays the checkpoint matrix's, but no pair run has produced a receipt on them
yet: a pair serve there is unqualified. Nothing CUDA-only is read (no NVFP4, no EXL3); a tied embedding head is
refused at load, as it is on one Mac.
