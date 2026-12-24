# Quality receipts

Every served path stays token-exact with main: no lossy, approximate or output-altering path lands, not even behind a default-off opt-in ([CONTRIBUTING](../CONTRIBUTING.md#exactness-and-precision)).
A quality receipt compares published checkpoints instead, for example a quantized checkpoint against the higher-precision checkpoint it was made from, each served bit-exactly by its own path.
`tools/quality_receipt` is the shared tool for that receipt, so each pull request measures the same things the same way.
Its `--opt-*` options name the candidate checkpoint's arm; they do not admit a lossy mode.
The receipt does not replace the checkpoint's other evidence: bit-exactness against its serial reference, drafted and plain runs, supported shapes and speed.

## What it measures

The receipt compares two arms on one pinned prompt pack: the reference arm (the higher-precision checkpoint) and the candidate arm (the checkpoint under review).

1. **KL divergence and top-1 agreement**, per domain (code, prose, JSON, math, multilingual).
   The reference arm writes a greedy continuation for each prompt, and both arms are scored on those same tokens, position by position (teacher forcing).
   The receipt gives the mean, p99 and largest per-position KL(reference || candidate), top-1 agreement, and on the prompt path the mean logprob the candidate arm lost on the reference's tokens.
2. **Tool-call margins.**
   Four probes offer two similar tools (or one call with a close argument) and ask in words that lean a little towards the wrong one.
   At the token where the right name or value first differs from its rival, the receipt gives the margin (its logprob less the best other listed token's) on the reference and candidate arms, and whether the two arms' choices on that path differ (a flip).
   The wording does not make a margin tight on every model: the receipt records the reference margin it observed, and only a bound the reviewers agree, `--tool-max-margin`, makes a probe tight-margin evidence.
   A probe is `scored` when both margins were measured on its own path and the reference margin is within that bound, and `wide` past it.
   Without a bound every measured probe is `unbounded`: its margins and flip are a diagnostic, and `--max-tool-flips` fails.
   A probe whose reference reply never writes the expected text, or whose reference row on that path prefers another token, is `reference_missed`; one without both margins, or whose decode row was a prompt pass, is `unqualified`.
3. **Long-context recall.**
   A needle (a cabinet number and its access phrase) sits 40% into generated filler, fitted to 4K, 16K and 32K tokens by default, and each arm answers greedily.
   A loss is a needle the reference recalls and the candidate arm does not.

Each check runs on two paths, since two checkpoints can differ on one and not the other:

- **prompt**: both arms score prompt and continuation in one prompt pass (`prompt_logprobs`, rows keyed by token id).
- **decode**: each arm's own decoding rows (`/v1/completions` `logprobs`).
  The candidate arm generates greedily; where its token parts from the reference's, it restarts one reference token further on, so every row has the reference's context.
  A request's first row is its prompt's last row, computed by the prompt pass: after a restart that position is counted as a restart, never as decoded.

## KL over the union of listed tokens

The server lists at most 20 alternatives a row, so the full distribution is not available.
KL is taken over every token either arm lists, each its own bucket with each arm's own value, plus one bucket for the rest.
Grouping tokens never raises KL, so the value is a lower bound on the full-vocabulary KL, and exact when the listed tokens carry all the mass.

- After both arms are collected, each arm scores the tokens only the other arm lists (a fill): one prompt pass per token, ending at that position.
  On the prompt path every position is then complete.
  A fill's best token must match its row's, so a fill from another server is refused.
- No request returns a decode-path value for a token a decode row does not list, so on the decode path a position where the arms list different tokens is unresolved: it counts for top-1, not for KL.
- A rest within 1e-6 of zero counts as zero (float32 rounding); reference rest mass against none on the candidate arm is an infinite KL, never clipped.
- Decode alternatives are keyed by their decoded text, as the legacy completions form gives them; two tokens that decode alike keep only the first.
  Top-1 agreement compares token ids.
- Replies run with `ignore_eos` to a fixed length (64 tokens, 24 for needles), so late positions may follow an end-of-text token.

The receipt lists these in its `approximations` field.

## Coverage

Every row is checked before it counts: listed alternatives present, keys of the path's type and unique, finite logprobs at most 0, total at most 1 + 1e-6, and the row's own, forced and best tokens consistent with them.
A reply must hold the pack's token count.

Each domain on each path records its eligible positions, the positions KL and top-1 were measured at, restarts and unresolved positions; each item records the same.
A check passes only when it measured something, its value holds, and it measured at least `--min-coverage` (default 1) of what it should: positions for KL and top-1, probes for tool flips (`wide` and `unbounded` probes are not eligible), needles for recall.
Both arms must declare the same paths; `--paths prompt` or `--paths decode` runs one path, and the receipt records that scope.

## Running it

Both arms need a server that advertises `logprobs` and, for the prompt path, `prompt_logprobs` in `GET /v1/models`, and a context at least as long as the longest needle.
On macOS and Linux the tool launches the binary once for each arm, one after the other.
Each launch serves a Unix socket the tool binds in a private folder and passes with `--listen-fd`, so no other server can answer for it; the tool stops each server by its own process group, also when a start is interrupted.

```sh
python3 tools/quality_receipt run --out receipts/nax \
  --bin zig-out/native/bin/tensorfold-native --model ~/models/Qwen4-27B-TFQ4 --ref-model ~/models/Qwen4-27B \
  --ref-args "--context 40960" --opt-args "--context 40960" --ref-switch context-40960 --opt-switch context-40960 \
  --engine-src . --device m5-max-128g --checkpoint Qwen4-27B-TFQ4@4567cdef --ref-checkpoint Qwen4-27B@0123abcd \
  --max-kl-mean A --max-kl-p99 B --min-top1 C --tool-max-margin D --max-tool-flips 0 --max-recall-losses 0
```

`A`, `B`, `C` and the tight-margin bound `D` (nats) are the numbers the pull request's reviewers agreed for that checkpoint; the tool holds no defaults.
`run` launches the reference again for its fills when the candidate arm lists tokens it did not.

The reference arm never inherits a variable the candidate arm sets, even from the calling shell.
The reference arm serves its own checkpoint: `--ref-model DIR --ref-checkpoint NAME@REV`.
For servers that are already running, give `--ref-url` and `--opt-url`, each binary's sha256 (`--ref-binary-sha256`, `--opt-binary-sha256`) and each switch label (`--ref-switch`, `--opt-switch`).
Such a server runs as it was started: `--ARM-env`, `--ARM-args` and `--ARM-model` are refused with a URL (by `fill` too, even with nothing to score), and the operator checks that each server runs the settings its label names.
When the arms run on different machines, pin once, collect each arm where it runs, fill the reference, and compare anywhere:

```sh
python3 tools/quality_receipt pin --url http://127.0.0.1:8080 --out pack.json
python3 tools/quality_receipt collect --arm ref --pack pack.json --ref-url URL ... --out reference.json
python3 tools/quality_receipt collect --arm opt --pack pack.json --reference reference.json --opt-url URL ... --out optin.json
python3 tools/quality_receipt fill --arm ref --pack pack.json --in reference.json --against optin.json --ref-url URL ... --out reference.json
python3 tools/quality_receipt compare --pack pack.json reference.json optin.json --out receipts/nax [thresholds]
```

`pin` renders the prompts through the server's chat template with thinking off (`--chat-kwargs`) and fits the needles (`--needle-lengths`, `--depth`); both arms then send the same token ids.
`--ref-body` and `--opt-body` add request fields such as `{"draft": false}`; the receipt records them as given.

## Provenance and thresholds

Each arm records its engine commit (`--head`, or `--engine-src` for a checkout's HEAD), the server binary's sha256, the device, the checkpoint and revision, and the switch that makes it.
Collection refuses to start without all five, and the comparison refuses arm files that lack them, ran another pack, did not follow the same reference continuation, or were not filled against each other.

The switch is a public label without paths.
A launched arm without serve arguments may take its `K=V` variables as its label when each is plain (no path, no name ending in KEY, TOKEN, SECRET, PASSWORD or FILE); otherwise, and for every URL arm, `--ARM-switch` is required.
Serve arguments are never copied into a receipt, and the served model id, which may hold a path or a key, is recorded only as its sha256 (`served_model_sha256`).
Server logs stay in the run folder.

Thresholds are inputs: `--max-kl-mean`, `--max-kl-p99` and `--min-top1` hold for every domain on every path, `--max-tool-flips` and `--max-recall-losses` count over all probes and needles.
A threshold with nothing to measure fails.
With no threshold the verdict is `ungated`; the receipt lists the checks that were not gated, and the pull request states the thresholds its reviewers agreed.

## Output

`quality-receipt.json` holds the schema (`tensorfold.quality-receipt/1`), both arms' provenance, the pack's sha256, the paths, the approximations, per-domain statistics and coverage on each path, each prompt's first divergence, restarts and coverage, the tool-margin and recall tables, the thresholds, every check and the verdict.
`quality-receipt.md` summarises it for a pull request.
The run folder also keeps `pack.json`, `reference.json`, `optin.json` and each launched server's log, so `compare` can judge again.
The exit status is 0 for `pass` or `ungated`, 1 for `fail`, and 2 when an input cannot be trusted.
