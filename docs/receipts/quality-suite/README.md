# Quality suite receipts

Each file here is one run of TensorFold Web's quality suite against one checkpoint, made with
[`tools/quality_suite.py`](../../../tools/quality_suite.py). `tensorfold models` shows each checkpoint's score from
these files, and a host test checks that the two agree.

- **The suite.** 228 items from [`web/tensorfold_web/quality.py`](../../../web/tensorfold_web/quality.py), digest
  `cb6d38c977a7`: 100 GSM8K problems and 100 MMLU questions drawn with a fixed seed, 20 instruction checks and 8
  long-context items. Each item has a fixed reply length, and replies are scored by the Bench's strict rules. A run
  under another digest is not comparable. The files here were scored under the earlier digest `d21a62442423`, which
  capped MMLU replies at 32 tokens and long-context replies at 48; `tensorfold models` cites them until each
  checkpoint is run again under the current suite, and says so beside the scores.
- **How it runs.** One request at a time, greedy (temperature 0, top_p 1). Thinking is off when the model's
  `capabilities.thinking_switch` says an off request works, and left at the model's default otherwise. Drafts stay as
  shipped, because TensorFold's replies are the same with them or without.
- **What a file holds.** The suite digest, the checkpoint as `REPO@REVISION` and how that revision was established,
  the engine commit, the chip, the summary overall and per category, and every item's verdict. A missed item keeps
  the first 200 characters of its reply.
- **Names.** `REPO.CHIP.json`, with the repository's `/` written as `--`.
- **One score per checkpoint.** The same weights score within a point or so on either backend. Lightning MLX 4-bit at
  d9d758fb passed 192 items on an M5 Max (Metal) and 191 on a GB10 (CUDA). The three items that differ are GSM8K
  problems, where the backends' rounding sends a long greedy calculation down different tokens. The catalog cites
  the first receipt measured.

Rerun one:

```sh
tensorfold serve REPO --port 8080
python3 tools/quality_suite.py http://127.0.0.1:8080 out.json --checkpoint REPO@REVISION
```
