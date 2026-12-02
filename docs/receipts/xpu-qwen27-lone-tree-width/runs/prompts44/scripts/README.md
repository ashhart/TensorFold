# Scripts

- `campaign*.sh`: the arms, one fresh server each. Set `XPU_LIB`, `MODELS`, `TF_BIN` (and optionally `GPU_LOCK`).
  `TF_BIN` is the trace build (PR head + `trace-build.diff`), except `campaign-confirm.sh`, which uses the PR head.
- `make_prompts.py`, `make_long.py`: rebuild the prompt sets from public corpora placed in `inputs/` (not shipped).
  `prompts-manifest.json` lists each prompt's id, regime, token count and the SHA-256 of its content, as `bench_set.py`
  hashes it, so a rebuild can be checked.
- `unpack.sh DEST`: decompress `traces/` next to `requests/` into `DEST/<series>/` for the analysis scripts
  (`RUNS=DEST/campaign`).
