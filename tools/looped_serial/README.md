# Looped Qwen3.8-27B: the engine against its serial reference

`tf-qwen35-cuda MODEL looped ADAPTER T engine|serial PROMPTS.txt TOKENS OUT.jsonl` decodes each prompt greedily on one stream
(the prompt as prefill chunks, then one row a step) and writes the new token ids and, for every step, a SHA-256 of the whole BF16
logit row, the top two values' bits and the runner-up's id.

- `engine` runs the engine's own loop kernels.
- `serial` runs the same binary with the adapter's entry, mixer, LoRA terms and residual folds replaced by the host reference
  (`zig/src/families/qwen3_5/looped_serial.zig`), built from the adapter file's own tensors and folded again on the host. The
  plain Qwen layers are the engine's own in both runs.
- At `T = 1` the loop adds nothing, so `serial` opens no adapter at all: plain Qwen is the reference for `--loops 1`.

`python3 tools/looped_serial/serial_compare.py engine.jsonl serial.jsonl` must exit 0: every prompt's tokens and every step's
logit row are equal.
`TF_LOOPED_SERIAL_FAULT=skip_entry|skip_mixer|skip_lora` plants a fault in the reference; `serial_compare.py --expect-mismatch`
must then exit 0, which shows the comparison sees it.
A capture that is incomplete exits 2 in either mode before anything is compared: each file needs one record a prompt, in
order from prompt 0, with at least one new token and exactly one 64-hex logit hash a token, and both files the same
prompts and step counts. A broken capture is no planted fault.
`python3 -m pytest tools/looped_serial` checks the comparator on saved captures.

`PROMPTS.txt` holds token ids, one comma-separated line a prompt. `prompts.json` is the 16 prompts' text and
`prompts-token-ids.txt` their ids from the base model's tokenizer.
