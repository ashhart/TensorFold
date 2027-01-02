#!/usr/bin/env bash
# Build the driver with the core sources in the current directory.
set -euo pipefail
test "$(zig version)" = 0.17.0
driver=$(dirname "$0")/load.zig
zig build-exe -mcpu=native -femit-bin="$1" -O ReleaseFast -lc --dep qwen \
  -Mroot="$driver" \
  --dep core --dep checkpoint_eos --dep rope_config \
  --dep qwen35_layers --dep qwen35_rules --dep config_fields --dep rope_freq \
  -Mqwen=zig/src/families/qwen27/gguf.zig \
  -Mcore=zig/qwen27_gguf_core.zig \
  -Mcheckpoint_eos=zig/src/core/tokenizer/eos.zig \
  -Mrope_config=zig/src/core/rope_config.zig \
  -Mqwen35_layers=zig/src/core/qwen35_layers.zig \
  -Mqwen35_rules=zig/src/core/qwen35_rules.zig \
  -Mconfig_fields=zig/src/core/config_fields.zig \
  -Mrope_freq=zig/src/core/rope_freq.zig
