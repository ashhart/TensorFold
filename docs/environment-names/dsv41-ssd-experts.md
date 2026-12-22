# DeepSeek-V4.1 SSD routed-expert residency

`TF_DSV41_SSD_EXPERTS_GIB` sets the opt-in unified-memory expert cache budget in GiB for DeepSeek-V4.1 routed experts backed by `zig/src/core/espa_expert_stream/`. Unset or `0` keeps the default resident path unchanged. Negative or non-finite values are refused at startup.

`TF_DSV41_SSD_EXPERTS_DIR` names the directory holding the rank's 4 KiB-aligned routed-expert pack (`experts-r<R>of<W>.bin` and `experts-r<R>of<W>.manifest.json`, built by `tf-dsv41-ssd-pack`). When `TF_DSV41_SSD_EXPERTS_GIB` is positive and `TF_DSV41_SSD_EXPERTS_DIR` is unset, resolution falls back cleanly to the resident path without modifying weights.

See the [inventory](../environment-names.md).

## Variables

| Name | Scope | Tags |
| --- | --- | --- |
| `TF_DSV41_SSD_EXPERTS_DIR` | tool, test | loads |
| `TF_DSV41_SSD_EXPERTS_GIB` | tool, test | other |
