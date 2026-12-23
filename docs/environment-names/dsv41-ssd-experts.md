# DeepSeek-V4.1 SSD routed-expert residency (reserved)

These settings are reserved for the follow-up runtime SSD residency slice (#11213). At this slice, `tf-dsv41-ssd-pack` and `SsdConfig` validate them, and no serving loader or scheduler reads them yet; setting them does not activate serving SSD residency until the runtime slice lands.

`TF_DSV41_SSD_EXPERTS_GIB` reserves the opt-in unified-memory expert cache budget in GiB for DeepSeek-V4.1 routed experts backed by `zig/src/core/espa_expert_stream/`. Unset or `0` keeps the default resident path unchanged. Negative or non-finite values are refused.

`TF_DSV41_SSD_EXPERTS_DIR` reserves the directory path holding the rank's 4 KiB-aligned routed-expert pack (`experts-r<R>of<W>.bin` and `experts-r<R>of<W>.manifest.json`, built by `tf-dsv41-ssd-pack`). When `TF_DSV41_SSD_EXPERTS_GIB` is positive and `TF_DSV41_SSD_EXPERTS_DIR` is unset, `SsdConfig.resolve` falls back cleanly to the resident path.

See the [inventory](../environment-names.md).

## Variables

| Name | Scope | Tags |
| --- | --- | --- |
| `TF_DSV41_SSD_EXPERTS_DIR` | tool, test | loads |
| `TF_DSV41_SSD_EXPERTS_GIB` | tool, test | other |
