# DeepSeek-V4.1 position-based routing guard

`TF_DS_NON_BOS_GUARD` accepts only `0` (off, the default) or `1` (enabled).
Unset and empty values are off. Every other nonempty value is refused at startup.
Enabled engines require exactly 40 backbone layers and 384 routed experts, the
DeepSeek-V4.1-Flash-1214 geometry. Other checkpoints are refused by name.

At positions greater than zero, the text routing bias is copied with the 22
BOS-spine expert entries set to `-10000.0`. Absolute position zero keeps the
checkpoint bias, including on resumed prompts and batched decode. Draft blocks
and image routing bias remain unchanged. CUDA requires the optional
`dsv41_router_guard.fatbin`; older image directories fail closed when enabled.
Metal uses the existing route kernel over spans with the same bias selection;
affected layers use separate gate, route and planning launches when enabled.

This opt-in changes routing and may change generated tokens. Host checks do not
establish checkpoint quality or performance; device/model qualification remains
required for CUDA and Metal. See the [inventory](../environment-names.md).

## Variables

| Name | Scope | Tags |
| --- | --- | --- |
| `TF_DS_NON_BOS_GUARD` | tool, test | other |
