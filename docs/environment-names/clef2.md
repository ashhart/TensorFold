# Clef-2 environment names

Opt-in switches of the Clef-2 fast tier and its multi-rank split. See the
[receipts](../receipts/clef2-gb10/README.md) for behavior and checks, and the [inventory](../environment-names.md)
for scopes and auditing.

On Metal, `TF_CLEF_METAL_GB10=1` selects [GB10 replay arithmetic](../clef2/metal.md) and can change decisions.
The default uses ordered FP32 accumulation.

## Variables

| Name | Scope | Tags |
| --- | --- | --- |
| `TF_CLEF_FAST_ATTENTION` | release, tool, test | other, logs |
| `TF_CLEF_FAST_DELTA` | release, tool, test | other, logs |
| `TF_CLEF_FAST_EXPERTS` | release, tool, test | other, logs |
| `TF_CLEF_FAST_MIX` | release, tool, test | other, logs |
| `TF_CLEF_FAST_TOKEN_SPLIT` | release, tool, test | other, logs |
| `TF_CLEF_METAL_GB10` | release, tool, test | other |
