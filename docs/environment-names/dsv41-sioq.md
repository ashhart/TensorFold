# DeepSeek-V4.1 SiOQ v0.9.8 and DynaMoE environment names

Registry rows for DeepSeek-V4.1 SiOQ `v0.9.8` cold CPT/POP25/PRQ experts, DynaMoE hot MXFP4 caching,
E8M0 LUT scale compression, and `SIQKV002` cross-backend KV transfer. See
[environment validation](../environment.md) and the [inventory](../environment-names.md) for scopes.

## Variables

| Name | Scope | Tags |
| --- | --- | --- |
| `TF_DSV41_CPT_NAX` | tool, test | other |
| `TF_DSV41_CPT_NAX_BF64` | tool, test | other |
| `TF_DSV41_CPT_NAX_I8` | tool, test | other |
| `TF_DSV41_CPT_S32` | tool, test | other |
| `TF_DSV41_CPT_SCALE_MULT` | tool, test | other |
| `TF_DSV41_DYNAMOE_ASYNC_TALLY` | test | other |
| `TF_DSV41_DYNAMOE_COMMIT` | tool, test | other |
| `TF_DSV41_DYNAMOE_DUMP_TALLY` | tool, test | logs |
| `TF_DSV41_DYNAMOE_ELIDE_PINNED_W2` | test | other |
| `TF_DSV41_DYNAMOE_FREEZE` | tool, test | other |
| `TF_DSV41_DYNAMOE_HOT_GIB` | tool, test | other |
| `TF_DSV41_DYNAMOE_HOT_SPLIT` | tool, test | other |
| `TF_DSV41_DYNAMOE_MAX_PROM` | tool, test | other |
| `TF_DSV41_DYNAMOE_MODE` | tool, test | other |
| `TF_DSV41_DYNAMOE_PIN_PCT` | tool, test | other |
| `TF_DSV41_DYNAMOE_PREFILL_PROMOTE` | tool, test | other |
| `TF_DSV41_DYNAMOE_PREFILL_TALLY` | test | other |
| `TF_DSV41_DYNAMOE_STATS` | tool, test | logs |
| `TF_DSV41_DYNAMOE_WORKERS` | tool, test | other |
| `TF_DSV41_E8M0_LUT` | tool, test | other |
| `TF_DSV41_PROMPT_CHUNK` | tool, test | other |
| `TF_DSV41_W2_AMORT` | tool, test | other |
| `TF_DS_CPT_DOWN_DEC1` | tool, test | other |
| `TF_DS_CPT_FP8_CTA` | tool, test | other |
| `TF_DS_CPT_FP8_DEC` | tool, test | other |
| `TF_DS_CPT_PF_CTA` | tool, test | other |
| `TF_DS_HOT_CPASYNC` | tool, test | other |
| `TF_DS_HOT_PF_CPASYNC` | tool, test | other |
| `TF_DS_PROMPT_WINDOW_ROWS` | tool, test | other |
| `TF_SIOQ_KV_XFER` | tool, test | other |
