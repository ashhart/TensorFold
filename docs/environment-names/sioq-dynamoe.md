# SiOQ-DynaMoE environment names

Strict default-off registry rows for the host-only SiOQ-DynaMoE primitives (`SIQPROF2`, dual-clock Soft-LRU eviction,
and optional `SIQKVMN1` KV channel-mean centering). See [environment validation](../environment.md) and the
[inventory](../environment-names.md) for scopes and auditing.

## Variables

| Name | Scope | Tags |
| --- | --- | --- |
| `TF_SIOQ_DYNAMOE_COMMIT` | release, tool, test | other |
| `TF_SIOQ_DYNAMOE_FREEZE` | release, tool, test | other |
| `TF_SIOQ_DYNAMOE_HOT_GIB` | release, tool, test | other |
| `TF_SIOQ_DYNAMOE_HOT_SPLIT` | release, tool, test | other |
| `TF_SIOQ_DYNAMOE_LANE_LEASE` | release, tool, test | other |
| `TF_SIOQ_DYNAMOE_LEASE_HORIZON` | release, tool, test | other |
| `TF_SIOQ_DYNAMOE_LRU_SEC` | release, tool, test | other |
| `TF_SIOQ_DYNAMOE_LRU_STEPS` | release, tool, test | other |
| `TF_SIOQ_DYNAMOE_MODE` | release, tool, test | other |
| `TF_SIOQ_DYNAMOE_PIN_PCT` | release, tool, test | other |
| `TF_SIOQ_DYNAMOE_PROFILE` | release, tool, test | loads |
| `TF_SIOQ_DYNAMOE_SLOTS` | release, tool, test | other |
| `TF_SIOQ_DYNAMOE_STAGING` | release, tool, test | other |
| `TF_SIOQ_DYNAMOE_STALE_SEC` | release, tool, test | other |
| `TF_SIOQ_DYNAMOE_STALE_STEPS` | release, tool, test | other |
| `TF_SIOQ_DYNAMOE_STATS` | release, tool, test | logs |
| `TF_SIOQ_DYNAMOE_STEP_CLOCK_ONLY` | release, tool, test | other |
| `TF_SIOQ_KV_MEAN` | release, tool, test | other |
