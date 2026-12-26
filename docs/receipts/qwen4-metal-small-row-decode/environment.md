# Metal small-row switches

| Name | Meaning |
| --- | --- |
| `TF_WO_SPLIT` | Metal weight-only projection: exactly `0` or `1`; unset or `0` is off; blank, whitespace and invalid text are refused by name. `1` selects the exact split kernel for aligned bf16/mlx4/mlx8 group-64 projections with 1–8 rows and supported positive dimensions. It preserves the production lane FMA, XOR reduction and group order. Unsupported shapes keep the existing production/fast fallback. The switch is shared by Metal families; checkpoint performance requires separate device qualification |
| `TF_QWEN4_EXPERT_BLOCKS` | See [environment.md](../../environment.md). These runs are on an M5 Max; the switch is now refused before M5 |
