# Drafter rotary tables

`TF_DRAFT_ROPE_EXACT=1` opts CUDA and Metal drafters into host FP64 phase products and trigonometric range reduction. It defaults to `0`. HIP is outside this mode. The flag can change draft proposals. Gemma, DeepSeek, Flash Next and Llama also share some rotary tables with their target paths; those shared tables change only when this flag is enabled. Keep the setting fixed for the lifetime of a loaded model. Qwen and Inkling forced-path sweeps still require identical verified output tokens; changed proposal words do not establish a final-token difference.

Tables use the absolute integer position, not the KV ring slot. The host widens stored FP32 spectra when a model defines its spectrum that way, including YaRN, and computes the position product and trig in FP64. Plain theta builders can compute their spectrum in FP64. The final cosine and sine are stored as FP32. Existing BF16 rounding, YaRN gain and rotation order remain at their original points.

| Consumers | Exact-mode table route |
| --- | --- |
| Qwen4 DFlash2, CUDA and Metal | Shared host builder, existing table layout |
| Inkling DFlash2 and DSpark, CUDA | Resident tables carried in launch arguments |
| Inkling flat, Small and EXL3, Metal | Resident buffers; EXL3 DFlash uses its general path |
| Ricursive CUDA, TP2 and Metal | Resident tables; CUDA inverse-frequency and explicit-pointer routes |
| MiniMax CUDA DSpark and Metal DFlash2/DSpark | Resident tables matching the configured rotary width |
| Qwen CUDA DFlash, DSpine and MTP | Eager, framed and graph launches share the same table |
| Qwen Metal native MTP and SenseNova MTP | Host tables through the general attention preparation path |
| Gemma CUDA DFlash/MTP and Metal DFlash/MTP | Dedicated draft or shared model tables |
| GLM CUDA DFlash/MTP and Metal DFlash | Resident tables; Metal DFlash uses general preparation |
| DeepSeek CUDA/Metal DSpark and MTP | Shared tables; CUDA rebuilds captured table words from config |
| ERNIE CUDA DSpark and Kolibri Eagle3 | Tagged inverse-frequency buffers accepted by shared Q/K or MLA kernels |
| Muse CUDA DFlash2 | Host-built split cosine/sine tables in the existing arena |
| Hy4 CUDA/Metal DFly2 | Per-spectrum tables, including multi-axis positions |
| Flash Next CUDA and Metal MTP | Shared attention table; replay source uses device address space |
| Llama Metal model drafters | Shared model table with the declared context limit |

The table costs four bytes per rotary lane per admitted absolute position, plus any frequency/header prefix. Some Metal drafters reserve their supported maximum range. This can add hundreds of MiB, and GLM sequence tables are owned per sequence. Allocation failures propagate. An exact Llama load requires a declared nonzero context limit. Rebuild GPU assets from the same source revision as the host: some CUDA launch layouts and Metal buffer bindings gain table arguments.

`zig build test-drafter-math-host` validates maintained CUDA catalogs and planted fast-math controls. CUDA fatbin construction checks source/include closure before adding compilation commands. Offline Metal compilation checks its source closure; runtime compilation refuses fast math for drafter/rotary sources. Unrelated projection-only fast-math controls remain valid.

Host tests cover long positions from 32K through 221K, independent range-reduced fixture words, buffer layout, disabled allocations, failure cleanup and source adaptation. `compile-draft-phase-metal-host` analyzes Metal constructors as an object without linking or running Metal. These checks do not qualify GPU shaders, checkpoint outputs or performance. Those require device runs at the same source revision.
