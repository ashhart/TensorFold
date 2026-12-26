# Native diagnostic state machines

## Hexagon embedding-scale contract runner

This table covers one invocation of the test program. FastRPC owns the device session. Each kernel call is synchronous and uses fresh buffers. The kernel retains no state between calls.

| From | Event | Guard | To | Effect |
|---|---|---|---|---|
| Closed | Open | Device accepts the request | Open | Acquire one session handle |
| Closed | Open fails | Device returns an error | Closed | Exit before dispatch |
| Open | Run | Valid arguments | Running | Submit one kernel call |
| Open | Run refused | Invalid arguments | Open | Return an error before reading input |
| Running | Return | DSP completes or reports failure | Open | Accept output on success. Discard failed output |
| Open | Close | All calls returned | Closed | Release the handle once |

The runner calls close after a test failure as well as after success. It never dispatches before open, starts a second call while one is running, or uses a closed handle. A new invocation opens a new session. [Runner and gate checks](../zig/tests/hexagon/contract_main.zig)

The Gemma GGUF loader maps one explicit file or the original export file in a checkpoint directory.
The inspector closes it after checking the layout. With `--embedding-rows`, the runner validates the layout and token IDs before opening FastRPC.
The mapping stays live while the runner borrows rows from both embedding tables.

| From | Event | Guard | To | Effect |
|---|---|---|---|---|
| Closed | Read checkpoint | GGUF, Gemma layout and IDs are valid | Mapped | Keep one read-only mapping |
| Closed | Input refused | Invalid checkpoint or IDs | Closed | Release any mapping and exit before device open |
| Mapped | Open | Device accepts | Open | Read rows in token order and use the existing synchronous calls above |
| Mapped | Open fails | Provider or device unavailable | Closed | Release the mapping |
| Open | Finish | Both tables pass their FP32 products with BF16-rounded scales | Closed | Emit both digests, close the device and release the mapping |
| Open | Read, call or comparison fails | Either table fails | Closed | Close the device and release the mapping |

A failed table cannot produce a successful two-table result. Each invocation starts with a new mapping and session.
[Checkpoint loader](../zig/src/families/gemma4/gguf_checkpoint.zig) · [Checkpoint row checks](../zig/tests/hexagon/checkpoint_rows.zig)

## Hexagon layer 0 operator fixtures

The `--rms`, `--qproj` and `--kvproj` modes use the same synchronous FastRPC session. Each accepts one or two rows of 2,560 finite little-endian FP32 values. RMS accepts one FP32 gain vector. Query projection accepts a 2,048-output Q4_0 matrix, and key or value projection accepts a 512-output Q4_0 matrix. All packed block scales must be finite. The `--qk-rope` mode validates one or two projected rows, either 8 query or 2 key heads of width 256, the gain, and the position range. It prepares the rotation coefficients before opening FastRPC.

| From | Event | Guard | To | Effect |
|---|---|---|---|---|
| Closed | Read fixture | Shape, variant, repeat count and both inputs are valid | Prepared | Retain inputs until the call returns |
| Closed | Reject fixture | Invalid arguments or file | Closed | Exit before opening the device |
| Prepared | Open | Provider exports the requested method and device accepts | Open | Acquire one session |
| Open | Run | Variant is serial or grouped | Running | Run the requested number of repetitions |
| Running | Return | DSP finished or reported an error | Open | Keep the result only on success |
| Open | Close | Call and close succeeded | Closed | Replace the output file and report DSP cycles |
| Open | Close | Call or close failed | Closed | Exit without publishing the output |

An open failure leaves the runner closed. The runner publishes output only after a successful call and close. A non-finite projection or Q/K rotation result also leaves any existing output file in place. Each retry validates both files and opens a new session. [RMS fixture](../zig/tests/hexagon/rms_fixture.zig) · [Projection fixtures](../zig/tests/hexagon/qproj_fixture.zig) · [Q/K rotation fixture](../zig/tests/hexagon/qk_rope_fixture.zig) · [Session owner](../zig/tests/hexagon/contract_main.zig)

### Hexagon Gemma layer 0 cache fixture

`--kv-cache` takes three token-major rows of rotated keys and projected values. It uses the same session and output publication rules as the other fixtures. One synchronous DSP call owns a fresh three-slot BF16 cache in `[head, slot, dimension]` order.

| From | Event | Guard | To | Effect |
|---|---|---|---|---|
| Empty | Prefill | First two input rows | Prefilled | Normalize values per head without a learned gain. Write positions 0 and 1 and read the prefix |
| Prefilled | Forced decode | Third input row | Complete | Normalize values and append position 2. Read all three positions |
| Complete | Return | Buffer guards intact | Released | Return both snapshots and the FP32 normalized values |
| Any | Call fails | Invalid request or DSP failure | Released | Discard output. A retry starts with an empty cache |

The call sequence fixes the two transitions. Decode before prefill, repeated appends and reuse of a previous call's cache are unavailable. The fixture covers consecutive slots and preserves both prefill positions on append. The serving cache owns sliding-window eviction separately. [Cache fixture](../zig/tests/hexagon/sdk/kv_cache.c) · [Host tests](../zig/tests/hexagon/test_kv_cache.c) · [Runner](../zig/tests/hexagon/kv_cache_fixture.zig)

### Hexagon Gemma layer 0 SwiGLU and attention fixtures

`--swiglu` takes one 10,240-word gate row and one 10,240-word up row. `--gqa-attn` takes one or two query rows and three cached key and value rows of two 256-wide heads. Both use the session and publication rules above, and both reject an argument before opening FastRPC.

| From | Event | Guard | To | Effect |
|---|---|---|---|---|
| Closed | Read fixture | Variant, repeats and the input lengths are valid | Prepared | Retain gate, up, query, key and value until the call returns |
| Prepared | Run | Variant is serial or grouped | Running | Run the requested number of repetitions over one guarded call |
| Running | Return | DSP finished and its buffers kept their guards | Open | Keep the result only on success |
| Running | Planted fault | One output bit differs from the reference | Refused | A planted one-bit control must fail the comparison |

A non-finite result and a refused comparison both leave any existing output file in place. [SwiGLU fixture](../zig/tests/hexagon/swiglu_fixture.zig) · [Attention fixture](../zig/tests/hexagon/gqa_attn_fixture.zig) · [Provider](../zig/tests/hexagon/sdk/block_ops.c) · [SwiGLU tests](../zig/tests/hexagon/test_swiglu_kernel.c) · [Attention tests](../zig/tests/hexagon/test_gqa_attn_kernel.c)
