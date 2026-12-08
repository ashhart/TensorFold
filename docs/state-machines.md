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

With `--embedding-rows`, the runner maps the checkpoint and validates its layout and token IDs before opening FastRPC. The mapping stays live while the runner borrows rows from both embedding tables.

| From | Event | Guard | To | Effect |
|---|---|---|---|---|
| Closed | Read checkpoint | GGUF, Gemma layout and IDs are valid | Mapped | Keep one read-only mapping |
| Closed | Input refused | Invalid checkpoint or IDs | Closed | Release any mapping and exit before device open |
| Mapped | Open | Device accepts | Open | Read rows in token order and use the existing synchronous calls above |
| Mapped | Open fails | Provider or device unavailable | Closed | Release the mapping |
| Open | Finish | Both tables pass their FP32 products with BF16-rounded scales | Closed | Emit both digests, close the device and release the mapping |
| Open | Read, call or comparison fails | Either table fails | Closed | Close the device and release the mapping |

A failed table cannot produce a successful two-table result. Each invocation starts with a new mapping and session. [Checkpoint row checks](../zig/tests/hexagon/checkpoint_rows.zig)

## Hexagon layer 0 RMS fixture

The `--rms` mode uses the same synchronous FastRPC session. Its two inputs are finite little-endian FP32 arrays. One or two rows each have 2,560 values and share one gain vector.

| From | Event | Guard | To | Effect |
|---|---|---|---|---|
| Closed | Read fixture | Shape, variant, repeat count and both inputs are valid | Prepared | Retain inputs until the call returns |
| Closed | Reject fixture | Invalid arguments or file | Closed | Exit before opening the device |
| Prepared | Open | Provider exports the requested method and device accepts | Open | Acquire one session |
| Open | Run | Variant is serial or grouped | Running | Run the requested number of repetitions |
| Running | Return | DSP finished or reported an error | Open | Keep the result only on success |
| Open | Close | Call and close succeeded | Closed | Replace the output file and report DSP cycles |
| Open | Close | Call or close failed | Closed | Exit without publishing the output |

An open failure leaves the runner closed. The runner publishes output only after a successful call and close. Each retry validates both files and opens a new session. [Fixture](../zig/tests/hexagon/rms_fixture.zig) · [Session owner](../zig/tests/hexagon/contract_main.zig) · [Kernel tests](../zig/tests/hexagon/test_rms_kernel.c)
