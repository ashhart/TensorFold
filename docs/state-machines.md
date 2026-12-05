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
