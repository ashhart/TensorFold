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
