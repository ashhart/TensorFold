# GPU-resident decode bursts

A launch is one command buffer or graph chain that holds many encoded rounds. Each round reads a
512-byte control block shared by the GPU and the host, then runs or does nothing. A stop token, the
token budget, a full ring and a full cache each end the launch on the GPU. The host drains tokens
while the launch runs.

This directory holds the block, the token ring, the two control stages and the host's side of a
stream. It has no kernels, and no serving path uses it yet. The forward pass keeps its attention,
expert routing and arithmetic in the model family.

## One round

Encode these stages for every round, with the launch id as a constant.

1. The drafter writes a tree. Row 0 is `device.pending`, and a parent row comes before its children.
2. The gate runs `round.open`, which returns the number of rows to verify.
3. The forward pass runs those rows. Row `r` goes into the cache at `kv_rows + r`, through the page table.
4. The pick stage takes each row's argmax, or draws with `seed` at position `draw_at` plus the row's depth.
5. The verifier from `core/tree_round.zig` walks the tree. On Metal, `device.round` binds as its `Match`.
6. The commit runs `round.commit`. It publishes the kept tokens and advances every counter.
7. The cache stage moves the rows in `accept_mask` down, lowest first, until they are contiguous.
   The commit has already advanced `kv_rows`, so the round began at `kv_rows` minus the number of
   bits set in `accept_mask`.

If the gate returns zero, skip stages 3 to 7 of that round. Rounds encoded past a halt, or for an
earlier launch, always get zero, so encoding too many is safe. Skipping has to include stage 7:
`accept_mask` still holds the last round's rows, and moving them twice can corrupt the cache.

`round.zig` is the reference for stages 2 and 6. `sim.zig` runs stages 2 to 7 on a toy model.
`control_block.h` declares the block for Metal, CUDA and C. It names the `device` section `dev`,
because Metal reserves the word `device`.

## Who writes what

| Section | Writer | When |
| --- | --- | --- |
| `setup` | host | between launches |
| `device` | device | during a launch. `arm` resets `state` and `rounds` between launches |
| `host` | host | at any time |

Page-table entries also change only between launches. "Between launches" means after the backend has
reported the last launch complete. Its end record can arrive earlier, while other stores from its
last round are still in flight, and a late `state` store would undo the next `arm`.

## Ring records

A record is one `u32`. Bits 0 to 23 hold a token id or a phase, bit 24 marks an end record, and bits
25 to 31 hold the slot's lap modulo 128. Shader stores can reach the host in any order, so the
consumer trusts a slot only when its lap matches. It never reads `head` or `state` during a launch.

The gate keeps one slot free for the end record. A ring of `N` slots holds `N - 1` unread tokens.

## Halts

| Phase | Why the launch ended | What the host does |
| --- | --- | --- |
| `burst_done` | `burst_rounds` rounds ran | arm the next launch |
| `ring_full` | the host is `N - 1` tokens behind | drain, then arm |
| `kv_full` | every granted cache row is used | grant pages, then arm |
| `yielded` | other work wanted the GPU | arm when this stream's turn comes |
| `eos`, `length` | the reply is complete | finish |
| `cancelled` | the client left, or a stop string matched | trim the cache, then finish |
| `fault` | the pending row is nonfinite, or a stage broke its contract | fail the request |

A nonfinite row in a drafted round does not fault the stream, because serial decoding might never
have run that row. The commit drops the round, counts it in `retries`, and makes the next round
verify the pending row alone.

## Host loop

```zig
var stream = try decode_os.host.Stream.open(block, ring_words, options);
while (true) {
    const launch = stream.arm(kv_pages) catch |err| switch (err) {
        error.Cancelled => break, // the client left between launches
        else => return err,
    };
    submit(launch); // at least burst_rounds rounds
    while (!completed(launch)) send((try stream.drain(&buffer)).tokens);
    while (stream.end == null) {
        const got = try stream.drain(&buffer);
        if (got.tokens.len == 0 and got.end == null) break; // the launch died, and settle says so
        send(got.tokens);
    }
    const at = try stream.settle();
    if (!at.phase.resumable()) break;
}
```

`open` and `arm` refuse bad input with a named error. `settle` returns `EndNotDrained` when a launch
never halted and `BlockDisagrees` when the two sides counted differently.

## Limits

- Every launch costs one host round trip. A larger `burst_rounds` spreads that cost over more rounds,
  and a yield still ends the launch at its next gate.
- The host can drain during a launch only if the device's stores reach it before the launch completes.
  If they do not, the tokens are the same but arrive once per launch.
- Rounds are encoded ahead instead of looping inside one dispatch. On an M5 Ultra, a barrier inside a
  dispatch took 4.6 to 18 µs a phase, and a dependent dispatch took 4.01 µs. Commit `1fbd9ba7c3` has
  the measurement.
- The forward pass must run without the host. DeepSeek V4.1's SSD-backed experts read the routed ids
  back on the host in the middle of a pass, so they cannot run inside a launch.
- The block has no fields for grammar masks, penalties, thinking budgets, loop guards or logprobs.
  Requests that need them stay on the family's existing loop.
- A stream takes at most 32 stop ids, 2^24 token ids and 64 rows a round. The CUDA verifier holds 16
  rows, so a CUDA backend sets `window` to 16 or less.

## Nearby code

Paths are relative to `zig/src/`.

- `families/flashnext/engine_generate.zig` and `families/nemotron/gpu_round.zig` already queue Metal
  rounds ahead of the host. In both, the host finds the stop token when it reads a round back, so any
  round queued after that one is wasted. Nemotron also stops queueing near the length limit.
- On Metal, `core/tree_round_gpu.zig` already encodes the argmax of stage 4 and the tree match of
  stage 5. `core/tree_commit_gpu.zig` lists the kept rows that stage 7 moves. A Metal backend reuses
  them and adds the gate and the commit.
- `core/decode_graph/` decides when a captured CUDA graph or Metal indirect command buffer may be
  replayed. It has no rule for ending a stream.
- `cuda/decode_feedback/` feeds each token to the next step on the device. The host still launches
  every step, finds a stop one step late and rolls the extra step back. No family uses it.

## Tests

`zig build test-decode-os-host` needs no GPU.

- `layout_test.zig` compares `control_block.h`, as the C compiler lays it out, with the Zig structs,
  and refuses words in it that Metal reserves.
- `round_test.zig` covers ring laps, refusals, gate limits and faults.
- `states_test.zig` runs the gate, commit, drain, settle and arm through every schedule of a
  seven-token stream, with ring stores landing in any order.
- `burst_test.zig` decodes up to three streams over one shuffled page arena and compares their tokens,
  logit words, cache rows and counters with serial steps.
- `threads_test.zig` runs the host and the device on two threads.

These tests cover control flow. They assume a forward pass that gives a row the same bits in any
window, and each family has to show that on its own hardware.
