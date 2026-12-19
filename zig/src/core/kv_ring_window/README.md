# Sink and sliding-window KV metadata

`root.zig` exports a backend-neutral manager. It owns metadata only; a caller
owns the KV bytes and serializes operations on a manager. Nothing registers a
serving path or changes a serving default.

`init` allocates two fixed arrays, with `(sink_blocks + window_blocks)` slots
per sequence. Both arrays are released on allocation failure or `deinit`.
Every other operation uses those arrays and fixed stack values. Sequence IDs
are arbitrary `u64` values. A globally increasing, checked generation rejects
old handles after sequence reclamation. IDs, generations and physical offsets
do not enter content hashes; logical reuse is independent of insertion order.

For logical block `b`, the sequence-local physical slot is:

```
b                                      when b < sink_blocks
sink_blocks + (b - sink_blocks) % window_blocks   otherwise
```

Each occupied slot records the exact logical index, generation, token count,
content digest, previous chain digest and current chain digest. A wrapped
logical index is rejected before accessing its old physical slot. Inactive
slots have zero metadata. `verifyInvariants` checks placement, coverage,
generation, token counts, zero metadata, hash links and the sequence tip.

## Digests and prefix reuse

`appendBlocks(handle, content_digests)` accepts whole-block content digests.
The caller must hash the exact canonical token/content representation used
to produce its KV. The manager cannot authenticate external KV bytes.

`genesisDigest(config)` hashes a versioned domain tag, the 32-byte weight
revision, the little-endian `u32` KV format and `u32` block token count.
`chainDigest(config, index, previous, content)` hashes a different versioned
domain tag, the same identity, a little-endian `u64` logical block index,
the previous digest and the content digest. Both domain tags end in NUL.
Geometry and sequence identity do not affect the chain.

`planPrefixResume` accepts block-aligned candidate tokens and exactly one
content digest per candidate block. It recomputes the requested chain from
genesis, including blocks whose KV has been evicted.
Wrong identity returns zero reuse. Invalid alignment, range or digest count
returns an error. All required sinks and resident trailing window blocks
are compared before any reusable physical spans are returned. Spans include
the sinks and up to two ring segments, in logical order.

Without a hole, a non-sink divergence returns the matching prefix. After
eviction, a candidate needing missing context or a trailing chain mismatch
returns `evicted_gap_hit` at the sink boundary. A sink mismatch returns zero.
Chain links detect divergence in evicted history even when trailing block
contents match. A full matching prefix may reuse its sinks and resident tail
without reading the missing middle.

`attend_from_token` optionally asks for additional earlier context. It cannot
narrow the configured window. Any explicitly requested interval intersecting
an evicted non-sink hole returns `error.EvictedWindowHole`. Inferred missing
context instead returns the safe fallback decision above.

Plans describe the present state and must be consumed before any mutation of
the sequence. A plan does not pin slots against concurrent append or rollback.
The caller must roll back to the returned fallback before recomputing from it.

## Rollback and lifetime

`rollbackToToken` supports individual token positions. Evicted non-sink
positions are rejected, with explicit exceptions for zero and the sink
boundary. A rollback within the resident tail preserves the eviction floor;
a rollback into the pinned prefix resets the floor to `sink_blocks`.
All removed slot metadata is cleared.

A partial final block retains its exact token count and parent chain, but
its content and chain digests are cleared and it cannot be reused by the
block-aligned planner. The first subsequent append digest completes that
block; the caller must preserve its retained token/KV prefix and supply the
whole completed block's content digest. Further digests append new blocks.
Empty append leaves a partial block unchanged.

`StepReceipt` reports resulting token/block coverage, overwritten ring blocks
and reclaimed slots. `total_appended_blocks` counts supplied full-block
digests, including completion of a partial block. `total_wrapped_evictions`
counts overwritten occupied ring blocks. Successful rollback calls increment
`total_rollbacks`; only complete prefix hits increment `total_resume_hits`.
Gap fallback decisions increment `total_evicted_gap_fallbacks`. Sequence
eviction clears its metadata without resetting any lifetime counter.
All counters and generations use checked arithmetic before changing state.

Run the dedicated `test-kv-ring-window-host` target in Debug and ReleaseSafe.
The host tests qualify metadata behavior, not a model or device integration.
