# Workspace suffix drafts

This isolated core module stores token IDs from one workspace and one exact tokenizer revision.
It has no filesystem, network, model, weight, sampler or serving imports. The only build integration
is the dedicated `test-workspace-draft-host` step and its Linux host CI entry.

## Ownership and identity

Import `workspace_draft.zig`. `Identity` holds two exact 32-byte digests: the workspace identifier
and the SHA-256 identity of the immutable tokenizer revision and assets. Callers supply these keys
and tokenize inputs themselves. `Index.append` checks both keys before mutation; `Gate.propose`
checks its identity against the index. Each append is a separate repository-file or accepted-turn
span. No match or proposal crosses a span boundary. Speculative, unverified turns must not be ingested.

`Index.init` allocates exactly one fixed token-cell array and one fixed bucket array. Its checked
`Config.memoryRequired()` includes both arrays and the index value. `memory_budget` bounds these
owned bytes, excluding allocator overhead, fixed gate metadata, and caller-owned input/output buffers.
Capacities and bucket counts must be positive, and bucket count cannot exceed token capacity.
Hot append, proposal, verification and encoding allocate nothing. All state has one owner; serialize
access and treat fields as opaque. `deinit` releases the two arrays, including after failed restoration.

## Proposals and target verification

`Index.propose(context_tail, max_draft_len, out_buf)` returns borrowed candidate IDs and the exact
suffix-match length. It ranks candidates by longest exact suffix, then newest absolute position.
It searches at most the fixed token capacity, verifies hash collisions by token equality, and checks
full absolute generation stamps for bucket heads, links and neighboring cells. Overwritten positions
cannot resolve to a newer generation. Counter exhaustion returns an error before any insertion;
`reset(identity)` clears all stamps and buckets before starting generation zero again.

Output is limited by `max_draft_len` and the remaining live tokens in the same span. An undersized
output slice is an error. Empty context, zero requested length or no continuation returns no proposal.
Candidate buffers must not overlap index storage. A context slice may be reused as output after the
search finishes. A suffix index is a proposal source; its IDs alone are never accepted output.

`Gate.init(identity, max_draft_len)` starts at the configured maximum. `Gate.propose` applies its current
limit and skips calls during cooldown. `Gate.verify(draft, target, accepted_out)` compares IDs with
caller-supplied target-verifier rows and returns only their equal prefix, stopping at the first mismatch.
Target rows must use the unchanged serial verifier at the same token positions and settings; this
module neither computes those rows nor bypasses the engine's verification contract. Short target
coverage cannot accept an uncovered draft token. Output may overlap either verifier input buffer.
Continue ordinary target decoding at the first uncovered or rejected position.

The gate remembers eight full-accept outcomes. Rejection halves the current limit, bounded by the
accepted-prefix length plus one and a one-token floor. Three consecutive rejections pause one proposal
call; further failures increase the pause to two, four, then eight calls. The next successful complete
verification immediately restores the maximum length. Invalid calls leave feedback and output unchanged.
`Gate.reset(identity)` clears feedback and restores its configured maximum.

## Persistence

`snapshot.encode(index, gate, bytes)` writes deterministic TFQ version-one bytes into caller storage.
`snapshot.decode(allocator, identity, config, bytes)` returns a separately owned index and gate only
after validating the whole payload. Publish the returned value only on success; failure leaves an
existing cache untouched. The caller owns file persistence, workspace access policy and atomic replacement.
A SHA-256 checksum detects corruption; it is not an authenticity or authorization mechanism.

All integers are little-endian. The 104-byte header contains `TFQ`, version byte 1, workspace digest,
tokenizer digest, token capacity, bucket count, next absolute position, maximum draft length, current
limit, rejection streak, cooldown, recent outcome bits and outcome count. Capacities and position are
64-bit, draft limits are 32-bit and the last four fields are 8-bit. Each retained chronological token
uses a 12-byte record: 32-bit token ID and 64-bit span-start position. A final 32-byte SHA-256 covers
the entire preceding payload. Total size is `136 + 12 * retained_token_count`.

Decoding checks exact length, checked size arithmetic, version, checksum, both identity keys, configured
capacities, reachable feedback bounds and span chronology before allocating. It reconstructs buckets
from live records, preserving absolute generations and deterministic proposal order. Trailing bytes,
truncation, incompatible keys/configuration and malformed fields are refused. Reset then encode yields
the same bytes as a new empty cache with the same configuration and identity.

## Checks

`zig build test-workspace-draft-host -Dfixed-cpu -j2` runs Debug by default; pass
`-Doptimize=ReleaseSafe` for the checked optimized run. The tests exercise deterministic longest matches,
collisions, span boundaries, repeated ring reuse, tokenizer/workspace isolation, budgets and overflow,
verifier prefix equality, pause/recovery, deterministic persistence, malformed inputs, allocation-free
hot paths and every construction/restoration allocation failure. A separate flat eviction model checks
9,000 generated suffix queries, and all 256 eight-outcome histories survive persistence.
