# Memory pressure governor

Build the native server with `zig build native -Dmem-governor-budget=BYTES` to enable the governor.
The budget is a positive whole byte count for allocator-owned memory, including model weights, KV and pinned
storage.
The default is zero: serving hooks and added per-job/host fields compile away, with no new telemetry or
allocations.
This switch does not alter model precision, prompt bytes, cache identities or token selection.

The opt-in requires a lane backend with chunked prefill and an allocator memory source.
Priced engines project their family's KV cost before admission; paged engines retain their existing pool admission
because their reserved backing is already included in allocator telemetry.
A missing memory reading or missing admission model refuses new work rather than assuming free memory.
The configured limit is clamped to a smaller backend-reported limit. A reported limit of zero means no capacity:
an enabled governor reads it as full pressure and refuses new work. A default build never reads telemetry.
The budget must cover the entire allocator census; it is not an additional free-memory allowance.

The existing engine-thread pressure hook samples the four-stage governor and hysteresis.
At warning or higher it holds new cache keeps, sheds idle unborrowed snapshots through the actual cache owner,
and re-reads allocator counts after each synchronous drop/trim.
Metadata removal alone never reduces the measured bytes: backend spare storage and outstanding peer drops
remain charged until the allocator reports their release.
Protected, borrowed and spill-pinned snapshots retain the cache's existing ownership rules.
Scoped handover stores use the same pressure policy.

At shed or critical pressure the lane admission gate holds queued jobs and new submissions return the existing
`MemoryPressure` error. HTTP handlers already translate that error to 503 with `Retry-After`.
Projected admission also runs before allocating the request's lane job and again before taking it from the queue.
The queue check also charges every admitted job's outstanding KV lease, so jobs admitted before any allocation
cannot jointly exceed the budget. The lease is promised under the same lock, before any backend call.
Folded-memory prompt growth rechecks the extra lease bytes under that lock before allocating the effective
prompt. It retains the job's standing credit, counts other leases, and refuses an increase that exceeds the
governor ceiling even when the separate KV ledger has room. Refusal returns the snapshot and the original lease.
Allocator telemetry cannot attribute growth to one job, so a lease stays charged until the job ends.
A free standing stream's bytes were paid at load and are already in the census: they are not charged again.
Active decode streams keep their existing round and delivery path.

Prefill pauses occur between completed backend calls, before the next chunk allocates scratch.
The backend stream retains its committed KV, recurrent state and cursor; the governor does not cancel or reopen it.
Successful chunk returns publish a separate atomic committed cursor for load, status and progress events.
In-flight partial cursor updates and failed chunks do not publish committed progress.
When hysteresis recovers, the same backend stream takes its next chunk, without replaying committed rows.
While every prefill is held and no stream decodes, the engine waits up to 100 ms on its wake condition.
A queued GPU memory operation does not skip this wait when every lane is occupied; only an executable head
operation does. CPU-only head operations can still run between rounds, with arrival order preserved.
A cancel, submission or close wakes it at once, and each timeout samples pressure again.
Batch admission and the lone driver are bypassed only in the opt-in arm so they cannot bypass these chunk
boundaries.
Warm background passes, non-chunked backends and alternate round planners are refused in the opt-in arm.

## Reclamation API

The standalone governor ledger is also available to owners implementing detached scratch/page reclamation.
Reconciliation reserves snapshot receipts, pause receipts and all requested page-output capacity before it mutates
registries, state-machine counters or output lengths. An allocation failure leaves ownership and state unchanged.
Selected snapshots and prefill scratch remain in durable pending registry entries with their bytes still charged.
Discarding a report or encountering another allocation failure does not lose those IDs: the next successful
reconciliation returns all pending actions again.

The owner releases its backend allocation first, then calls `snapshots.acknowledge(id)` or
`prefills.get(id).?.acknowledge(allocator)`. Only acknowledgment removes the charged ownership record.
Acknowledgments are idempotent and pending snapshots cannot be borrowed; pending prefills cannot resume.
A chunk is checked against the prompt's remaining tokens before its scratch is allocated.
Retry-After offsets saturate before the configured clamp, across the full `u32` range.
Receipt byte totals and final pressure describe the planned effects, not confirmation of physical release.
Admission always measures the still-owned resources. Reports borrow no backend allocation and can be
discarded safely.
Direct `PrefillSession.preemptAndRollback` remains an immediate caller-owned rollback helper; external owners
should use the journaled reconciliation API and acknowledgments.

## Validation scope

Deterministic host tests cover failure injection, discarded reports, owner acknowledgments, real cache drops,
admission before allocation, queued holds, committed progress, recovery and uninterrupted decoding.
Host token/progress equality establishes the default/off and opt-in scheduler paths on the fake target.
GPU checkpoint memory fit, real device recovery and throughput require separate device/model receipts.
An allocator budget cannot guarantee immunity to arbitrary OS OOM, unreported allocations or another process.
