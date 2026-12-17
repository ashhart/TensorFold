# Cold-start host contracts

This isolated module has no serving imports or runtime registration. It does not
perform disk reads, pin memory, issue GPU commands, or promise a measured speedup.
The platform adapter supplies mount descriptions and measured samples; an executor
can consume the resulting plan and pool ownership contract later.

`storage_probe.zig` accepts absolute normalized slash paths, including paths
normalized by a Windows adapter. The longest mount component prefix wins. Duplicate
mounts, dot components, invalid sizes, overflowing extents and invalid timings are
refused. Elapsed and seek timings must be finite and strictly positive. Bandwidth
uses decimal MB/s. Slow means strictly below 100 MB/s or strictly
above 5 ms seek latency by default. Filesystem and device hints take precedence over
profile inference. A RAM or NVMe placement recommendation requires the entire
requested extent to fit the supplied available capacity. Warnings and modes are
recommendations; the adapter must check filesystem direct-I/O support.

`weight_pool.zig` exposes `streaming` from `shard_plan.zig`. Shards have nonzero
sizes and expected SHA-256 digests. Plans use one reusable aligned buffer per
worker, at most 32 workers, and deterministic round-robin assignments. A worker
executes its assigned chunks serially. The memory ceiling bounds those buffers;
metadata and executor overhead require separate admission. Chunk offsets and
buffer sizes are aligned. A partial final chunk explicitly requires a buffered
read of exactly `length` bytes, never a padded read beyond EOF. The executor must
allocate buffers with the requested alignment and honor the direct-I/O flag.

`Plan.validate` checks exact ordered coverage and assignments. `content_identity`
commits to ordered shard lengths and expected content hashes, independent of worker
count. It is a manifest identity until actual bytes have passed `ShardReceipt`.
Each receipt consumes actual bytes in shard-offset order, excludes padding and
refuses incomplete, reordered, overlapping or altered data. Parallel completions
must be ordered by the executor before receipt updates.

`Pool` is single-owner and requires external synchronization across threads. Model
and revision identities are exact 32-byte SHA values. Install starts one active
lease; wake returns the original host slice or GPU handle and adds a lease. Sleep
releases one lease; the last sleep retains the same pinned storage. Only sleeping
entries can be evicted, least recently used first, within independent host and GPU
budgets. Active entries always remain protected. Replacing an identity requires
explicit eviction or prior budget eviction. Old revisions cannot wake new weights.

The adapter pins storage before successful install and keeps borrowed bytes valid
until the release hook runs on eviction or teardown. Failed install leaves pin
ownership with the caller. Host ranges and GPU handles cannot alias resident
entries. Accounting charges each resident buffer once, regardless of lease count.
The pool allocates metadata only and performs no weight copies. Admission and
allocation failures leave resident states unchanged. Release hooks cannot fail or
reenter. Finish all leases before teardown. Evicted metadata stays available for
state inspection until teardown or reinstall; callers must bound model cardinality.
Clock overflow refuses state changes; telemetry counters saturate.

Run `zig build -Dfixed-cpu -j2 test-cold-start-host --summary all`. The target
defaults to Debug and honors `-Doptimize=ReleaseSafe`. Host tests validate contracts
with synthetic bytes and opaque GPU handles. They do not qualify hardware I/O,
device pinning, checkpoint serving, or cold-start latency.
