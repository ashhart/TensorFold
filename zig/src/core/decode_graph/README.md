# Compiled decode graph host contract

`root.zig` exports a standalone contract for CUDA Graph and Metal ICB adapters.
It performs no capture, driver calls, kernel arithmetic, or serving integration.
The adapter records the entire step, including norms, positions, attention, KV,
model layers, logits, and sampling, in its original eager arithmetic order.

Create a `Key` for the exact batch and sparse active-slot mask. Include every
captured buffer binding, its address, allocation extent, and nonzero generation.
Increment generations on allocation reuse, address changes, or KV table changes.
The execution signature identifies the model and weight revision, full operator
sequence, dimensions not otherwise represented in the key, routing algorithm,
sampling settings, arithmetic precision, kernels, and patch ABI. Its identity
must change when any of those change. A digest only filters candidates; the pool
always compares the complete key before returning a replay lease. Binding order
is significant. The bounded binding list must cover all captured resources;
unrepresentable captures must take the eager path.

Build a `Plan` with one descriptor for each of the five scalar fields of every
active slot. Descriptors identify device parameter storage rather than host
addresses; an adapter can upload the resulting values or update graph scalar
parameters as appropriate to its capture ABI. Scalar patches use unsigned 32-bit
or 64-bit values without narrowing. Device addresses, extents, alignment, aliases,
duplicate fields, missing fields, output capacity, sequence bounds, KV row bounds,
and speculative row spans are checked before any patches are published. Positions
and KV offsets are row indices; sequence length includes the current token.
The draft horizon represents `k + 1` target rows, with one row for `k = 0`.
RNG counters identify the first row; adapters preserve the eager sampler's exact
seed/counter convention for all rows. The RNG limit includes the counter after
commit, and 32-bit fields must hold the entire row span. Descriptor order is the
patch order.

`Pool.init` allocates a fixed number of cache entries, flight records, and deferred
destruction records. Successful `install` transfers ownership of a nonzero,
unique executable handle. Failed installation leaves ownership with the caller.
The adapter retains ownership until capture and initial eager/captured proof runs
have completed on the device. Only then install the executable and qualify it
with those saved results; unqualified entries must never execute on the device.
Each installation resets qualification, including replacements for identical keys.
First-capture warmup returns an eager decision. Compare eager and captured steps
from identical input state, and supply all logits, KV, token, RNG, position, and recurrent-state
bytes to `qualify`. Empty required proof or any mismatch disables replay. The
adapter is responsible for complete observable coverage; a partial byte sample
is insufficient. Host tests establish only this contract and synthetic parity.

Serialize access to each pool and keep its address stable while leases exist.
Each pool uses one ordered device timeline with a nonzero identity. A cache hit
returns a generation lease and caller-owned patch storage. Each initialization
assigns a process-wide monotonic incarnation that cannot be reused, including
after reinitialization at the same address. Leases and fences carry this identity;
stale lifetimes fail with `StalePoolIncarnation` before releasing any references.
`Pool.makeFence(value)` stamps the current incarnation and timeline. Retain that exact
token for submission and its completion notification; do not construct a new
token from the pool when a delayed callback arrives. Consume or copy patch
storage before reusing it. Enqueue patches and replay in timeline order, keeping
device parameter storage stable until its commands finish. An adapter that must
mutate an executable or ICB in place waits for its previous use to complete.
`submit` registers a strictly increasing fence before enqueue. `cancel` releases
only an unsubmitted lease. Invalidation, eviction, or closure prevents submission
of an acquired lease that has not yet been submitted; cancel that lease instead.
After submission, only verified backend completion
reported through `complete` releases it. Reusing fence values is rejected, and
late completion notifications cannot release later submissions. Failed enqueue
requires the adapter to establish completion/no outstanding device references
before reporting completion.

Cache pressure evicts the least recently replayed or installed entry. Equal
recencies resolve to the lowest cache index. Eviction or invalidation immediately
removes the key from lookup. Pinned executables move to the bounded deferred queue;
the last completed or canceled lease triggers destruction. The deferred capacity
equals the flight capacity, so every pinned retired executable has storage.
An invalidation failure retains ownership and references. `close` refuses new
work and retires all entries while existing leases drain. `deinit` returns
`InFlight` without freeing anything until all leases are resolved. Generation
and pool-incarnation exhaustion fail closed instead of wrapping.

Warmup, missing keys, invalid patches, capacity pressure, rollback, and closure
produce explicit eager decisions. On partial acceptance or rejection, the adapter
restores all rejected KV, recurrent, drafter, token, position, and RNG state before eager
fallback. This contract never changes arithmetic or silently accepts a draft.
No host allocation occurs in hit, patch, pin, submit, completion, cancellation,
or invalidation paths. Fixed bounds and validation still perform host work;
actual device launch overhead and bit equality need backend and model receipts.

Run `zig build -Dfixed-cpu -Doptimize=Debug test-decode-graph-host` and repeat with
`-Doptimize=ReleaseSafe`. The standalone module requires no GPU SDK or device.
