//! Pool.takeState: a running stream's state pages (kv_pieces), kept apart so kv_pool.zig stays within 600 lines.
const kv = @import("kv_pool.zig");
const Pool = kv.Pool;
const Lease = kv.Lease;
const pieces = @import("kv_pieces.zig");

/// `n` pages from `l`'s promise for its state, held until `finish`: the highest free ids: KV pages stay together.
pub fn takeState(p: *Pool, l: *Lease, n: usize) error{ PastReservation, OutOfMemory }!void {
    p.enter();
    defer p.leave();
    if (l.promised < n) return error.PastReservation;
    try l.state.ensureUnusedCapacity(p.gpa, n);
    const c = l.owner;
    const stack = p.free[c * p.cap ..][0..p.cfree[c]];
    const cut = pieces.nthHighest(stack, n);
    var kept: usize = 0;
    for (stack) |id| if (id >= cut) {
        p.ownership(id, 1, 1); // held as a lease holds its pages: never the store's to reclaim
        l.state.appendAssumeCapacity(id);
    } else {
        stack[kept] = id;
        kept += 1;
    };
    p.cfree[c] = kept;
    p.nfree -= n;
    l.promised -= n;
    p.promised -= n;
    p.cpromised[c] -= n;
}
