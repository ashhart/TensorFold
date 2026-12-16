//! Per-pool sink rows for padded verify rounds: a padding row writes its own pool's reserved sink, never a live slot.
const std = @import("std");

/// The sub-pools a verify round writes, each with a sink slot of its own.
pub const Kind = enum { full_kv, swa_kv, recurrent, drafter_kv };
pub const kinds = std.enums.values(Kind).len;

pub const Error = error{
    VerifySinkRoundTooWide,
    VerifySinkBadLane,
    VerifySinkRowPastSlot,
    VerifySinkSlotOutOfPool,
    VerifySinkSharedSlot,
    VerifySinkPaddingNotSink,
    VerifySinkRealOnSink,
    VerifySinkCrossLane,
    VerifySinkLiveMutated,
    VerifySinkCanaryRead,
    VerifySinkRowUnwritten,
    VerifySinkNonFinite,
    VerifySinkBadGeometry,
    VerifySinkPoolOrder,
    VerifySinkOverflow,
    VerifySinkBufferSize,
    VerifySinkMapShape,
    VerifySinkWrongOwner,
    VerifySinkWrongPosition,
    VerifySinkWrongRow,
    VerifySinkNotArmed,
};

/// `x + y`, or the named overflow refusal.
pub fn sum(comptime T: type, x: T, y: T) Error!T {
    return std.math.add(T, x, y) catch error.VerifySinkOverflow;
}

/// `x * y`, or the named overflow refusal.
pub fn product(comptime T: type, x: T, y: T) Error!T {
    return std.math.mul(T, x, y) catch error.VerifySinkOverflow;
}

/// A pool's slots: `live` leasable ones, then its sink at index `live`; a slot holds `rows` rows of `width` floats.
pub const Pool = struct {
    kind: Kind,
    live: u32,
    rows: u32,
    width: u32,
    page_rows: u32,
    window: u32 = 0, // SWA: positions a row attends; its ring holds them and the widest lane's rows

    /// Nonzero dimensions, one row and no window for a state, an SWA window short of its ring, extents that fit.
    pub fn validate(p: Pool) Error!void {
        if (p.live == 0 or p.rows == 0 or p.width == 0 or p.page_rows == 0) return error.VerifySinkBadGeometry;
        const shaped = switch (p.kind) {
            .recurrent => p.rows == 1 and p.window == 0,
            .swa_kv => p.window < p.rows,
            .full_kv, .drafter_kv => p.window == 0,
        };
        if (!shaped) return error.VerifySinkBadGeometry;
        _ = try p.floats();
        _ = try p.digests();
        _ = try p.liveRows();
    }
    /// The pool's reserved sink: the slot after its live ones, which no lease hands out.
    pub fn sink(p: Pool) u32 {
        return p.live;
    }
    /// The slots the pool allocates: its live slots and its sink.
    pub fn slots(p: Pool) Error!u32 {
        return sum(u32, p.live, 1);
    }
    pub fn slotFloats(p: Pool) Error!usize {
        return product(usize, p.rows, p.width);
    }
    pub fn floats(p: Pool) Error!usize {
        return product(usize, try p.slotFloats(), try p.slots());
    }
    pub fn pages(p: Pool) Error!u32 {
        return std.math.divCeil(u32, p.rows, p.page_rows) catch error.VerifySinkBadGeometry;
    }
    /// The page digests an audit keeps: one per page of each live slot.
    pub fn digests(p: Pool) Error!usize {
        return product(usize, p.live, try p.pages());
    }
    /// Rows across the live slots: the audit's committed-row mask has one bit each.
    pub fn liveRows(p: Pool) Error!usize {
        return product(usize, p.live, p.rows);
    }
    /// Row `r` of slot `s` counted across the pool's slots, sink included.
    pub fn index(p: Pool, s: u32, r: u32) Error!usize {
        if (s > p.sink() or r >= p.rows) return error.VerifySinkSlotOutOfPool;
        return sum(usize, try product(usize, s, p.rows), r);
    }
    /// The row position `pos` lands on: full and drafter KV keep every position, SWA its ring, a state its one row.
    pub fn row(p: Pool, pos: u32) Error!u32 {
        if (p.rows == 0) return error.VerifySinkBadGeometry;
        return switch (p.kind) {
            .full_kv, .drafter_kv => if (pos < p.rows) pos else error.VerifySinkRowPastSlot,
            .swa_kv => pos % p.rows,
            .recurrent => 0,
        };
    }
    /// Row `r` of slot `s` in the pool's buffer; the slot, row and buffer extent are checked before slicing.
    pub fn at(p: Pool, mem: []f32, s: u32, r: u32) Error![]f32 {
        const start = try product(usize, try p.index(s, r), p.width);
        const end = try sum(usize, start, p.width);
        if (end > mem.len) return error.VerifySinkBufferSize;
        return mem[start..end];
    }
};

/// One pool per kind, indexed by the kind.
pub const Pools = [kinds]Pool;

/// Every pool valid and at its kind's index: checked once before any lease, buffer, map or audit is made.
pub fn validate(pools: *const Pools) Error!void {
    for (pools, 0..) |p, k| {
        if (@backingInt(p.kind) != k) return error.VerifySinkPoolOrder;
        try p.validate();
    }
}

/// Each pool's buffer exactly as long as its slots.
pub fn checkMem(pools: *const Pools, mem: *const [kinds][]f32) Error!void {
    for (pools, mem) |p, buf| if (buf.len != try p.floats()) return error.VerifySinkBufferSize;
}

/// A pool's lease table: hands out live slots only, so the sink never belongs to a stream.
pub const Leases = struct {
    pool: Pool,
    held: std.DynamicBitSetUnmanaged,

    pub fn init(a: std.mem.Allocator, pool: Pool) !Leases {
        try pool.validate();
        return .{ .pool = pool, .held = try .initEmpty(a, pool.live) };
    }
    pub fn deinit(l: *Leases, a: std.mem.Allocator) void {
        l.held.deinit(a);
    }
    pub fn take(l: *Leases) error{VerifySinkPoolFull}!u32 {
        var free = l.held.iterator(.{ .kind = .unset });
        const s = free.next() orelse return error.VerifySinkPoolFull;
        l.held.set(s);
        return @intCast(s);
    }
    pub fn give(l: *Leases, s: u32) Error!void {
        if (s >= l.pool.live or !l.held.isSet(s)) return error.VerifySinkSlotOutOfPool;
        l.held.unset(s);
    }
};

/// A stream in a verify round: its slot in each pool (null: no state there), first position, real and reserved rows.
pub const Lane = struct {
    slots: [kinds]?u32,
    pos: u32,
    rows: u32,
    nodes: u32,
};

/// Where one round row writes in one pool: a slot and the row inside it.
pub const Target = struct { slot: u32, row: u32 };

/// The pool, slot and row an audit names when it refuses a round (a changed page names its first row).
pub const Finding = struct {
    pool: Kind = .full_kv,
    slot: u32 = 0,
    row: u32 = 0,

    pub fn describe(f: Finding, a: std.mem.Allocator, err: anyerror) ![]u8 {
        return std.fmt.allocPrint(a, "TF_VERIFY_SINK_AUDIT: {s} in pool {s} slot {d} row {d}", .{ @errorName(err), @tagName(f.pool), f.slot, f.row });
    }
};

/// A padded round's rows: `owner[r]` a real row's lane (null: padding), `pos[r]` its position, `to[k][r]` its target.
pub const Map = struct {
    bucket: u32,
    owner: []?u32,
    pos: []u32,
    to: [kinds][]Target,

    pub fn deinit(m: *Map, a: std.mem.Allocator) void {
        for (m.to) |t| a.free(t);
        a.free(m.owner);
        a.free(m.pos);
    }
};

/// The sink row the `pad`-th padding row writes: padding cycles through the sink's own rows.
fn sinkRow(p: Pool, pad: u32) Target {
    return .{ .slot = p.sink(), .row = pad % p.rows };
}

/// A lane's reservation: real rows first and at least one, positions that fit, each SWA ring wide enough.
fn laneShape(pools: *const Pools, l: Lane) Error!void {
    if (l.rows == 0 or l.rows > l.nodes) return error.VerifySinkBadLane;
    _ = try sum(u32, l.pos, l.nodes);
    for (pools) |p| if (p.kind == .swa_kv and try sum(u32, p.window, l.nodes) > p.rows) return error.VerifySinkRowPastSlot;
}

/// Lanes in order, each taking its `nodes` rows (its real rows first), then padding to `bucket`.
pub fn build(a: std.mem.Allocator, pools: *const Pools, lanes: []const Lane, bucket: u32) !Map {
    try validate(pools);
    var used: u32 = 0;
    for (lanes) |l| {
        try laneShape(pools, l);
        used = try sum(u32, used, l.nodes);
    }
    if (used > bucket) return error.VerifySinkRoundTooWide;
    var m: Map = .{ .bucket = bucket, .owner = try a.alloc(?u32, bucket), .pos = undefined, .to = undefined };
    errdefer a.free(m.owner);
    m.pos = try a.alloc(u32, bucket);
    errdefer a.free(m.pos);
    var made: usize = 0;
    errdefer for (m.to[0..made]) |t| a.free(t);
    for (&m.to) |*t| {
        t.* = try a.alloc(Target, bucket);
        made += 1;
    }
    var r: u32 = 0;
    var pad: u32 = 0;
    for (lanes, 0..) |l, li| for (0..l.nodes) |i| {
        const real = i < l.rows;
        m.owner[r] = if (real) @intCast(li) else null;
        m.pos[r] = try sum(u32, l.pos, @intCast(i));
        for (pools, &m.to, l.slots) |p, t, slot| {
            t[r] = if (real and slot != null) .{ .slot = slot.?, .row = try p.row(m.pos[r]) } else sinkRow(p, pad);
        }
        if (!real) pad += 1;
        r += 1;
    };
    while (r < bucket) : (r += 1) {
        m.owner[r] = null;
        m.pos[r] = pad;
        for (pools, &m.to) |p, t| t[r] = sinkRow(p, pad);
        pad += 1;
    }
    return m;
}

/// Before any fill, hash or write: owners and positions as the lanes reserve them, each target the row it derives.
pub fn check(pools: *const Pools, lanes: []const Lane, m: *const Map, found: *Finding) Error!void {
    found.* = .{};
    try validate(pools);
    if (m.owner.len != m.bucket or m.pos.len != m.bucket) return error.VerifySinkMapShape;
    for (m.to) |t| if (t.len != m.bucket) return error.VerifySinkMapShape;
    for (pools, 0..) |p, k| for (lanes, 0..) |l, i| if (l.slots[k]) |s| {
        found.* = .{ .pool = p.kind, .slot = s };
        if (s >= p.live) return error.VerifySinkSlotOutOfPool;
        for (lanes[i + 1 ..]) |o| if (o.slots[k] == s) return error.VerifySinkSharedSlot;
    };
    var r: u32 = 0;
    for (lanes, 0..) |l, li| {
        found.* = .{ .row = r };
        try laneShape(pools, l);
        for (0..l.nodes) |i| {
            if (r >= m.bucket) return error.VerifySinkRoundTooWide;
            found.row = r;
            const want: ?u32 = if (i < l.rows) @intCast(li) else null;
            if (m.owner[r] != want) return error.VerifySinkWrongOwner;
            if (want != null and m.pos[r] != try sum(u32, l.pos, @intCast(i))) return error.VerifySinkWrongPosition;
            r += 1;
        }
    }
    for (m.owner[r..], r..) |o, rest| if (o != null) {
        found.row = @intCast(rest);
        return error.VerifySinkWrongOwner;
    };
    for (pools, 0..) |p, k| for (m.owner, m.pos, m.to[k], 0..) |o, pos, t, row| {
        found.* = .{ .pool = p.kind, .slot = t.slot, .row = @intCast(row) };
        if (t.slot > p.sink() or t.row >= p.rows) return error.VerifySinkSlotOutOfPool;
        const own: ?u32 = if (o) |li| lanes[li].slots[k] else null;
        if (own) |s| {
            if (t.slot == p.sink()) return error.VerifySinkRealOnSink;
            if (t.slot != s) return error.VerifySinkCrossLane;
            if (t.row != try p.row(pos)) return error.VerifySinkWrongRow;
        } else if (t.slot != p.sink()) return error.VerifySinkPaddingNotSink;
    };
}
