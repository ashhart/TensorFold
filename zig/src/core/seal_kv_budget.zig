//! Bounded SealKV: under a byte budget, middle blocks step exact -> 4-bit -> 2-bit -> evicted; sink and tail stay bf16.
const std = @import("std");
const seal_kv = @import("seal_kv.zig");

/// A middle block's storage; `open` is a block still inside the exact tail. Later tags only ever follow earlier ones.
pub const Tier = enum(u3) { open, exact, seal_4bit, seal_2bit, evicted };

/// Bytes of one bf16 row and of one middle block in each stored tier.
pub const Costs = struct {
    row: u64,
    exact: u64,
    seal_4bit: u64,
    seal_2bit: u64,
};

pub const Error = seal_kv.Error || error{ TierNotSmaller, BudgetBelowFloor, PositionRewound, LedgerMismatch };

/// Live middle blocks by tier, oldest first: evicted, then 2-bit, then 4-bit, then exact.
pub const Counts = struct {
    evicted: u32 = 0,
    seal_2bit: u32 = 0,
    seal_4bit: u32 = 0,
    exact: u32 = 0,

    /// Middle blocks admitted so far, evicted ones included.
    pub fn total(c: Counts) u64 {
        return @as(u64, c.evicted) + c.seal_2bit + c.seal_4bit + c.exact;
    }

    /// The tier of middle block `block` (0 is the oldest); blocks past `total` are still open.
    pub fn tierOf(c: Counts, block: u64) Tier {
        if (block < c.evicted) return .evicted;
        if (block < @as(u64, c.evicted) + c.seal_2bit) return .seal_2bit;
        if (block < @as(u64, c.evicted) + c.seal_2bit + c.seal_4bit) return .seal_4bit;
        if (block < c.total()) return .exact;
        return .open;
    }

    fn edges(c: Counts) [4]u32 {
        const a = c.evicted;
        return .{ a, a + c.seal_2bit, a + c.seal_2bit + c.seal_4bit, @intCast(c.total()) };
    }
};

/// Middle blocks `first .. first + blocks` move from `from` to `to`; the caller re-codes or drops their rows.
pub const Step = struct {
    first: u32,
    blocks: u32,
    from: Tier,
    to: Tier,
};

/// One `advance` emits at most this many steps: two monotone tier runs cut a block range into at most 8 pieces.
pub const max_steps = 8;

/// The 2-bit tier's record: Phase 1's layout (a mean record, then per-token scales) with four residual codes a byte.
pub fn seal2BlockBytes(cfg: seal_kv.Config) Error!u64 {
    try seal_kv.check(cfg);
    const record = 2 + (@as(u64, cfg.dim) + 3) / 4;
    const records = std.math.mul(u64, cfg.block, record) catch return error.SizeOverflow;
    return std.math.add(u64, 2 + @as(u64, cfg.dim), records) catch return error.SizeOverflow;
}

/// Each tier's bytes for `cfg`; a geometry where a tier does not shrink the one before it is refused.
pub fn costs(cfg: seal_kv.Config) Error!Costs {
    try seal_kv.check(cfg);
    const row = 2 * @as(u64, cfg.dim);
    const c: Costs = .{
        .row = row,
        .exact = std.math.mul(u64, cfg.block, row) catch return error.SizeOverflow,
        .seal_4bit = try seal_kv.blockBytesIn(u64, cfg),
        .seal_2bit = try seal2BlockBytes(cfg),
    };
    if (!(c.exact > c.seal_4bit and c.seal_4bit > c.seal_2bit)) return error.TierNotSmaller;
    return c;
}

/// The most exact bytes a frame ever holds outside its middle blocks: sink, window and a block less one of open rows.
pub fn floorBytes(cfg: seal_kv.Config, c: Costs) Error!u64 {
    const rows = @as(u64, cfg.sink) + cfg.window + cfg.block - 1;
    return std.math.mul(u64, rows, c.row) catch return error.SizeOverflow;
}

/// Bytes a frame at `pos` holds with middle blocks `counts`; errors when the counts do not match `pos`.
pub fn bytesAt(cfg: seal_kv.Config, c: Costs, pos: u32, counts: Counts) Error!u64 {
    const p = try seal_kv.plan(cfg, pos);
    if (counts.total() * cfg.block != p.sealed) return error.RowsLengthMismatch;
    var sum = std.math.mul(u64, @as(u64, p.sink) + p.open + p.window, c.row) catch return error.SizeOverflow;
    const blocks = [_]u32{ counts.exact, counts.seal_4bit, counts.seal_2bit };
    for (blocks, [_]u64{ c.exact, c.seal_4bit, c.seal_2bit }) |n, each| {
        const bytes = std.math.mul(u64, n, each) catch return error.SizeOverflow;
        sum = std.math.add(u64, sum, bytes) catch return error.SizeOverflow;
    }
    return sum;
}

/// Blocks to move off a tier to free `need` bytes at `saved` each, and the need left after them.
fn take(need: u64, have: u32, saved: u64) struct { u32, u64 } {
    if (need == 0) return .{ 0, 0 };
    const want = need / saved + @intFromBool(need % saved != 0);
    const k: u32 = @intCast(@min(want, have));
    const freed = @as(u64, k) *| saved;
    return .{ k, if (freed >= need) 0 else need - freed };
}

/// One frame's bounded state; it holds no memory, and `advance` changes it only when it returns without an error.
pub const Bounded = struct {
    cfg: seal_kv.Config,
    costs: Costs,
    budget: u64,
    pos: u32 = 0,
    counts: Counts = .{},
    used: u64 = 0,

    /// Refuses a budget below the frame's exact floor, so evicting middle blocks always fits it.
    pub fn init(cfg: seal_kv.Config, budget: u64) Error!Bounded {
        const c = try costs(cfg);
        if (budget < try floorBytes(cfg, c)) return error.BudgetBelowFloor;
        _ = try seal_kv.plan(cfg, 0);
        return .{ .cfg = cfg, .costs = c, .budget = budget };
    }

    /// The counts after admitting every middle block completed by `pos` and demoting just enough to fit the budget.
    pub fn countsAt(self: *const Bounded, pos: u32) Error!Counts {
        if (pos < self.pos) return error.PositionRewound;
        const p = try seal_kv.plan(self.cfg, pos);
        var n = self.counts;
        n.exact += @intCast(p.sealed / self.cfg.block - n.total());
        const used = try bytesAt(self.cfg, self.costs, pos, n);
        var need = used -| self.budget;
        var k: u32 = 0;
        k, need = take(need, n.exact, self.costs.exact - self.costs.seal_4bit);
        n.exact -= k;
        n.seal_4bit += k;
        k, need = take(need, n.seal_4bit, self.costs.seal_4bit - self.costs.seal_2bit);
        n.seal_4bit -= k;
        n.seal_2bit += k;
        k, need = take(need, n.seal_2bit, self.costs.seal_2bit);
        n.seal_2bit -= k;
        n.evicted += k;
        std.debug.assert(need == 0);
        return n;
    }

    /// Moves the frame to `pos` and appends to `steps` every block whose tier changed, oldest first.
    pub fn advance(
        self: *Bounded,
        gpa: std.mem.Allocator,
        pos: u32,
        steps: *std.ArrayList(Step),
    ) (Error || std.mem.Allocator.Error)!void {
        const n = try self.countsAt(pos);
        const used = try bytesAt(self.cfg, self.costs, pos, n);
        var buf: [max_steps]Step = undefined;
        const made = diff(self.counts, n, &buf);
        try steps.appendSlice(gpa, made);
        self.pos = pos;
        self.counts = n;
        self.used = used;
    }

    /// Positions the frame still attends: every position but the evicted blocks'.
    pub fn kept(self: *const Bounded) u64 {
        return self.pos - @as(u64, self.counts.evicted) * self.cfg.block;
    }

    /// The first position of middle block `block`.
    pub fn blockStart(self: *const Bounded, block: u32) u64 {
        return self.cfg.sink + @as(u64, block) * self.cfg.block;
    }

    /// The ledger's invariants: `used` recounts exactly, fits the budget, and the counts cover every completed block.
    pub fn audit(self: *const Bounded) Error!void {
        const used = try bytesAt(self.cfg, self.costs, self.pos, self.counts);
        if (used != self.used or used > self.budget) return error.LedgerMismatch;
    }
};

/// The block ranges whose tier differs between `a` and `b` (b has as many or more blocks), merged where adjacent.
fn diff(a: Counts, b: Counts, buf: *[max_steps]Step) []Step {
    var cuts: [10]u32 = undefined;
    cuts[0] = 0;
    cuts[1..5].* = a.edges();
    cuts[5..9].* = b.edges();
    cuts[9] = @intCast(b.total());
    std.mem.sort(u32, &cuts, {}, std.sort.asc(u32));
    var n: usize = 0;
    for (cuts[0..9], cuts[1..10]) |lo, hi| {
        if (lo == hi) continue;
        const from = a.tierOf(lo);
        const to = b.tierOf(lo);
        if (from == to) continue;
        if (n > 0 and buf[n - 1].first + buf[n - 1].blocks == lo and buf[n - 1].from == from and buf[n - 1].to == to) {
            buf[n - 1].blocks += hi - lo;
            continue;
        }
        buf[n] = .{ .first = lo, .blocks = hi - lo, .from = from, .to = to };
        n += 1;
    }
    return buf[0..n];
}
