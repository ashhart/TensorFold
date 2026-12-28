//! Complete a TP=2 prompt's local HCA rows in head-half order, and share a rank's rows of a work buffer.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const fw = @import("forward.zig");
const hca_cuda = @import("cuda_hca.zig");
const rows = @import("hca_rows.zig");
const Hca = @import("weights.zig").Hca;

pub const Call = enum { prompt, verify, greedy, price };
/// What a stream was opened for; both ranks learn it from the open request.
pub const Purpose = enum(u8) { serve, price };
pub const Probe = struct { front_end: cuda.Event, back_end: cuda.Event };

/// Only shared call metadata decides the branch. A rank's index selects the slice, never the transport.
pub fn choose(c: *const config.Config, n: usize, room: usize, width: usize, call: Call, split: bool, rank: ?usize) !?rows.Plan {
    if (!split or call != .prompt or rank == null) return null;
    const h = c.hca;
    if (c.hidden != 4096 or h.q_lora != 1024 or h.heads != 64 or h.head_dim != 512) return null;
    if (h.o_groups != 8 or h.o_lora != 1024) return null;
    const p = try rows.plan(n, width, rank.?);
    // Both ranks choose alike: the smaller half reaches qmmf's fused tile, and an odd call's padding row fits.
    return if (p.local and n / 2 >= cuda.qmmf.fused_rows and n + n % 2 <= room) p else null;
}

/// The two front calls share work space except for o, which VHA mixes in place for both before the back calls.
pub fn finish(k: fw.Kernels, sk: fw.SplitKernels, s: cuda.Stream, c: *const config.Config, w: *const Hca, shared: fw.HcaBufs, scratch: fw.HcaRankBufs, sp: fw.SplitBufs, x: u64, list: fw.Lists, p: rows.Plan, probe: ?*Probe) !void {
    var b = shared;
    b.qrn += p.qrn;
    b.pos += p.pos;
    b.tok += p.tok;
    b.cnt += p.cnt;
    var pair = [_]fw.HcaRankBufs{ scratch, scratch };
    for (&pair, 0..) |*work, i| {
        work.o += p.o[i];
        work.oi = work.o;
        try fw.hcaRankFront(k, sk, s, c, w, b, work.*, null, i, p.count, list);
    }
    try hca_cuda.halvesWith(sk.halves_back, s, .{ pair[0].o, pair[1].o }, w.u, w.v, p.count, c.hca.head_dim, .{ .freq = b.freq, .pos = b.pos });
    if (probe) |clock| try clock.front_end.record(s);
    for (pair, 0..) |work, i| {
        try fw.hcaRankBack(k, sk, s, c, w, b, work, sp, .done, i, p.count);
    }
    if (probe) |clock| try clock.back_end.record(s);
    try fw.addRanks(k, s, c, sp, x + p.x, p.count);
}

/// In-place all-gather of bf16 rows of `row` bytes, whole slots. A rank's own rows are already in its receive slot.
pub fn gather(comm: anytype, stream: cuda.abi.Stream, x: u64, row: usize, p: rows.Plan) !void {
    try comm.allGather(x + p.first * row, x, p.slot * row / 2, .bf16, stream);
}

/// The rows mHC runs here: this rank's own while a prompt chunk's rows are split, else all n from `offset`.
pub fn side(offset: usize, n: usize, local: ?rows.Plan) struct { first: usize, count: usize } {
    return if (local) |p| .{ .first = p.first, .count = p.count } else .{ .first = offset, .count = n };
}

const t = std.testing;

const Capture = struct {
    sent: u64 = 0,
    received: u64 = 0,
    count: usize = 0,
    calls: usize = 0,

    fn allGather(self: *Capture, src: u64, dst: u64, count: usize, dtype: @import("tp").DType, _: cuda.abi.Stream) !void {
        try t.expectEqual(@import("tp").DType.bf16, dtype);
        self.sent = src;
        self.received = dst;
        self.count = count;
        self.calls += 1;
    }

    fn valid(self: Capture, x: u64, row: usize, n: usize, rank: usize) bool {
        const slot = (n + 1) / 2 * row; // alike on both ranks: an odd call's last row is padding
        return self.calls == 1 and self.sent == x + rank * slot and self.received == x and self.count * 2 == slot;
    }
};

test "HCA wire: only two real peers on a prompt, with the same exchange for both" {
    var problem: config.Problem = .{};
    const c = try config.parse(t.allocator, @import("config_edit.zig").release_json, &problem);
    const x = 0x12340000;
    for ([_]usize{ 512, 513, 514, 832, 833, 1023, 1024, 1280, 1856, 1857, 2001, 2047, 2048 }) |n| {
        try t.expect(try choose(&c, n, 2048, 448, .prompt, false, null) == null);
        try t.expect(try choose(&c, n, 2048, 448, .prompt, true, null) == null);
        const a = (try choose(&c, n, 2048, 448, .prompt, true, 0)).?;
        const b = (try choose(&c, n, 2048, 448, .prompt, true, 1)).?;
        try t.expectEqualSlices(rows.Transfer, a.transfers(), b.transfers());
        // the two sides meet and cover the chunk; a call that is not split keeps its own rows
        const lo = side(0, n, a);
        const hi = side(0, n, b);
        try t.expect(lo.first == 0 and lo.count == hi.first and hi.first + hi.count == n);
        try t.expect(side(3, n, null).first == 3 and side(3, n, null).count == n);
        for ([_]rows.Plan{ a, b }, 0..) |p, rank| {
            try t.expect(try choose(&c, n, 2048, 448, .verify, true, rank) == null);
            try t.expect(try choose(&c, n, 2048, 448, .greedy, true, rank) == null);
            try t.expect(try choose(&c, n, 2048, 448, .prompt, false, rank) == null);
            // the streams' rows and a drafter's three taps a row: the same slots, still inside 2,048 rows
            for ([_]usize{ 4 * 8192, 3 * 8192 }) |row| {
                var wide = Capture{};
                try gather(&wide, null, x, row, p);
                try t.expect(wide.valid(x, row, n, rank) and !wide.valid(x, 8192, n, rank));
                try t.expect(wide.sent + wide.count * 2 <= x + 2048 * row);
            }
            var seen = Capture{};
            try gather(&seen, null, x, 8192, p);
            try t.expect(seen.valid(x, 8192, n, rank));
            try t.expectEqual(p.transfers()[0].bytes, seen.count * 2);
            try t.expectEqual(x + (rank + 1) * ((n + 1) / 2) * 8192, seen.sent + seen.count * 2);
            var full = seen;
            full.count *= 2;
            try t.expect(!full.valid(x, 8192, n, rank));
            if (rank == 1) {
                var shifted = seen;
                shifted.sent = x;
                try t.expect(!shifted.valid(x, 8192, n, rank));
            }
        }
    }
    // 511: the first rank's half would reach the fused tile and the second's would not
    for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 128, 254, 256, 258, 510, 511 }) |n| {
        for (0..2) |rank| try t.expect(try choose(&c, n, 2048, 448, .prompt, true, rank) == null);
    }
    // an odd call as long as the work rows has no room for its padding row: neither rank splits it
    for ([_]usize{ 1023, 1024, 2001, 2047, 2048 }) |n| for (0..2) |rank| {
        try t.expectEqual(n % 2 == 0, try choose(&c, n, n, 448, .prompt, true, rank) != null);
        try t.expect(try choose(&c, n, n + 1, 448, .prompt, true, rank) != null);
    };
    var other = c;
    other.hidden /= 2;
    try t.expect(try choose(&other, 1024, 2048, 448, .prompt, true, 0) == null);
}

fn checkCuts(c: *const config.Config, cuts: []const usize) !void {
    for (cuts) |n| {
        const left = try rows.plan(n, 448, 0);
        const right = try rows.plan(n, 448, 1);
        try t.expectEqualSlices(rows.Transfer, left.transfers(), right.transfers());
        const local = n >= 512;
        for ([_]rows.Plan{ left, right }, 0..) |plan, rank| {
            const selected = try choose(c, n, 2048, 448, .prompt, true, rank);
            try t.expectEqual(local, selected != null);
            if (selected) |p| {
                try t.expectEqual(plan, p);
                var seen = Capture{};
                try gather(&seen, null, 0x12340000, 8192, p);
                try t.expect(seen.valid(0x12340000, 8192, n, rank));
            } else if (!plan.local) {
                try t.expectEqualSlices(rows.Transfer, &.{
                    .{ .kind = .z_f32, .bytes = n * 512 * 16 * 4 },
                    .{ .kind = .projection_f32, .bytes = n * 4096 * 4 },
                }, plan.transfers());
            }
        }
    }
}

test "HCA wire: both ranks agree on every exchange across prompt tails and mixed decoder caps" {
    var problem: config.Problem = .{};
    const c = try config.parse(t.allocator, @import("config_edit.zig").release_json, &problem);
    for ([_]usize{ 2001, 8000, 8001, 32000, 32001 }) |total| {
        for ([_]usize{ 2048, 1024 }) |step| {
            var cuts: [32]usize = @splat(step);
            const whole = total / step;
            cuts[whole] = total % step;
            try checkCuts(&c, cuts[0 .. whole + 1]);
        }
    }
    for ([_]usize{ 1, 7, 8, 9 }) |tail| {
        try checkCuts(&c, &.{ 2048, 1024, 2048, tail });
        try checkCuts(&c, &.{ 1024, 2048, 1024, tail });
    }
    try checkCuts(&c, &.{ 127, 1, 1, 382, 1, 1, 2048, 1024, 2048, 9 });
}
