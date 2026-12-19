//! Complete a TP=2 prompt's local HCA rows in head-half order, then share the rounded hidden rows.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const fw = @import("forward.zig");
const rows = @import("hca_rows.zig");
const Hca = @import("weights.zig").Hca;

pub const Call = enum { prompt, verify, greedy };
pub const Probe = struct { front_end: cuda.Event, back_end: cuda.Event };

/// Only shared call metadata decides the branch. A rank's index selects the slice, never the transport.
pub fn choose(c: *const config.Config, n: usize, width: usize, call: Call, split: bool, rank: ?usize) !?rows.Plan {
    if (!split or call != .prompt or rank == null) return null;
    const h = c.hca;
    if (c.hidden != 4096 or h.q_lora != 1024 or h.heads != 64 or h.head_dim != 512) return null;
    if (h.o_groups != 8 or h.o_lora != 1024) return null;
    const p = try rows.plan(n, width, rank.?);
    return if (p.local) p else null;
}

/// The two front calls share work space except for o and the two z slots, live until both back calls.
pub fn finish(kernels: fw.Kernels, sk: fw.SplitKernels, s: cuda.Stream, c: *const config.Config, w: *const Hca, shared: fw.HcaBufs, scratch: fw.HcaRankBufs, sp: fw.SplitBufs, x: u64, list: fw.Lists, p: rows.Plan, probe: ?*Probe) !void {
    // Below the fused threshold a non-cluster lane needs partials. Gathered back writes oi and never uses ov.
    var k = kernels;
    if (!k.lane.clusters and p.count < cuda.qmmf.fused_rows) k.part = scratch.ov;
    var b = shared;
    b.qrn += p.qrn;
    b.pos += p.pos;
    b.tok += p.tok;
    b.cnt += p.cnt;
    var pair = [_]fw.HcaRankBufs{ scratch, scratch };
    for (&pair, 0..) |*work, i| {
        work.o += p.o[i];
        try fw.hcaRankFront(k, sk, s, c, w, b, work.*, sp, i, p.count, list);
    }
    if (probe) |clock| try clock.front_end.record(s);
    for (pair, 0..) |work, i| {
        try fw.hcaRankBack(k, sk, s, c, w, b, work, sp, null, i, p.count);
    }
    if (probe) |clock| try clock.back_end.record(s);
    try fw.addRanks(k, s, c, sp, x + p.x, p.count);
}

/// In-place all-gather takes a count in elements. The local output is already in its receive slot.
pub fn gather(comm: anytype, stream: cuda.abi.Stream, x: u64, p: rows.Plan) !void {
    try comm.allGather(x + p.x, x, p.transfers()[0].bytes / 2, .bf16, stream);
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

    fn valid(self: Capture, x: u64, n: usize, rank: usize) bool {
        return self.calls == 1 and self.sent == x + rank * n * 4096 and self.received == x and self.count * 2 == n * 4096;
    }
};

test "HCA wire: only two real peers on a prompt, with the same exchange for both" {
    var problem: config.Problem = .{};
    const c = try config.parse(t.allocator, @import("config_edit.zig").release_json, &problem);
    const x = 0x12340000;
    for ([_]usize{ 10, 14, 16, 18, 30, 32, 46, 128, 254, 256, 258, 510, 512, 832, 1024, 1280, 1856, 2048 }) |n| {
        try t.expect(try choose(&c, n, 448, .prompt, false, null) == null);
        try t.expect(try choose(&c, n, 448, .prompt, true, null) == null);
        const a = (try choose(&c, n, 448, .prompt, true, 0)).?;
        const b = (try choose(&c, n, 448, .prompt, true, 1)).?;
        try t.expectEqualSlices(rows.Transfer, a.transfers(), b.transfers());
        for ([_]rows.Plan{ a, b }, 0..) |p, rank| {
            try t.expect(try choose(&c, n, 448, .verify, true, rank) == null);
            try t.expect(try choose(&c, n, 448, .greedy, true, rank) == null);
            try t.expect(try choose(&c, n, 448, .prompt, false, rank) == null);
            var seen = Capture{};
            try gather(&seen, null, x, p);
            try t.expect(seen.valid(x, n, rank));
            try t.expectEqual(p.transfers()[0].bytes, seen.count * 2);
            try t.expectEqual(x + (rank + 1) * n * 4096, seen.sent + seen.count * 2);
            var full = seen;
            full.count *= 2;
            try t.expect(!full.valid(x, n, rank));
            if (rank == 1) {
                var shifted = seen;
                shifted.sent = x;
                try t.expect(!shifted.valid(x, n, rank));
            }
        }
    }
    for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 831, 833, 1023, 2047 }) |n| {
        for (0..2) |rank| try t.expect(try choose(&c, n, 448, .prompt, true, rank) == null);
    }
    var other = c;
    other.hidden /= 2;
    try t.expect(try choose(&other, 1024, 448, .prompt, true, 0) == null);
}

fn checkCuts(c: *const config.Config, cuts: []const usize) !void {
    for (cuts) |n| {
        const left = try rows.plan(n, 448, 0);
        const right = try rows.plan(n, 448, 1);
        try t.expectEqualSlices(rows.Transfer, left.transfers(), right.transfers());
        const local = n > 8 and n % 2 == 0;
        for ([_]rows.Plan{ left, right }, 0..) |plan, rank| {
            const selected = try choose(c, n, 448, .prompt, true, rank);
            try t.expectEqual(local, selected != null);
            if (selected) |p| {
                try t.expectEqual(plan, p);
                var seen = Capture{};
                try gather(&seen, null, 0x12340000, p);
                try t.expect(seen.valid(0x12340000, n, rank));
            } else {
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
    for ([_]usize{ 8000, 32000 }) |total| {
        for ([_]usize{ 2048, 1024 }) |step| {
            var cuts: [32]usize = @splat(step);
            cuts[total / step] = total % step;
            try checkCuts(&c, cuts[0 .. total / step + 1]);
        }
    }
    for ([_]usize{ 1, 7, 8, 9 }) |tail| {
        try checkCuts(&c, &.{ 2048, 1024, 2048, tail });
        try checkCuts(&c, &.{ 1024, 2048, 1024, tail });
    }
    try checkCuts(&c, &.{ 127, 1, 1, 382, 1, 1, 2048, 1024, 2048, 9 });
}

test "HCA wire: local split-K scratch fits the unused full-row ov on non-cluster lanes" {
    var lane: cuda.qmmf.Lane = undefined;
    lane.clusters = false;
    const Weight = cuda.qmmf.Weight;
    const q: Weight = .{ .mode = .fp8g, .codes = 0, .scales = 0, .n = 16384, .npad = 16384, .k = 1024 };
    const gate: Weight = .{ .mode = .fp8g, .codes = 0, .scales = 0, .n = 4096, .npad = 4096, .k = 1024 };
    const wa: Weight = .{ .mode = .fp8g, .codes = 0, .scales = 0, .n = 1024, .npad = 1024, .k = 4096 };
    const wb: Weight = .{ .mode = .fp8g, .codes = 0, .scales = 0, .n = 4096, .npad = 4096, .k = 4096 };
    const weights = [_]Weight{ try cuda.qmmf.pinned(q, cuda.qmmf.splitK(32768, 1024)), try cuda.qmmf.pinned(gate, cuda.qmmf.splitK(8192, 1024)), wa, wb };
    try t.expectEqual(@as(usize, 0), lane.partBytes(510, wb));
    try t.expect(lane.partBytes(255, wb) > 0);
    for (5..1025) |m| {
        const ov_bytes = 2 * m * 32 * 512 * 2;
        for (weights) |w| try t.expect(lane.partBytes(m, w) <= ov_bytes);
    }
}
