//! tf_hy4_recall_screened under the contract: from rough first scores, the lists the two portable kernels give.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const h = @import("metal_hy4.zig");
const ix = @import("metal_hy4_index.zig");
const score = @import("metal_hy4_index_scores.zig");

const c = contract.spec;
const g = contract.gates;
const fl = h.fl;
const recall = h.hy.index_recall;
const stride_tokens = ix.budget * ix.slots;

const rule = "each row's list and count are tf_hy4_group_scores then tf_hy4_recall_groups' bytes on the same keys, " ++
    "whatever the first scores' errors within the margin; the rest of its list is untouched";

pub const Screened = struct {
    /// The queries, keys, weights and rows, and the portable scores.
    s: score.Scores,
    /// `s`'s own, once this has its place in the list.
    rig: *rig_.Rig = undefined,
    select: mtl.Pipeline,
    pipe: mtl.Pipeline,
    fault: ?ix.Control,
    label: [256]u8 = undefined,
    name: []const u8 = "",
    bound: f32 = 1,
    /// First scores and each block of 32 groups' best: put back before a run, which rewrites the scores.
    rough: []f32 = &.{},
    first: rig_.Ref = undefined,
    tops: rig_.Ref = undefined,
    tokens: rig_.Ref = undefined,
    counts: rig_.Ref = undefined,
    want: [2]rig_.Ref = undefined,
    msg: [256]u8 = undefined,

    pub const base = "metal hy4 index_recall tf_hy4_recall_screened";

    pub fn spec(name: []const u8) c.Spec {
        return .{
            .name = name,
            .accum = .none,
            .depth = fl.noSums,
            .out = .raw,
            .nan = .{ .stated = rule },
            .tiles = .{ .{}, .{ .size = 32 * 17, .step = 1, .min = ix.budget + 2 }, .{} },
            // DFly2's window at 6k positions, decode at 16k and 256k, a prompt chunk, DFly2's window at 1M
            .served = &.{ .{ .rows = h.window_rows, .n = 1500, .k = K }, .{ .rows = 1, .n = 4096, .k = K }, .{ .rows = 1, .n = 65536, .k = K }, .{ .rows = h.prompt_rows, .n = 1200, .k = K }, .{ .rows = h.window_rows, .n = score.most_groups, .k = K } },
        };
    }
    const K = ix.heads * ix.width;

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, fault: ?ix.Control) !Screened {
        var s = try score.Scores.init(a, device, queue, false, null);
        errdefer s.deinit();
        s.repeated = 97; // equal groups all through a row, so ties straddle its cut
        const select = try ix.pipeline(a, device, .recall, "tf_hy4_recall_groups", null);
        errdefer select.deinit();
        return .{ .s = s, .select = select, .fault = fault, .pipe = try ix.pipeline(a, device, .recall, "tf_hy4_recall_screened", if (fault) |f| f.edit else null) };
    }
    pub fn deinit(t: *Screened) void {
        t.s.a.free(t.rough);
        t.select.deinit();
        t.pipe.deinit();
        t.s.deinit();
    }
    pub fn kernel(t: *Screened) g.Kernel {
        t.rig = &t.s.rig;
        t.name = fl.named(base, if (t.fault) |f| f.drops else null, &t.label);
        return .{ .spec = spec(t.name), .ctx = t, .vt = &vt, .control = if (t.fault) |f| f.gate else null };
    }
    const vt = g.hooks(Screened);

    fn blocks(t: *const Screened) usize {
        return (t.s.stride + 31) / 32;
    }

    pub fn prepare(t: *Screened, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!try t.s.prepare(shape, fill, seed)) return false;
        if (t.s.closed(0) < ix.budget) return false; // metal_index.zig keeps such a pass on the portable kernels
        const a = t.s.a;
        const R = shape.rows;
        const n = R * t.s.stride;
        t.want = .{ try t.s.rig.scratch(R * stride_tokens * 4), try t.s.rig.scratch(R * 4) };
        t.first = try t.s.rig.scratch(n * 4);
        t.tops = try t.s.rig.scratch(R * t.blocks() * 4);
        t.tokens = try t.s.rig.output(R * stride_tokens * 4);
        t.counts = try t.s.rig.output(R * 4);
        // the portable kernels, on the same inputs
        try t.s.run();
        for (t.want) |w| @memset(t.s.rig.bytes(w, if (w.buf.id == t.want[0].buf.id) R * stride_tokens * 4 else R * 4), 0xff);
        const p = t.s.rig.begin();
        p.e.setPipeline(t.select);
        for ([_]rig_.Ref{ t.s.out, t.s.ins[3], t.want[0], t.want[1] }, 0..) |r, i| p.e.setBuffer(r.buf, r.off, i);
        p.e.setValue(t.args(), 4);
        p.e.dispatchGroups(mtl.Size.of(R, 1, 1), mtl.Size.of(256, 1, 1));
        try t.s.rig.finish(p);
        t.bound = 0;
        for (0..t.s.keys.len / ix.width) |k| t.bound = @max(t.bound, 1.05 * length(t.s.keys[k * ix.width ..][0..ix.width]));
        a.free(t.rough);
        t.rough = &.{};
        t.rough = try a.alloc(f32, n + R * t.blocks());
        var prng = std.Random.DefaultPrng.init(seed ^ 0x51);
        const rng = prng.random();
        const exact = std.mem.bytesAsSlice(f32, t.s.rig.bytes(t.s.out, n * 4));
        const top = t.rough[n..];
        @memset(top, fl.inf32);
        for (0..R) |r| {
            var size: f32 = 0;
            for (0..ix.heads) |head| size += @abs(c.fromBf16(t.s.hw[r * ix.heads + head])) * length(t.s.q[(r * ix.heads + head) * ix.width ..][0..ix.width]);
            // the kernel's margin covers two such errors, the last winner's and a rival's
            const off = size * recall.head_scale * t.bound * 0x1p-15 * 0.45;
            for (0..t.s.stride) |i| {
                const at = r * t.s.stride + i;
                const live = i < t.s.closed(r);
                t.rough[at] = if (!live) fl.nan32 else if (std.math.isFinite(off)) @as(f32, @floatCast(exact[at])) + off * (rng.float(f32) * 2 - 1) else exact[at];
                if (!live) continue;
                const b = &top[r * t.blocks() + i / 32];
                if (i % 32 == 0) b.* = -fl.inf32;
                b.* = if (std.math.isNan(t.rough[at]) or b.* == fl.inf32) fl.inf32 else @max(b.*, t.rough[at]);
            }
        }
        return true;
    }

    fn length(words: []const u16) f32 {
        var sq: f32 = 0;
        for (words) |w| sq += c.fromBf16(w) * c.fromBf16(w);
        return @sqrt(sq);
    }

    fn args(t: *const Screened) recall.Shape {
        return .{ .rows = @intCast(t.s.shape.rows), .score_groups = @intCast(t.s.stride), .group_budget = ix.budget };
    }

    pub fn run(t: *Screened) !void {
        const rig = &t.s.rig;
        const R = t.s.shape.rows;
        const n = R * t.s.stride;
        @memcpy(rig.bytes(t.first, n * 4), std.mem.sliceAsBytes(t.rough[0..n]));
        @memcpy(rig.bytes(t.tops, R * t.blocks() * 4), std.mem.sliceAsBytes(t.rough[n..]));
        @memset(rig.bytes(t.tokens, R * stride_tokens * 4), 0xff);
        @memset(rig.bytes(t.counts, R * 4), 0xff);
        const p = rig.begin();
        const e = p.e;
        // as metal_index.zig: a threadgroup of 256 a row
        e.setPipeline(t.pipe);
        for (t.s.ins, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBuffer(t.first.buf, t.first.off, 4);
        e.setValue(t.args(), 5);
        e.setValue(recall.head_scale, 6);
        e.setValue(t.bound, 7);
        for ([_]rig_.Ref{ t.tops, t.tokens, t.counts }, 8..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.dispatchGroups(mtl.Size.of(R, 1, 1), mtl.Size.of(256, 1, 1));
        try rig.finish(p);
    }

    pub fn count(t: *Screened) usize {
        return t.s.shape.rows * (stride_tokens + 1) * 4;
    }
    pub fn reference(_: *Screened, _: []f64, _: []f64) !void {
        return error.CheckedByItsOwnRule;
    }

    pub fn check(t: *Screened, _: g.Gate) !?[]const u8 {
        const R = t.s.shape.rows;
        const rig = &t.s.rig;
        for (0..R) |r| {
            const at = r * stride_tokens * 4;
            const got = std.mem.bytesAsSlice(i32, rig.bytes(t.tokens, R * stride_tokens * 4)[at..][0 .. stride_tokens * 4]);
            const want = std.mem.bytesAsSlice(i32, rig.bytes(t.want[0], R * stride_tokens * 4)[at..][0 .. stride_tokens * 4]);
            const counts = [2]i32{ std.mem.bytesAsSlice(i32, rig.bytes(t.counts, R * 4))[r], std.mem.bytesAsSlice(i32, rig.bytes(t.want[1], R * 4))[r] };
            if (counts[0] != counts[1]) return try std.fmt.bufPrint(&t.msg, "row {d} counts {d} where the portable kernels give {d}", .{ r, counts[0], counts[1] });
            for (got, want, 0..) |x, y, i| if (x != y) return try std.fmt.bufPrint(&t.msg, "row {d} slot {d} is {d} where the portable kernels give {d}", .{ r, i, x, y });
        }
        return null;
    }
};
