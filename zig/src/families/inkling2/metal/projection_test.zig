//! Record the opt-in ABI and the retained main routing, without a Metal device.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const p = @import("projection.zig");
const plan = @import("../decode_projection_plan.zig");
const main = @import("forward_attention_dense.zig");
const model = @import("model.zig");
const Ref = @import("state.zig").Ref;
const t = std.testing;
fn buffer(i: usize) mtl.Buffer {
    return .{ .id = @ptrFromInt(4096 * (i + 1)) };
}
fn pipeline() mtl.Pipeline {
    return .{ .id = @ptrFromInt(131072) };
}
const M = struct { decode_projections: ?mtl.Pipeline, dense_mma: ?u8, dense_tiled: ?u8 };
const Scratch = struct {
    q_norm: mtl.Buffer = buffer(0),
    q_raw: mtl.Buffer = buffer(10),
    k_raw: mtl.Buffer = buffer(11),
    v_raw: mtl.Buffer = buffer(12),
    rel_raw: mtl.Buffer = buffer(13),
    sink: mtl.Buffer = buffer(14),
    gate: mtl.Buffer = buffer(15),
};
const Recorder = struct {
    fused: usize = 0,
    fallback_calls: usize = 0,
    projects: usize = 0,
    dense6: usize = 0,
    chosen: ?main.Route = null,
    pipe: mtl.Pipeline = undefined,
    refs: [15]Ref = undefined,
    args: plan.Args = undefined,
    grid: mtl.Size = undefined,
    threads: mtl.Size = undefined,
    pub fn setPipeline(r: *Recorder, pipe: mtl.Pipeline) void {
        r.pipe = pipe;
    }
    pub fn setBuffer(r: *Recorder, buf: mtl.Buffer, off: usize, slot: usize) void {
        r.refs[slot] = .{ .buf = buf, .off = off };
    }
    pub fn setValue(r: *Recorder, args: plan.Args, slot: usize) void {
        std.debug.assert(slot == 15);
        r.args = args;
    }
    pub fn dispatchGroups(r: *Recorder, grid: mtl.Size, threads: mtl.Size) void {
        r.fused += 1;
        r.grid = grid;
        r.threads = threads;
    }
};
fn one(_: *const M, r: *Recorder, _: ck.Tensor, _: Ref, _: Ref, _: usize) void {
    r.projects += 1;
}
fn six(_: *const M, r: *Recorder, _: *const model.LayerWeights, _: *const Scratch, _: Ref, _: Ref, _: usize) void {
    r.dense6 += 1;
}
fn fallback(m: *const M, r: *Recorder, w: *const model.LayerWeights, s: *const Scratch, kn: Ref, vn: Ref, rows: usize, comptime project: anytype) void {
    r.fallback_calls += 1;
    r.chosen = main.dispatch(m, r, w, s, kn, vn, rows, project, six);
}
fn weights(ns: [6]u32, k: u32) model.LayerWeights {
    var w: model.LayerWeights = undefined;
    inline for (.{ "wq", "wk", "wv", "wr", "sink", "gate" }, ns, 0..) |name, n, i| {
        @field(w.attn, name) = .{ .buffer = buffer(3 + i), .offset = 64 + i * 32, .bytes = @as(usize, n) * k * 2, .dtype = .bf16, .shape = .{ n, k, 1, 1, 1 }, .rank = 2 };
    }
    return w;
}

test "decode projection integration records all buffers arguments and Mini/Tiny grids" {
    const s = Scratch{};
    const kn = Ref{ .buf = buffer(1), .off = 96 };
    const vn = Ref{ .buf = buffer(2), .off = 160 };
    const dims = [_][6]u32{ .{ 3072, 1024, 1024, 384, 24, 3072 }, .{ 512, 256, 256, 64, 4, 512 } };
    for (dims, [_]u32{ 2304, 256 }) |ns, k| {
        const w = weights(ns, k);
        const m = M{ .decode_projections = pipeline(), .dense_mma = null, .dense_tiled = null };
        var rec = Recorder{};
        p.preAttention(*Recorder, &m, &rec, &w, &s, kn, vn, 1, fallback, one);
        try t.expectEqual(@as(usize, 1), rec.fused);
        try t.expectEqual(@as(usize, 0), rec.fallback_calls);
        try t.expectEqual(pipeline().id, rec.pipe.id);
        const args = plan.makeArgs(ns, @splat(k));
        try t.expectEqualSlices(u8, std.mem.asBytes(&args), std.mem.asBytes(&rec.args));
        try t.expectEqual(mtl.Size.of(args.group_starts[6], 1, 1), rec.grid);
        try t.expectEqual(mtl.Size.of(256, 1, 1), rec.threads);
        for ([_]Ref{ .{ .buf = s.q_norm, .off = 0 }, kn, vn }, 0..) |want, i| {
            try t.expectEqual(want.buf.id, rec.refs[i].buf.id);
            try t.expectEqual(want.off, rec.refs[i].off);
        }
        inline for (.{ "wq", "wk", "wv", "wr", "sink", "gate" }, 0..) |name, i| {
            const want = @field(w.attn, name);
            try t.expectEqual(want.buffer.id, rec.refs[i + 3].buf.id);
            try t.expectEqual(want.offset, rec.refs[i + 3].off);
        }
        for ([_]mtl.Buffer{ s.q_raw, s.k_raw, s.v_raw, s.rel_raw, s.sink, s.gate }, 0..) |want, i| {
            try t.expectEqual(want.id, rec.refs[i + 9].buf.id);
            try t.expectEqual(@as(usize, 0), rec.refs[i + 9].off);
        }
    }
}

test "decode projection integration keeps main for off and every multi-row chip route" {
    const s = Scratch{};
    const norm = Ref{ .buf = buffer(0), .off = 0 };
    const ns = [6]u32{ 3072, 1024, 1024, 384, 24, 3072 };
    const w = weights(ns, 2304);
    for ([_][2]bool{ .{ false, false }, .{ true, false }, .{ false, true } }) |chip| {
        for ([_]bool{ false, true }) |enabled| for (1..34) |rows| {
            if (enabled and rows == 1) continue;
            const m = M{ .decode_projections = if (enabled) pipeline() else null, .dense_mma = if (chip[0]) 1 else null, .dense_tiled = if (chip[1]) 1 else null };
            var rec = Recorder{};
            p.preAttention(*Recorder, &m, &rec, &w, &s, norm, norm, rows, fallback, one);
            try t.expectEqual(@as(usize, 0), rec.fused);
            try t.expectEqual(@as(usize, 1), rec.fallback_calls);
            const expected = main.route(chip[0], chip[1], rows, .{ 3072, 384, 24, 3072, 1024, 1024 }, 2304);
            try t.expectEqual(expected, rec.chosen.?);
            try t.expectEqual(@as(usize, if (expected == .dense6) 1 else 0), rec.dense6);
            try t.expectEqual(@as(usize, if (expected == .dense6) 0 else 6), rec.projects);
        };
    }
}
