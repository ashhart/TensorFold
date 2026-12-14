//! Six-to-one Inkling 2 visit projection launches, bindings and bit-equal guarded outputs.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const ck = @import("../../../core/checkpoint_metal.zig");
const dense = @import("dense.zig");
const mv = @import("../../../core/bf16_matvec.zig");
const fwd = @import("forward.zig");
const t = std.testing;
const explain = @import("explain.zig");
const explain_core = @import("core").explain;
const projection = @import("forward_projection.zig");

const widths = [6]usize{ 8, 16, 24, 32, 16, 8 };
const k = 256;
const guard = 64;

fn dummyBuf(tag: usize) mtl.Buffer {
    return .{ .id = @ptrFromInt(tag * 0x1000) };
}

fn tensor(buf: mtl.Buffer, off: usize, n: usize) ck.Tensor {
    return .{ .buffer = buf, .offset = off, .bytes = n * k * 2, .dtype = .bf16, .shape = .{ n, k, 1, 1, 1 }, .rank = 2 };
}

fn hostProjections() [6]fwd.VisitProjection {
    const q = fwd.Ref{ .buf = dummyBuf(1), .off = 64 };
    const inputs = [3]fwd.Ref{ q, .{ .buf = dummyBuf(2), .off = 96 }, .{ .buf = dummyBuf(3), .off = 128 } };
    var p: [6]fwd.VisitProjection = undefined;
    for (0..6) |i| p[i] = .{ .weight = tensor(dummyBuf(10 + i), 256 + i * 32, widths[i]), .input = if (i < 3) inputs[i] else q, .out = .{ .buf = dummyBuf(20 + i), .off = 512 + i * 64 } };
    return p;
}

const Launch = struct {
    pipeline: u32 = 0,
    dense_args: fwd.DenseArgs = .{ .rows = 0, .n = 0, .k = 0, .ldy = 0 },
    visit_args: dense.VisitArgs = undefined,
    is_visit: bool = false,
    bufs: [16]mtl.Buffer = undefined,
    offs: [16]usize = @splat(0),
    groups: mtl.Size = mtl.Size.of(0, 0, 0),
    threads: mtl.Size = mtl.Size.of(0, 0, 0),
};

const Recorder = struct {
    launches: [32]Launch = undefined,
    count: usize = 0,
    current: Launch = .{},

    pub fn setPipeline(r: *Recorder, pipe: u32) void {
        r.current.pipeline = pipe;
    }
    pub fn setBuffer(r: *Recorder, buf: mtl.Buffer, off: usize, slot: usize) void {
        r.current.bufs[slot] = buf;
        r.current.offs[slot] = off;
    }
    pub fn setValue(r: *Recorder, value: anytype, slot: usize) void {
        if (@TypeOf(value) == fwd.DenseArgs or @TypeOf(value) == dense.Call) {
            std.debug.assert(slot == 2);
            r.current.dense_args = .{ .rows = value.rows, .n = value.n, .k = value.k, .ldy = value.ldy };
        } else {
            std.debug.assert(@TypeOf(value) == dense.VisitArgs and slot == 3);
            r.current.visit_args = value;
            r.current.is_visit = true;
        }
    }
    pub fn dispatchGroups(r: *Recorder, groups: mtl.Size, threads: mtl.Size) void {
        r.current.groups = groups;
        r.current.threads = threads;
        r.launches[r.count] = r.current;
        r.count += 1;
        r.current = .{};
    }
};

const FakeVisit = struct { pipes: [6]u32 = .{ 101, 102, 104, 108, 116, 132 } };
const FakeMma = struct { pipe: u32 };
const FakeTiled = struct { pipe: u32 };
const FakeModel = struct {
    dense: [6]u32 = .{ 1, 2, 4, 8, 16, 32 },
    dense_multi: [3]u32 = .{ 201, 202, 203 },
    matvec_outputs: mv.Count = .one,
    visit_dense: FakeVisit = .{},
    dense_mma: ?FakeMma = null,
    dense_tiled: ?FakeTiled = null,
    fewer_launches: bool,
};

fn expectRef(got: mtl.Buffer, want: mtl.Buffer) !void {
    try t.expect(got.id == want.id);
}

test "six visit projections record six old launches or one fused launch with exact ABI" {
    const p = hostProjections();
    for ([_]usize{ 1, 2, 3, 4, 8, 9, 16, 17, 32 }) |rows| {
        var old = Recorder{};
        var separate = FakeModel{ .fewer_launches = false };
        fwd.encodeVisitProjections(*Recorder, &separate, &old, p, rows);
        try t.expectEqual(@as(usize, 6), old.count);
        var fused = Recorder{};
        var joined = FakeModel{ .fewer_launches = true };
        fwd.encodeVisitProjections(*Recorder, &joined, &fused, p, rows);
        try t.expectEqual(@as(usize, 1), fused.count);
        const variant = dense.VisitDense.variant(@intCast(rows));
        const one = fused.launches[0];
        try t.expect(one.is_visit);
        try t.expectEqual(joined.visit_dense.pipes[variant], one.pipeline);
        var total: usize = 0;
        for (p, 0..) |d, i| {
            const launch = old.launches[i];
            try t.expect(!launch.is_visit);
            try t.expectEqual(separate.dense[variant], launch.pipeline);
            try expectRef(launch.bufs[0], d.input.buf);
            try expectRef(launch.bufs[1], d.weight.buffer);
            try expectRef(launch.bufs[3], d.out.buf);
            try t.expectEqual(d.input.off, launch.offs[0]);
            try t.expectEqual(d.weight.offset, launch.offs[1]);
            try t.expectEqual(d.out.off, launch.offs[3]);
            try t.expectEqual(fwd.DenseArgs{ .rows = @intCast(rows), .n = @intCast(widths[i]), .k = k, .ldy = @intCast(widths[i]) }, launch.dense_args);
            try t.expectEqual(mtl.Size.of(widths[i] / 8, 1, 1), launch.groups);
            try t.expectEqual(mtl.Size.of(256, 1, 1), launch.threads);
            try t.expectEqual(dense.Call{ .rows = @intCast(rows), .n = @intCast(widths[i]), .k = k, .ldy = @intCast(widths[i]) }, one.visit_args.a[i]);
            try expectRef(one.bufs[i + 4], d.weight.buffer);
            try expectRef(one.bufs[i + 10], d.out.buf);
            try t.expectEqual(d.weight.offset, one.offs[i + 4]);
            try t.expectEqual(d.out.off, one.offs[i + 10]);
            if (i < 3) {
                try expectRef(one.bufs[i], d.input.buf);
                try t.expectEqual(d.input.off, one.offs[i]);
            }
            total += widths[i];
        }
        try t.expectEqual(mtl.Size.of(total / 8, 1, 1), one.groups);
        try t.expectEqual(mtl.Size.of(256, 1, 1), one.threads);

        // Planted host control: a one-row Q-weight displacement must change the recorded binding.
        var wrong = Recorder{};
        var bad = p;
        bad[0].weight.offset += k * 2;
        fwd.encodeVisitProjections(*Recorder, &joined, &wrong, bad, rows);
        try t.expectEqual(one.offs[4] + k * 2, wrong.launches[0].offs[4]);
        try t.expect(wrong.launches[0].offs[4] != one.offs[4]);
        for (5..16) |slot| try t.expectEqual(one.offs[slot], wrong.launches[0].offs[slot]);
    }
    var prompted = Recorder{};
    var joined = FakeModel{ .fewer_launches = true };
    fwd.encodeVisitProjections(*Recorder, &joined, &prompted, p, 33);
    try t.expectEqual(@as(usize, 12), prompted.count);
}

test "target visit widths form one exact 8600-row launch" {
    const target = [6]usize{ 3072, 1024, 1024, 384, 24, 3072 };
    var p = hostProjections();
    for (&p, target, 0..) |*d, n, i| d.weight = tensor(dummyBuf(10 + i), 256 + i * 32, n);
    var rec: Recorder = .{};
    var model = FakeModel{ .fewer_launches = true };
    fwd.encodeVisitProjections(*Recorder, &model, &rec, p, 1);
    try t.expectEqual(@as(usize, 1), rec.count);
    try t.expectEqual(mtl.Size.of(1075, 1, 1), rec.launches[0].groups);
    for (target, 0..) |n, i| try t.expectEqual(@as(u32, @intCast(n)), rec.launches[0].visit_args.a[i].n);
}

const GpuModel = struct {
    dense: [6]mtl.Pipeline,
    dense_multi: [3]mtl.Pipeline = undefined,
    matvec_outputs: mv.Count = .one,
    visit_dense: dense.VisitDense,
    dense_mma: ?dense.Mma = null,
    dense_tiled: ?dense.Tiled = null,
    fewer_launches: bool,
};

fn loadGpuModel(device: mtl.Device) !GpuModel {
    const lib = try mtl.Library.fromSource(device, sources.spark25_glue, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
    defer lib.deinit();
    var out: GpuModel = undefined;
    out.matvec_outputs = .one;
    out.dense_mma = try dense.Mma.load(device);
    errdefer if (out.dense_mma) |mma| mma.deinit();
    out.dense_tiled = try dense.Tiled.load(device);
    errdefer if (out.dense_tiled) |tiled| tiled.deinit();
    var made: usize = 0;
    errdefer for (out.dense[0..made]) |pipe| pipe.deinit();
    for ([_]u32{ 1, 2, 4, 8, 16, 32 }, 0..) |rows, i| {
        var name: [32]u8 = undefined;
        out.dense[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrintSentinel(&name, "sp_matvec_{d}", .{rows}, 0), false);
        made += 1;
    }
    out.visit_dense = try dense.VisitDense.load(device);
    return out;
}

fn randomBf16(slice: []u16, rng: std.Random) void {
    for (slice) |*v| v.* = @as(u16, 0x3f00) | (@as(u16, rng.int(u8)) & 0x3f) | (@as(u16, rng.int(u1)) << 15);
}

fn checkRows(device: mtl.Device, queue: mtl.Queue, model: *GpuModel, rows: usize) !void {
    var inputs: [3]mtl.Buffer = undefined;
    var inputs_made: usize = 0;
    defer for (inputs[0..inputs_made]) |buf| buf.deinit();
    const input_offsets = [3]usize{ 64, 96, 128 };
    var prng = std.Random.DefaultPrng.init(0x713fa9 ^ rows);
    const rng = prng.random();
    for (&inputs, input_offsets, 0..) |*buf, off, i| {
        buf.* = try device.buffer(off + rows * k * 2, mtl.ResourceOptions.shared);
        inputs_made += 1;
        const words = buf.slice(u16, off / 2 + rows * k);
        randomBf16(words, rng);
        // Ones in Q and zero/nonzero adjacent Q-weight rows make the planted control deterministic.
        if (i == 0) @memset(words[off / 2 ..], 0x3f80);
        if (i != 0) {
            words[off / 2] = 0x7fc1;
            words[off / 2 + 1] = 0x7f80;
            words[off / 2 + 2] = 0xff80;
        }
    }
    var weights: [6]mtl.Buffer = undefined;
    var weights_made: usize = 0;
    defer for (weights[0..weights_made]) |buf| buf.deinit();
    for (&weights, widths) |*buf, n| {
        buf.* = try device.buffer(guard + (n + 1) * k * 2, mtl.ResourceOptions.shared);
        weights_made += 1;
        randomBf16(buf.slice(u16, guard / 2 + (n + 1) * k), rng);
    }
    const q_words = weights[0].slice(u16, guard / 2 + (widths[0] + 1) * k)[guard / 2 ..];
    @memset(q_words[0..k], 0);
    @memset(q_words[k .. 2 * k], 0x3f80);

    var refs: [6]mtl.Buffer = undefined;
    var got: [6]mtl.Buffer = undefined;
    var wrong: [6]mtl.Buffer = undefined;
    var outputs_made = [3]usize{ 0, 0, 0 };
    defer for ([3][6]mtl.Buffer{ refs, got, wrong }, outputs_made) |array, made| for (array[0..made]) |buf| buf.deinit();
    var p: [6]fwd.VisitProjection = undefined;
    const q = fwd.Ref{ .buf = inputs[0], .off = input_offsets[0] };
    for (0..6) |i| {
        const bytes = rows * widths[i] * 2;
        refs[i] = try device.buffer(bytes, mtl.ResourceOptions.shared);
        outputs_made[0] += 1;
        got[i] = try device.buffer(bytes + 2 * guard, mtl.ResourceOptions.shared);
        outputs_made[1] += 1;
        wrong[i] = try device.buffer(bytes, mtl.ResourceOptions.shared);
        outputs_made[2] += 1;
        @memset(refs[i].slice(u8, bytes), 0xa5);
        @memset(got[i].slice(u8, bytes + 2 * guard), 0xff);
        @memset(wrong[i].slice(u8, bytes), 0xa5);
        p[i] = .{ .weight = tensor(weights[i], guard, widths[i]), .input = if (i < 3) .{ .buf = inputs[i], .off = input_offsets[i] } else q, .out = .{ .buf = refs[i] } };
    }

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    model.fewer_launches = false;
    fwd.encodeVisitProjections(mtl.ComputeEncoder, model, e, p, rows);
    model.fewer_launches = true;
    for (&p, got) |*d, buf| d.out = .{ .buf = buf, .off = guard };
    fwd.encodeVisitProjections(mtl.ComputeEncoder, model, e, p, rows);
    for (&p, wrong) |*d, buf| d.out = .{ .buf = buf };
    p[0].weight.offset += k * 2;
    fwd.encodeVisitProjections(mtl.ComputeEncoder, model, e, p, rows);
    e.end();
    cb.commit();
    cb.wait();
    try t.expect(cb.failure() == null);
    for (0..6) |i| {
        const bytes = rows * widths[i] * 2;
        const raw = got[i].slice(u8, bytes + 2 * guard);
        for (raw[0..guard]) |byte| try t.expectEqual(@as(u8, 0xff), byte);
        for (raw[guard + bytes ..]) |byte| try t.expectEqual(@as(u8, 0xff), byte);
        const got_words = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(raw[guard .. guard + bytes])));
        try t.expectEqualSlices(u16, refs[i].slice(u16, rows * widths[i]), got_words);
    }
    try t.expect(!std.mem.eql(u16, refs[0].slice(u16, rows * widths[0]), wrong[0].slice(u16, rows * widths[0])));
}

test "fused visit projections equal six dispatches with guards and reject a shifted weight row" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var model = try loadGpuModel(device);
    defer for (model.dense) |pipe| pipe.deinit();
    defer model.visit_dense.deinit();
    for ([_]usize{ 1, 2, 3, 4, 8, 9, 16, 17, 32 }) |rows| try checkRows(device, queue, &model, rows);
    defer if (model.dense_mma) |mma| mma.deinit();
    defer if (model.dense_tiled) |tiled| tiled.deinit();
}

test "ordinary projection fallbacks keep the current Call ABI at buffer two" {
    const call = dense.Call{ .rows = 64, .n = 128, .k = 256, .ldy = 128 };
    const input = dense.Ref{ .buf = dummyBuf(1), .off = 16 };
    const weight = dense.Ref{ .buf = dummyBuf(2), .off = 32 };
    const out = dense.Ref{ .buf = dummyBuf(3), .off = 48 };
    for ([_]bool{ false, true }) |tiled| {
        var recorder: Recorder = .{};
        if (tiled) dense.Tiled.encodeLaunch(*Recorder, @as(u32, 77), &recorder, input, weight, out, call) else dense.Mma.encodeLaunch(*Recorder, @as(u32, 77), &recorder, input, weight, out, call);
        try t.expectEqual(@as(usize, 1), recorder.count);
        const launch = recorder.launches[0];
        try t.expect(!launch.is_visit);
        try t.expectEqualDeep(fwd.DenseArgs{ .rows = 64, .n = 128, .k = 256, .ldy = 128 }, launch.dense_args);
        try t.expectEqual(input.buf.id, launch.bufs[0].id);
        try t.expectEqual(weight.buf.id, launch.bufs[1].id);
        try t.expectEqual(out.buf.id, launch.bufs[3].id);
        try t.expectEqual(@as(usize, 48), launch.offs[3]);
    }
}

test "projection explain integration keeps selection and fallback reporting" {
    const p = hostProjections()[0];
    for ([_]bool{ false, true }) |mma| {
        for ([_]bool{ false, true }) |tiled| {
            for ([_]usize{ 1, 7, 8, 15, 16, 32, 33, 64 }) |rows| {
                for ([_]bool{ false, true }) |logging| {
                    explain_core.resetForTest();
                    defer explain_core.resetForTest();
                    explain_core.setEnabledForTest(logging);
                    var model = FakeModel{ .fewer_launches = false, .dense_mma = if (mma) .{ .pipe = 77 } else null, .dense_tiled = if (tiled) .{ .pipe = 88 } else null };
                    var rec = Recorder{};
                    projection.encodeProjection(*Recorder, &model, &rec, p.weight, p.input, p.out, rows);
                    const choice = explain.project(@intCast(rows), @intCast(widths[0]), k, @intCast(widths[0]), mma, tiled, false, null);
                    const want: u32 = switch (choice) {
                        .dense_mma => 77,
                        .dense_tiled => 88,
                        .dense => model.dense[fwd.denseStep(rows).variant],
                    };
                    try t.expectEqual(want, rec.launches[0].pipeline);
                    try t.expectEqual(@as(usize, if (choice == .dense) (rows + 31) / 32 else 1), rec.count);
                    try t.expectEqual(p.weight.offset, rec.launches[0].offs[1]);
                    try t.expectEqual(p.input.off, rec.launches[0].offs[0]);
                    try t.expectEqual(p.out.off, rec.launches[0].offs[3]);
                    var buf: [2048]u8 = undefined;
                    var w = std.Io.Writer.fixed(&buf);
                    _ = explain.project(@intCast(rows), @intCast(widths[0]), k, @intCast(widths[0]), mma, tiled, true, &w);
                    try t.expectEqual(logging, w.buffered().len == 0);
                }
            }
        }
    }
}

test "standalone visit helper skips ordinary explain for fused inputs" {
    const p = hostProjections();
    for ([_]bool{ false, true }) |fewer| {
        for ([_]usize{ 1, 7, 8, 15, 16, 32, 33 }) |rows| {
            explain_core.resetForTest();
            defer explain_core.resetForTest();
            explain_core.setEnabledForTest(true);
            var model = FakeModel{ .fewer_launches = fewer };
            var rec = Recorder{};
            fwd.encodeVisitProjections(*Recorder, &model, &rec, p, rows);
            const fused = fewer and rows <= 32;
            try t.expectEqual(fused, rec.launches[0].is_visit);
            var buf: [2048]u8 = undefined;
            var w = std.Io.Writer.fixed(&buf);
            _ = explain.project(@intCast(rows), @intCast(widths[0]), k, @intCast(widths[0]), false, false, true, &w);
            try t.expectEqual(fused, w.buffered().len > 0);
        }
    }
}

test "projection explain integration keeps shared plan and fused argument layout explicit" {
    try t.expect(dense.Call == @import("dense_plan.zig").Call);
    try t.expectEqual(@as(usize, 16), @sizeOf(dense.Call));
    try t.expectEqual(@as(usize, 96), @sizeOf(dense.VisitArgs));
    inline for (.{ "rows", "n", "k", "ldy" }, 0..) |field, i| {
        try t.expectEqual(i * 4, @offsetOf(dense.Call, field));
    }
}

fn countMainProjection(_: anytype, e: *Recorder, _: @import("model.zig").DenseWeight, _: fwd.Ref, _: fwd.Ref, _: usize) void {
    e.count += 1;
}
fn countMainDense6(_: anytype, e: *Recorder, _: anytype, _: anytype, _: fwd.Ref, _: fwd.Ref, _: usize) void {
    e.count += 1;
}

test "main dense6 routes keep precedence for every row and control setting" {
    const attention_dense = @import("forward_attention_dense.zig");
    const state = @import("state.zig");
    var p = hostProjections();
    var weights: @import("model.zig").LayerWeights = undefined;
    for (&p) |*d| d.weight.shape[1] = state.hidden;
    weights.attn.wq = .{ .bf16 = p[0].weight };
    weights.attn.wk = .{ .bf16 = p[1].weight };
    weights.attn.wv = .{ .bf16 = p[2].weight };
    weights.attn.wr = .{ .bf16 = p[3].weight };
    weights.attn.sink = .{ .bf16 = p[4].weight };
    weights.attn.gate = .{ .bf16 = p[5].weight };
    const scratch = .{ .q_norm = p[0].input.buf, .q_raw = p[0].out.buf, .k_raw = p[1].out.buf, .v_raw = p[2].out.buf, .rel_raw = p[3].out.buf, .sink = p[4].out.buf, .gate = p[5].out.buf };
    for ([_]bool{ false, true }) |mma| {
        for ([_]bool{ false, true }) |tiled| {
            for ([_]bool{ false, true }) |fewer| {
                for (1..34) |rows| {
                    var model = FakeModel{ .fewer_launches = fewer, .dense_mma = if (mma) .{ .pipe = 77 } else null, .dense_tiled = if (tiled) .{ .pipe = 88 } else null };
                    var rec = Recorder{};
                    const own = projection.encodeMissingVisitProjections(*Recorder, &model, &rec, p, rows);
                    const matrix = if (mma) rows >= dense.min_rows else tiled and rows >= dense.tiled_min_rows;
                    try t.expectEqual(fewer and rows <= 32 and matrix, own);
                    if (!own) {
                        try t.expectEqual(@as(usize, 0), rec.count);
                        _ = attention_dense.dispatch(&model, &rec, &weights, &scratch, p[1].input, p[2].input, rows, countMainProjection, countMainDense6);
                    } else try t.expect(rec.launches[0].is_visit);
                    try t.expectEqual(@as(usize, if (own or !matrix) 1 else 6), rec.count);
                }
            }
        }
    }
}

test "Inkling visit fusion is opt-in: unset keeps main's separate projection routes and role gates" {
    const model_file = @import("model.zig");
    try t.expect(!model_file.fewer_launches_default);
    const info = @typeInfo(model_file.Model).@"struct";
    var seen = false;
    inline for (info.field_names, info.field_attrs) |name, attrs| {
        if (comptime std.mem.eql(u8, name, "fewer_launches")) {
            try t.expect(!@as(*const bool, @ptrCast(@alignCast(attrs.default_value_ptr.?))).*);
            seen = true;
        }
    }
    try t.expect(seen);
}
