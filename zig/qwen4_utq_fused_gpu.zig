//! Live Metal check: fused UTQ dispatches write the bits of Qwen4's separate hyper-connection and projection kernels.

const std = @import("std");
const core = @import("core");
const mtl = @import("metal");
const um = core.utq_metal;
const Hc = @import("src/families/qwen4/metal_hc.zig").Kernels(mtl);
const Activation = core.hc_activation_metal_adapter(core.hc_activation, mtl);
const Pointwise = core.hc_pointwise_metal_adapter(core.hc_pointwise, mtl);
const Dense = um.dense.DenseFor(mtl);
const Fused = um.fused.FusedFor(mtl);
const Moe = um.moe.MoeFor(mtl);
const Ref = Dense.Ref;

const hidden = 512;
const streams = 4;
const wide = hidden * streams;
const low = 64;
const rows = 11;

const Gpu = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    made: std.ArrayList(mtl.Buffer) = .empty,
    r: std.Random,

    fn buffer(g: *Gpu, bytes: usize) !Ref {
        const b = try g.device.buffer(bytes, mtl.ResourceOptions.shared);
        @memset(b.contents()[0..bytes], 0xA5);
        try g.made.append(std.testing.allocator, b);
        return .{ .buf = b };
    }

    /// BF16 values around `scale`.
    fn values(g: *Gpu, n: usize, scale: f32) !Ref {
        const out = try g.buffer(n * 2);
        for (out.buf.slice(u16, n)) |*v| v.* = @truncate(@as(u32, @bitCast(g.r.floatNorm(f32) * scale)) >> 16);
        return out;
    }

    fn floats(g: *Gpu, n: usize) !Ref {
        const out = try g.buffer(n * 4);
        for (out.buf.slice(f32, n)) |*v| v.* = 0.01 + g.r.float(f32) * 0.09;
        return out;
    }

    fn random(g: *Gpu, bytes: usize) !Ref {
        const out = try g.buffer(bytes);
        g.r.bytes(out.buf.contents()[0..bytes]);
        return out;
    }

    /// An `int8_gs64` matrix as weight and scale buffers.
    fn int8(g: *Gpu, n: usize, k: usize) ![2]Ref {
        const w = try g.random(n * k);
        for (w.buf.contents()[0 .. n * k]) |*b| b.* = @bitCast(@max(@as(i8, @bitCast(b.*)), -127));
        const s = try g.buffer(n * (k / 64) * 2);
        for (s.buf.slice(f16, n * (k / 64))) |*v| v.* = @floatCast(0.0002 + g.r.float(f32) * 0.001);
        return .{ w, s };
    }

    fn run(g: *Gpu, ctx: anytype, comptime body: fn (@TypeOf(ctx), mtl.ComputeEncoder) anyerror!void) !void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = g.queue.commandBuffer();
        const enc = cb.compute(.serial);
        try body(ctx, enc);
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |_| return error.MetalCommandFailed;
    }
};

fn same(got: Ref, want: Ref, n: usize, what: []const u8) !void {
    var wrong: usize = 0;
    var bad: usize = 0;
    for (got.buf.slice(u16, n), want.buf.slice(u16, n)) |a, b| {
        wrong += @intFromBool(a != b);
        bad += @intFromBool(b == 0xA5A5 or (b & 0x7fff) > 0x7f80);
    }
    if (wrong == 0 and bad == 0) return;
    std.debug.print("{s}: {d} of {d} values differ, {d} reference values are unwritten or NaN\n", .{ what, wrong, n, bad });
    return error.UtqFusedMismatch;
}

fn view(comptime V: type, r: Ref, bytes: usize) V {
    return .{ .buffer = r.buf, .offset = r.off, .len = bytes };
}

fn open(r: std.Random) !Gpu {
    const device = mtl.Device.init() catch |err| switch (err) {
        error.NoDevice => return error.SkipZigTest,
        else => return err,
    };
    return .{ .device = device, .queue = try device.queue(), .r = r };
}

fn close(g: *Gpu) void {
    for (g.made.items) |b| b.deinit();
    g.made.deinit(std.testing.allocator);
    g.queue.deinit();
    g.device.deinit();
}

test "Qwen4 UTQ fused gpu: the boundary matches writeback, norm, down, inject, up and mix" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xb0b);
    var g = try open(prng.random());
    defer close(&g);
    const sources = struct {
        const body = @embedFile("kernels/metal/core/weight_only.h");
        const activation = @embedFile("kernels/metal/core/hc_activation.h");
        const act = @embedFile("kernels/metal/core/hc_activation.metal");
        const pointwise = @embedFile("kernels/metal/core/hc_pointwise.metal");
    };
    var hc = try Hc.load(a, g.device, .{ .hidden = hidden, .streams = streams });
    defer hc.deinit();
    const act_text = try Activation.source(a, sources.body, sources.activation, sources.act, false);
    defer a.free(act_text);
    var activation = try Activation.Kernels.load(g.device, act_text, false);
    defer activation.deinit();
    const point_text = try Pointwise.source(a, sources.body, sources.activation, sources.pointwise, false);
    defer a.free(point_text);
    var pointwise = try Pointwise.Kernels.load(g.device, point_text, false);
    defer pointwise.deinit();
    var dense = try Dense.load(a, g.device, &.{});
    defer dense.deinit();
    var fused = try Fused.load(a, g.device, &.{});
    defer fused.deinit();

    const down = try g.int8(low, wide);
    const inject = try g.int8(streams, wide);
    const up = try g.int8(wide, low);
    const norm = try g.floats(wide);
    const branch = try g.values(rows * hidden, 2);
    const gates = try g.values(rows * streams, 1);
    const h0 = try g.values(rows * wide, 3);
    const eps: f32 = 1e-6;
    for ([_]core.hc_pointwise.Rounding{ .native, .hf }) |rounding| {
        const names = .{ "h", "normed", "low", "inject", "mixed" };
        const sizes = [_]usize{ rows * wide, rows * wide, rows * low, rows * streams, rows * hidden };
        var want: [5]Ref = undefined;
        for (&want, sizes) |*w, n| w.* = try g.buffer(n * 2);
        const sums = try g.buffer(rows * hidden / 32 * 4 * streams);
        const raw = [_]Ref{ try g.buffer(rows * low * 2), try g.buffer(rows * streams * 2), try g.buffer(rows * wide * 2) };
        const Separate = struct { hc: *Hc, act: *Activation.Kernels, point: *Pointwise.Kernels, dense: *Dense, down: [2]Ref, inject: [2]Ref, up: [2]Ref, norm: Ref, branch: Ref, gates: Ref, h0: Ref, want: [5]Ref, sums: Ref, raw: [3]Ref, rounding: core.hc_pointwise.Rounding };
        try g.run(Separate{ .hc = &hc, .act = &activation, .point = &pointwise, .dense = &dense, .down = down, .inject = inject, .up = up, .norm = norm, .branch = branch, .gates = gates, .h0 = h0, .want = want, .sums = sums, .raw = raw, .rounding = rounding }, struct {
            fn body(s: Separate, enc: mtl.ComputeEncoder) !void {
                const h, const normed, const lo, const inj, const mixed = s.want;
                try s.point.encode(enc, .{ .rows = rows, .hidden = hidden, .streams = streams, .op = .branch, .round_mid = s.rounding }, .{ view(Pointwise.View, s.h0, rows * wide * 2), view(Pointwise.View, s.branch, rows * hidden * 2), view(Pointwise.View, s.gates, rows * streams * 2), view(Pointwise.View, h, rows * wide * 2) });
                const V = Hc.View;
                const sum_bytes = rows * hidden / 256 * streams * 4;
                try s.hc.encode(enc, .sum, .{ .rows = rows, .eps = eps }, &.{ view(V, h, rows * wide * 2), view(V, s.sums, sum_bytes) });
                try s.hc.encode(enc, .norm, .{ .rows = rows, .eps = eps }, &.{ view(V, h, rows * wide * 2), view(V, s.sums, sum_bytes), view(V, s.norm, wide * 4), view(V, normed, rows * wide * 2) });
                const aux = um.dense.makeAuxArgs;
                s.dense.encodeAux(enc, .int8_gs64, s.down[0], s.down[1], normed, s.raw[0], try aux(.int8_gs64, low, wide, rows, low));
                try s.act.encode(enc, .{ .rows = rows, .cols = low, .streams = streams, .injection = 0 }, view(Activation.View, s.raw[0], rows * low * 2), view(Activation.View, lo, rows * low * 2));
                s.dense.encodeAux(enc, .int8_gs64, s.inject[0], s.inject[1], normed, s.raw[1], try aux(.int8_gs64, streams, wide, rows, streams));
                try s.act.encode(enc, .{ .rows = rows, .cols = streams, .streams = streams, .injection = 1 }, view(Activation.View, s.raw[1], rows * streams * 2), view(Activation.View, inj, rows * streams * 2));
                s.dense.encodeAux(enc, .int8_gs64, s.up[0], s.up[1], lo, s.raw[2], try aux(.int8_gs64, wide, low, rows, wide));
                try s.hc.encode(enc, .mix, .{ .rows = rows }, &.{ view(V, s.raw[2], rows * wide * 2), view(V, normed, rows * wide * 2), view(V, mixed, rows * hidden * 2) });
            }
        }.body);
        const args: um.fused.HcArgs = .{ .hidden = hidden, .streams = streams, .low = low, .round_mid = @intFromBool(rounding == .hf), .branch = 0, .eps = eps };
        for ([_]um.dense.Shape{ .narrow, .quick }) |shape| {
            var got: [5]Ref = undefined;
            for (&got, sizes) |*w, n| w.* = try g.buffer(n * 2);
            @memcpy(got[0].buf.contents()[0 .. rows * wide * 2], h0.buf.contents()[0 .. rows * wide * 2]);
            const again = try g.buffer(rows * wide * 2);
            const slots = [_]Fused.Slot{
                .{ .kind = .int8_gs64, .w = down[0], .s = down[1], .n = low, .y = got[2], .y_stride = low, .act = .silu },
                .{ .kind = .int8_gs64, .w = inject[0], .s = inject[1], .n = streams, .y = got[3], .y_stride = streams, .act = .inject },
            };
            const One = struct { f: *Fused, args: um.fused.HcArgs, got: [5]Ref, again: Ref, branch: Ref, gates: Ref, norm: Ref, slots: [2]Fused.Slot, up: [2]Ref, shape: um.dense.Shape };
            try g.run(One{ .f = &fused, .args = args, .got = got, .again = again, .branch = branch, .gates = gates, .norm = norm, .slots = slots, .up = up, .shape = shape }, struct {
                fn body(s: One, enc: mtl.ComputeEncoder) !void {
                    try s.f.encodeEnter(enc, s.args, s.got[0], .{ s.branch, s.gates }, s.norm, s.got[1], rows);
                    try s.f.encodeEnter(enc, s.args, s.got[0], null, s.norm, s.again, rows);
                    try s.f.encodeMulti(enc, &s.slots, s.got[1], s.norm, wide, rows, streams, s.shape, null);
                    try s.f.encodeUpMix(enc, s.args, s.up[0], s.up[1], s.got[2], s.got[1], s.got[4], rows);
                }
            }.body);
            inline for (names, 0..) |name, i| try same(got[i], want[i], sizes[i], name);
            try same(again, want[1], rows * wide, "norm without a branch");
        }
    }
}

test "Qwen4 UTQ fused gpu: packed trellis and BF16 matrices match their separate projections" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xcab);
    var g = try open(prng.random());
    defer close(&g);
    const lut = try g.buffer(core.utq.luts.blob_bytes);
    @memcpy(lut.buf.contents()[0..core.utq.luts.blob_bytes], core.utq.luts.canonical_blob);
    const k = 384;
    for ([_]um.dense.Code{ .{ .bpw_x2 = 10, .cb = .gauss1024_i8 }, .{ .bpw_x2 = 5, .cb = .gauss128_i8 } }) |code| {
        var dense = try Dense.load(a, g.device, &.{code});
        defer dense.deinit();
        var fused = try Fused.load(a, g.device, &.{code});
        defer fused.deinit();
        const n_cb = k / 8;
        const signs = try g.random(n_cb);
        const ns = [_]usize{ 96, 40, 33, 1 };
        const stride = 170;
        const x = try g.values(rows * k, 1.5);
        const want = try g.buffer(rows * stride * 2);
        var mats: [2]Dense.Matrix = undefined;
        for (&mats, ns[0..2]) |*m, n| {
            const n_rt = (n + 31) / 32;
            m.* = .{ .words = try g.random(n_rt * n_cb * core.utq.format.tileWords(code.bpw_x2) * 4), .scales = try g.floats(n_rt * 32), .signs = signs, .code = code, .n_rt = n_rt, .n_cb = n_cb, .eff_n = n, .eff_k = k };
        }
        const plain = [_]Ref{ try g.values(33 * k, 0.05), try g.values(k, 0.05) };
        const rot = try g.buffer(try um.dense.rotBytes(k, rows));
        const Separate = struct { d: *Dense, mats: [2]Dense.Matrix, plain: [2]Ref, x: Ref, y: Ref, lut: Ref, rot: Ref };
        try g.run(Separate{ .d = &dense, .mats = mats, .plain = plain, .x = x, .y = want, .lut = lut, .rot = rot }, struct {
            fn body(s: Separate, enc: mtl.ComputeEncoder) !void {
                try s.d.encode(enc, s.mats[0], s.lut, s.x, s.y, rows, stride, s.rot);
                try s.d.encode(enc, s.mats[1], s.lut, s.x, .{ .buf = s.y.buf, .off = 96 * 2 }, rows, stride, s.rot);
                s.d.encodeAux(enc, .bf16, s.plain[0], s.plain[0], s.x, .{ .buf = s.y.buf, .off = 136 * 2 }, try um.dense.makeAuxArgs(.bf16, 33, k, rows, stride));
                s.d.encodeAux(enc, .bf16, s.plain[1], s.plain[1], s.x, .{ .buf = s.y.buf, .off = 169 * 2 }, try um.dense.makeAuxArgs(.bf16, 1, k, rows, stride));
            }
        }.body);
        for ([_]um.dense.Shape{ .narrow, .quick }) |shape| {
            const got = try g.buffer(rows * stride * 2);
            var slots: [4]Fused.Slot = undefined;
            var col: usize = 0;
            for (&slots, ns, 0..) |*s, n, i| {
                const y: Ref = .{ .buf = got.buf, .off = col * 2 };
                s.* = if (i < 2)
                    .{ .kind = .trellis, .w = mats[i].words, .s = mats[i].scales, .signs = signs, .code = code, .n = n, .y = y, .y_stride = stride }
                else
                    .{ .kind = .bf16, .w = plain[i - 2], .s = plain[i - 2], .n = n, .y = y, .y_stride = stride };
                col += n;
            }
            const One = struct { f: *Fused, d: *Dense, m: Dense.Matrix, slots: [4]Fused.Slot, x: Ref, lut: Ref, rot: Ref, shape: um.dense.Shape };
            try g.run(One{ .f = &fused, .d = &dense, .m = mats[0], .slots = slots, .x = x, .lut = lut, .rot = rot, .shape = shape }, struct {
                fn body(s: One, enc: mtl.ComputeEncoder) !void {
                    try s.d.rotate(enc, s.m, s.x, s.rot, rows);
                    try s.f.encodeMulti(enc, &s.slots, s.x, s.lut, k, rows, 1, s.shape, s.rot);
                }
            }.body);
            try same(got, want, rows * stride, @tagName(shape));
        }
    }
}

test "Qwen4 UTQ fused gpu: a shared expert's gate and up in one dispatch match two projections and the dense SwiGLU" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5e1);
    var g = try open(prng.random());
    defer close(&g);
    const code: um.dense.Code = .{ .bpw_x2 = 6, .cb = .gauss128_i8 };
    const inter = 2048;
    const many = 64;
    const shape: um.moe.Shape = .{ .experts = 1, .top_k = 1, .hidden = hidden, .inter = inter };
    var hc = try Hc.load(a, g.device, .{ .hidden = hidden, .streams = streams });
    defer hc.deinit();
    var dense = try Dense.load(a, g.device, &.{code});
    defer dense.deinit();
    var moe = try Moe.load(a, g.device);
    defer moe.deinit();
    const lut = try g.buffer(core.utq.luts.blob_bytes);
    @memcpy(lut.buf.contents()[0..core.utq.luts.blob_bytes], core.utq.luts.canonical_blob);
    const signs = try g.random(hidden / 8);
    var parts: [3]Moe.Experts = undefined;
    var mats: [2]Dense.Matrix = undefined;
    for (&parts, [_]usize{ inter, inter, hidden }, [_]usize{ hidden, hidden, inter }, 0..) |*q, n, k, i| {
        const words = try g.random(n / 32 * (k / 8) * core.utq.format.tileWords(code.bpw_x2) * 4);
        q.* = .{ .words = words, .scales = try g.floats(n), .signs = if (i < 2) signs else try g.random(k / 8), .code = code };
        if (i < 2) mats[i] = .{ .words = words, .scales = q.scales, .signs = signs, .code = code, .n_rt = n / 32, .n_cb = k / 8, .eff_n = n, .eff_k = k };
    }
    const layer: Moe.Layer = .{ .gate = parts[0], .up = parts[1], .down = parts[2] };
    try moe.prepare(g.device, layer);
    const x = try g.values(many * hidden, 0.7);
    const bytes = many * inter * 2;
    const all = .{ .hc = &hc, .dense = &dense, .moe = &moe, .mats = mats, .layer = layer, .shape = shape, .x = x, .lut = lut, .rot = try g.buffer(try um.dense.rotBytes(hidden, many)), .gate = try g.buffer(bytes), .up = try g.buffer(bytes), .want = try g.buffer(bytes), .got = try g.buffer(bytes), .picks = try g.buffer(many * 4) };
    try g.run(all, struct {
        fn body(s: @TypeOf(all), enc: mtl.ComputeEncoder) !void {
            try s.dense.encode(enc, s.mats[0], s.lut, s.x, s.gate, many, inter, s.rot);
            try s.dense.encode(enc, s.mats[1], s.lut, s.x, s.up, many, inter, s.rot);
            try s.hc.encode(enc, .act, .{ .rows = many, .width = inter }, &.{ view(Hc.View, s.gate, bytes), view(Hc.View, s.up, bytes), view(Hc.View, s.want, bytes) });
            try s.moe.gateUpRows(enc, s.layer, s.shape, .{ .x = s.x, .picks = s.picks, .acts = s.got, .out = s.got, .lut = s.lut }, many);
        }
    }.body);
    try same(all.got, all.want, many * inter, "shared expert activations");
}
