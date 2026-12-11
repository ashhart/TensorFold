//! Live Metal parity gate: the 4-bit fused and tg32 kernels return the bits their 8-bit forms do on equal weights.
const std = @import("std");
const mtl = @import("metal");
const wo = @import("core").weight_only;
const fused = @import("../../src/families/qwen4/metal_fused.zig");
const tg32 = @import("../../src/families/qwen4/metal_tg32.zig");

const F = fused.Kernels(mtl);
const V = F.View;

fn bf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

/// An n x k matrix as 8-bit codes (one byte a weight, values 0 .. 15) and the same codes packed two a byte.
const Matrix = struct {
    w8: mtl.Buffer,
    w4: mtl.Buffer,
    s: mtl.Buffer,
    b: mtl.Buffer,
    n: usize,
    k: usize,
    fn init(device: mtl.Device, rng: std.Random, n: usize, k: usize) !Matrix {
        const opts = mtl.ResourceOptions.shared;
        const m: Matrix = .{ .w8 = try device.buffer(n * k, opts), .w4 = try device.buffer(n * k / 2, opts), .s = try device.buffer(n * k / 64 * 2, opts), .b = try device.buffer(n * k / 64 * 2, opts), .n = n, .k = k };
        const w8 = m.w8.slice(u8, n * k);
        for (w8) |*c| c.* = rng.int(u4);
        const w4 = m.w4.slice(u8, n * k / 2);
        for (w4, 0..) |*c, i| c.* = w8[2 * i] | (w8[2 * i + 1] << 4);
        for (m.s.slice(u16, n * k / 64)) |*v| v.* = bf16((0.5 + rng.float(f32)) * 0.01);
        for (m.b.slice(u16, n * k / 64)) |*v| v.* = bf16((rng.float(f32) - 0.5) * 0.08);
        return m;
    }
    fn deinit(m: Matrix) void {
        m.w8.deinit();
        m.w4.deinit();
        m.s.deinit();
        m.b.deinit();
    }
    fn params(m: Matrix, rows: usize, four: bool) wo.Params {
        return .{ .rows = @intCast(rows), .n = @intCast(m.n), .k = @intCast(m.k), .format = if (four) .mlx4 else .mlx8, .group = 64, .scale_kind = .bf16 };
    }
    fn w(m: Matrix, four: bool) V {
        return if (four) .{ .buffer = m.w4, .len = m.n * m.k / 2 } else .{ .buffer = m.w8, .len = m.n * m.k };
    }
    fn sv(m: Matrix) V {
        return .{ .buffer = m.s, .len = m.n * m.k / 64 * 2 };
    }
    fn bv(m: Matrix) V {
        return .{ .buffer = m.b, .len = m.n * m.k / 64 * 2 };
    }
};

fn bufBf16(device: mtl.Device, rng: std.Random, len: usize, scale: f32) !mtl.Buffer {
    const b = try device.buffer(len * 2, mtl.ResourceOptions.shared);
    for (b.slice(u16, len)) |*v| v.* = bf16((rng.float(f32) * 2 - 1) * scale);
    return b;
}
fn out(device: mtl.Device, len: usize) !mtl.Buffer {
    const b = try device.buffer(len * 2, mtl.ResourceOptions.shared);
    @memset(b.slice(u16, len), 0xA5A5);
    return b;
}
fn view(b: mtl.Buffer, len: usize) V {
    return .{ .buffer = b, .len = len * 2 };
}

test "Qwen4 Metal fused kernels: the 4-bit builds (the loop and the lane-per-group form) return the 8-bit kernels' bits for the same weights" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const hidden: usize = 256;
    const streams: usize = 4;
    const wide = hidden * streams;
    const low_n: usize = 256; // the mixer's low rank
    const inter: usize = 512; // the shared expert's width
    var k = try F.load(a, device, hidden, streams);
    defer k.deinit();
    try k.loadFour(a);
    var t = try tg32.Kernels(mtl).load(a, device);
    defer t.deinit();
    var prng = std.Random.DefaultPrng.init(0x2026_1211_0004_f05e);
    const rng = prng.random();

    const down = try Matrix.init(device, rng, low_n, wide);
    defer down.deinit();
    const up = try Matrix.init(device, rng, wide, low_n);
    defer up.deinit();
    const gate = try Matrix.init(device, rng, inter, hidden);
    defer gate.deinit();
    const upx = try Matrix.init(device, rng, inter, hidden);
    defer upx.deinit();
    const inject = try bufBf16(device, rng, streams * wide, 0.05);
    defer inject.deinit();
    const inject_p: wo.Params = .{ .rows = 1, .n = @intCast(streams), .k = @intCast(wide), .format = .bf16, .group = 64, .scale_kind = .bf16 };

    for ([_]usize{ 1, 2 }) |rows| {
        const x_wide = try bufBf16(device, rng, rows * wide, 1.0);
        defer x_wide.deinit();
        const x_low = try bufBf16(device, rng, rows * low_n, 1.0);
        defer x_low.deinit();
        const x_hid = try bufBf16(device, rng, rows * hidden, 1.0);
        defer x_hid.deinit();
        const normed = try bufBf16(device, rng, rows * wide, 1.0);
        defer normed.deinit();
        // [0] 8-bit, [1] 4-bit, [2] 4-bit lane-per-group form (TF_QWEN4_GEMV4_LANES) of.
        var o: [3][7]mtl.Buffer = undefined;
        const lens = [7]usize{ rows * low_n, rows * streams, rows * low_n, rows * streams, rows * hidden, rows * inter, rows * low_n };
        for (&o) |*set| for (set, lens) |*b, len| {
            b.* = try out(device, len);
        };
        defer for (o) |set| for (set) |b| b.deinit();
        defer tg32.force_lanes = null;
        for ([_]bool{ false, true, true }, 0..) |four, i| {
            tg32.force_lanes = i == 2;
            const cmd = queue.commandBuffer();
            const enc = cmd.compute(.serial);
            const set = o[i];
            try k.encodeDownInject(enc, rows, view(x_wide, rows * wide), down.w(four), down.sv(), down.bv(), down.params(rows, four), view(set[0], lens[0]), view(inject, streams * wide), inject_p, view(set[1], lens[1]));
            // the deep form, bound as encodeDownInject binds it
            {
                var pd = down.params(rows, four);
                pd.rows = @intCast(rows);
                pd.reserved0 = @intFromBool(i == 2);
                var pi = inject_p;
                pi.rows = @intCast(rows);
                const groups = (low_n + 3) / 4;
                const f: fused.DownInject = .{ .streams = @intCast(streams), .down_groups = @intCast(groups), .inject = 1 };
                enc.setPipeline(if (four) k.four.?.down_inject_deep else k.down_inject_deep);
                const dw = down.w(four);
                for ([_]V{ view(x_wide, rows * wide), dw, down.sv(), down.bv(), view(set[2], lens[2]) }, 0..) |v, at| enc.setBuffer(v.buffer, v.offset, at);
                enc.setBytes(std.mem.asBytes(&pd), 5);
                enc.setBuffer(inject, 0, 6);
                enc.setBuffer(set[3], 0, 7);
                enc.setBytes(std.mem.asBytes(&pi), 8);
                enc.setBytes(std.mem.asBytes(&f), 9);
                enc.dispatchGroups(mtl.Size.of(groups + streams, rows, 1), mtl.Size.of(256, 1, 1));
                enc.barrier();
            }
            try std.testing.expect(k.upMixFits(up.params(rows, four)));
            try k.encodeUpMix(enc, rows, view(x_low, rows * low_n), up.w(four), up.sv(), up.bv(), up.params(rows, four), view(normed, rows * wide), view(set[4], lens[4]));
            try std.testing.expect(k.gateUpFits(gate.params(rows, four), upx.params(rows, four)));
            try k.encodeGateUpAct(enc, rows, view(x_hid, rows * hidden), gate.params(rows, four), gate.w(four), gate.sv(), gate.bv(), upx.params(rows, four), upx.w(four), upx.sv(), upx.bv(), view(set[5], lens[5]));
            const TV = tg32.Kernels(mtl).View;
            const tv = struct {
                fn of(v: V) TV {
                    return .{ .buffer = v.buffer, .offset = v.offset, .len = v.len };
                }
            }.of;
            try std.testing.expect(try t.project(enc, down.params(rows, four), tv(view(x_wide, rows * wide)), tv(down.w(four)), tv(down.sv()), tv(down.bv()), tv(view(set[6], lens[6])), rows == 2));
            enc.end();
            cmd.commit();
            cmd.wait();
        }
        for (o[0], o[1], o[2], lens) |e, f, l, len| {
            const want = e.slice(u16, len);
            try std.testing.expect(want[0] != 0xA5A5);
            try std.testing.expectEqualSlices(u16, want, f.slice(u16, len));
            try std.testing.expectEqualSlices(u16, want, l.slice(u16, len));
        }
        // the deep form's values are the plain form's
        try std.testing.expectEqualSlices(u16, o[1][0].slice(u16, lens[0]), o[1][2].slice(u16, lens[2]));
        try std.testing.expectEqualSlices(u16, o[2][0].slice(u16, lens[0]), o[2][2].slice(u16, lens[2]));
    }
}
