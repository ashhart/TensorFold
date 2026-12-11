//! TF_WO_* unset: encode returns the maintained kernel's bits (BF16, MLX8, MLX4); prints the lossy SG forms' distance.
const std = @import("std");
const mtl = @import("metal");
const wo = @import("../../src/core/weight_only.zig");
const Adapter = @import("../../src/core/weight_only_metal_impl.zig").Adapter(wo, mtl);

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

const switches = [_][*:0]const u8{ "TF_WO_BF16_FAST", "TF_WO_BF16_SG", "TF_WO_BF16_TILED", "TF_WO_MLX8_FAST", "TF_WO_MLX8_TILED", "TF_WO_MLX8_SG", "TF_WO_MLX8_SG64" };

fn clear() void {
    for (switches) |name| _ = unsetenv(name);
}

fn bf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn float(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

const Case = struct {
    format: wo.Format,
    n: usize,
    k: usize,
    rows: usize,
    fast: [*:0]const u8,
    lossy: []const [*:0]const u8,
};

fn run(kernels: *Adapter.Kernels, queue: mtl.Queue, device: mtl.Device, rng: std.Random, c: Case) !void {
    const opts = mtl.ResourceOptions.shared;
    const groups = c.k / 64;
    const w_bytes = switch (c.format) {
        .bf16 => c.n * c.k * 2,
        .mlx8 => c.n * c.k,
        else => c.n * c.k / 2,
    };
    const w = try device.buffer(w_bytes, opts);
    defer w.deinit();
    if (c.format == .bf16) {
        for (w.slice(u16, c.n * c.k)) |*v| v.* = bf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
    } else rng.bytes(w.slice(u8, w_bytes));
    const s = try device.buffer(@max(16, c.n * groups * 2), opts);
    defer s.deinit();
    const b = try device.buffer(@max(16, c.n * groups * 2), opts);
    defer b.deinit();
    for (s.slice(u16, c.n * groups)) |*v| v.* = bf16(rng.float(f32) * 0.02);
    for (b.slice(u16, c.n * groups)) |*v| v.* = bf16((rng.float(f32) * 2.0 - 1.0) * 0.01);
    const x = try device.buffer(c.rows * c.k * 2, opts);
    defer x.deinit();
    for (x.slice(u16, c.rows * c.k)) |*v| v.* = bf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
    const out_bytes = c.rows * c.n * 2;
    var outs: [4]mtl.Buffer = undefined;
    for (&outs, 0..) |*o, i| {
        o.* = try device.buffer(out_bytes, opts);
        @memset(o.slice(u8, out_bytes), @intCast(0x11 * (i + 1)));
    }
    defer for (outs) |o| o.deinit();
    const p: wo.Params = .{ .rows = @intCast(c.rows), .n = @intCast(c.n), .k = @intCast(c.k), .format = c.format, .group = 64, .scale_kind = .bf16 };
    const xv: Adapter.View = .{ .buffer = x, .len = c.rows * c.k * 2 };
    const wv: Adapter.View = .{ .buffer = w, .len = w_bytes };
    const sv: Adapter.View = .{ .buffer = s, .len = if (c.format == .bf16) 0 else c.n * groups * 2 };
    const bv: Adapter.View = .{ .buffer = b, .len = if (c.format == .bf16) 0 else c.n * groups * 2 };
    const view = struct {
        fn of(o: mtl.Buffer, len: usize) Adapter.View {
            return .{ .buffer = o, .len = len };
        }
    }.of;

    const cmd = queue.commandBuffer();
    const enc = cmd.compute(.serial);
    clear();
    _ = setenv(c.fast, "0", 1);
    try kernels.encode(enc, p, xv, wv, sv, bv, view(outs[0], out_bytes)); // the maintained kernel
    clear();
    try kernels.encode(enc, p, xv, wv, sv, bv, view(outs[1], out_bytes)); // every switch unset
    for (c.lossy) |name| _ = setenv(name, "1", 1);
    try kernels.encode(enc, p, xv, wv, sv, bv, view(outs[2], out_bytes)); // lossy switches without their FAST switch
    _ = setenv(c.fast, "1", 1);
    try kernels.encode(enc, p, xv, wv, sv, bv, view(outs[3], out_bytes)); // the opt-in lossy form
    enc.end();
    cmd.commit();
    cmd.wait();
    clear();

    const want = outs[0].slice(u16, c.rows * c.n);
    try std.testing.expectEqualSlices(u16, want, outs[1].slice(u16, c.rows * c.n));
    try std.testing.expectEqualSlices(u16, want, outs[2].slice(u16, c.rows * c.n));
    if (c.lossy.len != 0) {
        var worst: f32 = 0;
        var scale: f32 = 0;
        var differ: usize = 0;
        for (want, outs[3].slice(u16, c.rows * c.n)) |r, l| {
            worst = @max(worst, @abs(float(r) - float(l)));
            scale = @max(scale, @abs(float(r)));
            differ += @intFromBool(r != l);
        }
        std.debug.print("WO_LOSSY {s} n={d} k={d} rows={d} {s}: {d}/{d} outputs differ, max |diff| {e:.3} = {e:.3} of max |out|\n", .{ @tagName(c.format), c.n, c.k, c.rows, std.mem.span(c.lossy[c.lossy.len - 1]), differ, want.len, worst, worst / scale });
    }
}

test "weight-only switches unset: the maintained kernel's bits for BF16, MLX8 and MLX4 (and the lossy SG forms' distance)" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const text = try Adapter.source(a, @embedFile("../../kernels/metal/core/weight_only.h"), @embedFile("../../kernels/metal/core/weight_only.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast_math.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast.metal") ++ @embedFile("../../kernels/metal/core/weight_only_argmax.metal") ++ @embedFile("../../kernels/metal/core/weight_only_gemv.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg.metal") ++ @embedFile("../../kernels/metal/core/weight_only_gemv4.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg4.metal"), false);
    defer a.free(text);
    var kernels = try Adapter.Kernels.load(device, text, false);
    defer kernels.deinit();
    var prng = std.Random.DefaultPrng.init(0x7f_57_0ff);
    const rng = prng.random();
    const bf16_sg = [_][*:0]const u8{"TF_WO_BF16_SG"};
    const mlx8_sg = [_][*:0]const u8{"TF_WO_MLX8_SG"};
    const mlx8_sg64 = [_][*:0]const u8{ "TF_WO_MLX8_SG", "TF_WO_MLX8_SG64" };
    for ([_]usize{ 1, 4, 16, 32, 64 }) |rows| {
        try run(&kernels, queue, device, rng, .{ .format = .bf16, .n = 512, .k = 2048, .rows = rows, .fast = "TF_WO_BF16_FAST", .lossy = &bf16_sg });
        try run(&kernels, queue, device, rng, .{ .format = .mlx8, .n = 512, .k = 2048, .rows = rows, .fast = "TF_WO_MLX8_FAST", .lossy = if (rows >= 64) &mlx8_sg64 else &mlx8_sg });
        try run(&kernels, queue, device, rng, .{ .format = .mlx4, .n = 512, .k = 2048, .rows = rows, .fast = "TF_WO_MLX8_FAST", .lossy = if (rows >= 64) &mlx8_sg64 else &mlx8_sg });
    }
}
