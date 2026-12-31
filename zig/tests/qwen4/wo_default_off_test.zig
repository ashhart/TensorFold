//! TF_WO_* on Metal: unset equals main, FAST/TILED arms equal it bit for bit, SG arms print their distance.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const wo = @import("../../src/core/weight_only.zig");
const Adapter = @import("../../src/core/weight_only_metal_impl.zig").Adapter(wo, mtl);

const c_env = if (builtin.os.tag == .windows) struct {
    fn unsetenv(_: [*:0]const u8) c_int {
        unreachable;
    }
} else struct {
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
};

const switches = [_][*:0]const u8{ "TF_WO_BF16_FAST", "TF_WO_BF16_SG", "TF_WO_BF16_TILED", "TF_WO_MLX8_FAST", "TF_WO_MLX8_TILED", "TF_WO_MLX8_SG", "TF_WO_MLX8_SG64", "TF_WO_MLX8_DEEPK_4R" };

fn bf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn float(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// Each arm is its own kernel set, built for one fixed policy: nothing changes after construction.
const Arm = struct { name: []const u8, policy: Adapter.Policy, exact: bool, opt_in: bool };
const arms = [_]Arm{
    .{ .name = "main", .policy = .{}, .exact = true, .opt_in = false },
    .{ .name = "sg without fast", .policy = .{ .bf16_sg = true, .affine_sg = true, .affine_sg64 = true, .affine_deepk_4r = true }, .exact = true, .opt_in = false },
    .{ .name = "fast tiled", .policy = .{ .bf16_fast = true, .affine_fast = true }, .exact = true, .opt_in = true },
    .{ .name = "fast deepk 4r", .policy = .{ .bf16_fast = true, .affine_fast = true, .affine_deepk_4r = true }, .exact = true, .opt_in = true },
    .{ .name = "fast untiled", .policy = .{ .bf16_fast = true, .bf16_tiled = false, .affine_fast = true, .affine_tiled = false }, .exact = true, .opt_in = true },
    .{ .name = "fast sg", .policy = .{ .bf16_fast = true, .bf16_sg = true, .affine_fast = true, .affine_sg = true }, .exact = false, .opt_in = true },
    .{ .name = "fast sg64", .policy = .{ .bf16_fast = true, .bf16_sg = true, .affine_fast = true, .affine_sg = true, .affine_sg64 = true }, .exact = false, .opt_in = true },
};

fn load(device: mtl.Device, a: std.mem.Allocator, policy: Adapter.Policy) !Adapter.Kernels {
    const main_text = @embedFile("../../kernels/metal/core/weight_only.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast_math.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast.metal") ++ @embedFile("../../kernels/metal/core/weight_only_argmax.metal");
    const opt = @embedFile("../../kernels/metal/core/weight_only_gemv.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg.metal") ++ @embedFile("../../kernels/metal/core/weight_only_gemv4.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg4.metal");
    const text = try Adapter.source(a, @embedFile("../../kernels/metal/core/weight_only.h"), if (policy.any()) main_text ++ opt else main_text, false);
    defer a.free(text);
    return Adapter.Kernels.loadWithOptions(device, text, false, .{ .wo = policy });
}

const Case = struct { format: wo.Format, n: usize, k: usize, rows: usize };

fn sgKind(k: Adapter.Kind) bool {
    return switch (k) {
        .bf16_gemm_sg, .bf16_gemm_sg32, .mlx8_gemm_sg, .mlx8_gemm_sg32, .mlx8_gemm_sg64, .mlx4_gemm_sg, .mlx4_gemm_sg32, .mlx4_gemm_sg64 => true,
        else => false,
    };
}

fn run(kernels: []Adapter.Kernels, queue: mtl.Queue, device: mtl.Device, rng: std.Random, c: Case) !void {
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
    var outs: [arms.len]mtl.Buffer = undefined;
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

    const cmd = queue.commandBuffer();
    const enc = cmd.compute(.serial);
    for (kernels, outs) |*k, o| try k.encode(enc, p, xv, wv, sv, bv, .{ .buffer = o, .len = out_bytes });
    enc.end();
    cmd.commit();
    cmd.wait();

    const want = outs[0].slice(u16, c.rows * c.n);
    for (arms, kernels, outs) |arm, *k, o| {
        const picked = try k.selection(p, xv, wv, sv, bv, .{ .buffer = o, .len = out_bytes });
        // An arm that fell back to the maintained kernel would pass an output-only check without testing anything.
        try std.testing.expectEqual(arm.opt_in, picked != null);
        const lossy = if (picked) |pk| sgKind(pk.kind) else false;
        try std.testing.expectEqual(!arm.exact and c.rows >= 16, lossy);
        const sg64 = arm.policy.affine_sg64 and c.format != .bf16 and c.rows >= 64;
        if (picked) |pk| try std.testing.expectEqual(sg64, pk.kind == .mlx8_gemm_sg64 or pk.kind == .mlx4_gemm_sg64);
        if (!lossy) {
            try std.testing.expectEqualSlices(u16, want, o.slice(u16, c.rows * c.n));
            continue;
        }
        var worst: f32 = 0;
        var scale: f32 = 0;
        var differ: usize = 0;
        for (want, o.slice(u16, c.rows * c.n)) |r, l| {
            worst = @max(worst, @abs(float(r) - float(l)));
            scale = @max(scale, @abs(float(r)));
            differ += @intFromBool(r != l);
        }
        std.debug.print("WO_LOSSY {s} {s} n={d} k={d} rows={d} via {s}: {d}/{d} outputs differ, max |diff| {e:.3} = {e:.3} of max |out|\n", .{ arm.name, @tagName(c.format), c.n, c.k, c.rows, @tagName(picked.?.kind), differ, want.len, worst, worst / scale });
    }
}

test "weight-only switches: unset equals main; exact FAST/TILED arms equal it for BF16, MLX8 and MLX4; SG distance printed" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const a = std.testing.allocator;
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    for (switches) |name| _ = c_env.unsetenv(name);
    try std.testing.expectEqual(Adapter.Policy{}, try Adapter.readPolicy());
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var kernels: [arms.len]Adapter.Kernels = undefined;
    var built: usize = 0;
    defer for (kernels[0..built]) |*k| k.deinit();
    for (arms) |arm| {
        kernels[built] = try load(device, a, arm.policy);
        built += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), kernels[0].have.count());
    try std.testing.expectEqual(@as(usize, 0), kernels[1].have.count());
    var prng = std.Random.DefaultPrng.init(0x7f_57_0ff);
    const rng = prng.random();
    const shapes = [_][2]usize{ .{ 512, 2048 }, .{ 600, 512 }, .{ 136, 1024 } };
    for (shapes) |nk| for ([_]usize{ 1, 4, 5, 9, 16, 32, 64 }) |rows| {
        for ([_]wo.Format{ .bf16, .mlx8, .mlx4 }) |format| try run(&kernels, queue, device, rng, .{ .format = format, .n = nk[0], .k = nk[1], .rows = rows });
    };
}
