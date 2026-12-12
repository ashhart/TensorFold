//! Live Metal GPU parity gate (0 bits apart from tf_weight_only_projection) and microbenchmark for the fast GEMVs.
const std = @import("std");
const mtl = @import("metal");
const wo = @import("../../src/core/weight_only.zig");
const Adapter = @import("../../src/core/weight_only_metal_impl.zig").Adapter(wo, mtl);

/// One kernel set per arm: the TF_WO_* policy is fixed at load, so an arm never changes after construction.
fn loadArm(device: mtl.Device, a: std.mem.Allocator, controls: bool, policy: Adapter.Policy) !Adapter.Kernels {
    const main_text = @embedFile("../../kernels/metal/core/weight_only.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast_math.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast.metal") ++ @embedFile("../../kernels/metal/core/weight_only_argmax.metal");
    const opt = @embedFile("../../kernels/metal/core/weight_only_gemv.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg.metal") ++ @embedFile("../../kernels/metal/core/weight_only_gemv4.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg4.metal");
    const text = try Adapter.source(a, @embedFile("../../kernels/metal/core/weight_only.h"), if (policy.any()) main_text ++ opt else main_text, controls);
    defer a.free(text);
    return Adapter.Kernels.loadWithOptions(device, text, controls, .{ .wo = policy });
}

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn fillBf16(rng: std.Random, dst: []u16) void {
    for (dst) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
}

test "Metal BF16 GEMV (wide + deepk): 0-bit-diff parity vs tf_weight_only_projection + microbench" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var base = try loadArm(device, a, false, .{});
    defer base.deinit();
    var tiled = try loadArm(device, a, false, .{ .bf16_fast = true });
    defer tiled.deinit();
    var untiled = try loadArm(device, a, false, .{ .bf16_fast = true, .bf16_tiled = false });
    defer untiled.deinit();
    try std.testing.expect(tiled.have.contains(.bf16_gemv_wide) and tiled.have.contains(.bf16_gemv_deepk));
    try std.testing.expect(!untiled.have.contains(.bf16_gemm_wide_4r) and base.have.count() == 0);

    var prng = std.Random.DefaultPrng.init(0x2026_1207_bf16_5eed);
    const rng = prng.random();
    const opts = mtl.ResourceOptions.shared;

    const Shape = struct { name: []const u8, n: usize, k: usize, bench: bool };
    const shapes = [_]Shape{
        .{ .name = "hc_down", .n = 256, .k = 8192, .bench = true },
        .{ .name = "hc_up", .n = 8192, .k = 256, .bench = true },
        .{ .name = "hc_inject", .n = 4, .k = 8192, .bench = true },
        .{ .name = "edge_n1_k64", .n = 1, .k = 64, .bench = false },
        .{ .name = "edge_n17_k128", .n = 17, .k = 128, .bench = false },
        .{ .name = "edge_n255_k2048", .n = 255, .k = 2048, .bench = false },
        .{ .name = "edge_n513_k256", .n = 513, .k = 256, .bench = false },
    };

    const dummy = try device.buffer(16, opts);
    defer dummy.deinit();
    const dview: Adapter.View = .{ .buffer = dummy, .len = 0 };

    for (shapes) |sh| {
        const w_buf = try device.buffer(sh.n * sh.k * 2, opts);
        defer w_buf.deinit();
        fillBf16(rng, w_buf.slice(u16, sh.n * sh.k));

        for ([_]usize{ 1, 2, 4, 8, 9, 16 }) |rows| {
            const x_buf = try device.buffer(rows * sh.k * 2, opts);
            defer x_buf.deinit();
            fillBf16(rng, x_buf.slice(u16, rows * sh.k));

            const out_ref = try device.buffer(rows * sh.n * 2, opts);
            defer out_ref.deinit();
            const out_fast = try device.buffer(rows * sh.n * 2, opts);
            defer out_fast.deinit();
            const out_one = try device.buffer(rows * sh.n * 2, opts);
            defer out_one.deinit();
            @memset(out_ref.slice(u8, rows * sh.n * 2), 0xA5);
            @memset(out_fast.slice(u8, rows * sh.n * 2), 0x5A);
            @memset(out_one.slice(u8, rows * sh.n * 2), 0x3C);

            const p: wo.Params = .{
                .rows = @intCast(rows),
                .n = @intCast(sh.n),
                .k = @intCast(sh.k),
                .format = .bf16,
                .group = 64,
                .scale_kind = .bf16,
            };
            const xview: Adapter.View = .{ .buffer = x_buf, .len = rows * sh.k * 2 };
            const wview: Adapter.View = .{ .buffer = w_buf, .len = sh.n * sh.k * 2 };
            const rview: Adapter.View = .{ .buffer = out_ref, .len = rows * sh.n * 2 };
            const fview: Adapter.View = .{ .buffer = out_fast, .len = rows * sh.n * 2 };

            const cmd = queue.commandBuffer();
            const enc = cmd.compute(.serial);
            try base.encode(enc, p, xview, wview, dview, dview, rview);
            try tiled.encode(enc, p, xview, wview, dview, dview, fview);
            try untiled.encode(enc, p, xview, wview, dview, dview, .{ .buffer = out_one, .len = rows * sh.n * 2 });
            enc.end();
            cmd.commit();
            cmd.wait();

            try std.testing.expectEqualSlices(u16, out_ref.slice(u16, rows * sh.n), out_fast.slice(u16, rows * sh.n));
            try std.testing.expectEqualSlices(u16, out_ref.slice(u16, rows * sh.n), out_one.slice(u16, rows * sh.n));
            try std.testing.expect((try tiled.selection(p, xview, wview, dview, dview, fview)) != null);
            try std.testing.expect((try untiled.selection(p, xview, wview, dview, dview, fview)) != null);
            try std.testing.expect((try base.selection(p, xview, wview, dview, dview, rview)) == null);

            if (sh.bench and rows == 1) {
                const iters: usize = 40;
                // Baseline timing
                {
                    const warm = queue.commandBuffer();
                    const we = warm.compute(.serial);
                    for (0..4) |_| try base.encode(we, p, xview, wview, dview, dview, rview);
                    we.end();
                    warm.commit();
                    warm.wait();
                }
                const c0 = queue.commandBuffer();
                const e0 = c0.compute(.serial);
                for (0..iters) |_| try base.encode(e0, p, xview, wview, dview, dview, rview);
                e0.end();
                const t0 = std.Io.Timestamp.now(std.testing.io, .awake);
                c0.commit();
                c0.wait();
                const base_us = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                // Fast timing
                {
                    const warm = queue.commandBuffer();
                    const we = warm.compute(.serial);
                    for (0..4) |_| try tiled.encode(we, p, xview, wview, dview, dview, fview);
                    we.end();
                    warm.commit();
                    warm.wait();
                }
                const c1 = queue.commandBuffer();
                const e1 = c1.compute(.serial);
                for (0..iters) |_| try tiled.encode(e1, p, xview, wview, dview, dview, fview);
                e1.end();
                const t1 = std.Io.Timestamp.now(std.testing.io, .awake);
                c1.commit();
                c1.wait();
                const fast_us = @as(f64, @floatFromInt(t1.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                std.debug.print("BENCH {s:10} [{d:4}x{d:4}] M=1: base={d:6.1} us  fast={d:5.1} us  speedup={d:5.2}x (bit_diff=0)\n", .{ sh.name, sh.n, sh.k, base_us, fast_us, base_us / fast_us });
            }
            if (sh.bench and rows == 16) {
                const iters: usize = 30;
                {
                    const warm = queue.commandBuffer();
                    const we = warm.compute(.serial);
                    for (0..4) |_| try untiled.encode(we, p, xview, wview, dview, dview, rview);
                    we.end();
                    warm.commit();
                    warm.wait();
                }
                const c0 = queue.commandBuffer();
                const e0 = c0.compute(.serial);
                for (0..iters) |_| try untiled.encode(e0, p, xview, wview, dview, dview, rview);
                e0.end();
                const t0 = std.Io.Timestamp.now(std.testing.io, .awake);
                c0.commit();
                c0.wait();
                const untiled_us = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                {
                    const warm = queue.commandBuffer();
                    const we = warm.compute(.serial);
                    for (0..4) |_| try tiled.encode(we, p, xview, wview, dview, dview, fview);
                    we.end();
                    warm.commit();
                    warm.wait();
                }
                const c1 = queue.commandBuffer();
                const e1 = c1.compute(.serial);
                for (0..iters) |_| try tiled.encode(e1, p, xview, wview, dview, dview, fview);
                e1.end();
                const t1 = std.Io.Timestamp.now(std.testing.io, .awake);
                c1.commit();
                c1.wait();
                const tiled_us = @as(f64, @floatFromInt(t1.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                std.debug.print("BENCH {s:10} [{d:4}x{d:4}] M=16: 1row/TG={d:6.1} us  tiled={d:5.1} us  speedup={d:5.2}x (bit_diff=0)\n", .{ sh.name, sh.n, sh.k, untiled_us, tiled_us, untiled_us / tiled_us });
            }
        }
    }
}

test "Metal MLX8 GEMV/GEMM (wide + deepk 4r): 0-bit-diff parity vs tf_weight_only_projection + microbench" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var base = try loadArm(device, a, false, .{});
    defer base.deinit();
    var tiled = try loadArm(device, a, false, .{ .affine_fast = true });
    defer tiled.deinit();
    var untiled = try loadArm(device, a, false, .{ .affine_fast = true, .affine_tiled = false });
    defer untiled.deinit();
    try std.testing.expect(tiled.have.contains(.mlx8_gemv_wide) and tiled.have.contains(.mlx8_gemv_deepk) and tiled.have.contains(.mlx8_gemm_wide_4r));
    try std.testing.expect(!untiled.have.contains(.mlx8_gemm_wide_4r) and base.have.count() == 0);

    var prng = std.Random.DefaultPrng.init(0x2026_1207_0008_5eed);
    const rng = prng.random();
    const opts = mtl.ResourceOptions.shared;

    const Shape = struct { name: []const u8, n: usize, k: usize, bench: bool };
    const shapes = [_]Shape{
        .{ .name = "qkv_4096", .n = 4096, .k = 2048, .bench = true },
        .{ .name = "gdn_8192", .n = 8192, .k = 2048, .bench = true },
        .{ .name = "hc_down", .n = 256, .k = 8192, .bench = true },
        .{ .name = "hc_up", .n = 8192, .k = 256, .bench = true },
        .{ .name = "edge_n1", .n = 1, .k = 64, .bench = false },
        .{ .name = "edge_n17", .n = 17, .k = 128, .bench = false },
        .{ .name = "edge_n255", .n = 255, .k = 2048, .bench = false },
        .{ .name = "edge_n513", .n = 513, .k = 256, .bench = false },
    };

    for (shapes) |sh| {
        const g_count = sh.k / 64;
        const w_buf = try device.buffer(sh.n * sh.k, opts);
        defer w_buf.deinit();
        rng.bytes(w_buf.slice(u8, sh.n * sh.k));

        const s_buf = try device.buffer(sh.n * g_count * 2, opts);
        defer s_buf.deinit();
        fillBf16(rng, s_buf.slice(u16, sh.n * g_count));

        const b_buf = try device.buffer(sh.n * g_count * 2, opts);
        defer b_buf.deinit();
        fillBf16(rng, b_buf.slice(u16, sh.n * g_count));

        for ([_]usize{ 1, 4, 5, 8, 9, 32 }) |rows| {
            const x_buf = try device.buffer(rows * sh.k * 2, opts);
            defer x_buf.deinit();
            fillBf16(rng, x_buf.slice(u16, rows * sh.k));

            const out_ref = try device.buffer(rows * sh.n * 2, opts);
            defer out_ref.deinit();
            const out_1r = try device.buffer(rows * sh.n * 2, opts);
            defer out_1r.deinit();
            const out_4r = try device.buffer(rows * sh.n * 2, opts);
            defer out_4r.deinit();
            @memset(out_ref.slice(u8, rows * sh.n * 2), 0xA5);
            @memset(out_1r.slice(u8, rows * sh.n * 2), 0x5A);
            @memset(out_4r.slice(u8, rows * sh.n * 2), 0x3C);

            const p: wo.Params = .{
                .rows = @intCast(rows),
                .n = @intCast(sh.n),
                .k = @intCast(sh.k),
                .format = .mlx8,
                .group = 64,
                .scale_kind = .bf16,
            };
            const xview: Adapter.View = .{ .buffer = x_buf, .len = rows * sh.k * 2 };
            const wview: Adapter.View = .{ .buffer = w_buf, .len = sh.n * sh.k };
            const sview: Adapter.View = .{ .buffer = s_buf, .len = sh.n * g_count * 2 };
            const bview: Adapter.View = .{ .buffer = b_buf, .len = sh.n * g_count * 2 };
            const rview: Adapter.View = .{ .buffer = out_ref, .len = rows * sh.n * 2 };
            const v1r: Adapter.View = .{ .buffer = out_1r, .len = rows * sh.n * 2 };
            const v4r: Adapter.View = .{ .buffer = out_4r, .len = rows * sh.n * 2 };

            const cmd = queue.commandBuffer();
            const enc = cmd.compute(.serial);
            try base.encode(enc, p, xview, wview, sview, bview, rview);
            try untiled.encode(enc, p, xview, wview, sview, bview, v1r);
            try tiled.encode(enc, p, xview, wview, sview, bview, v4r);
            enc.end();
            cmd.commit();
            cmd.wait();

            try std.testing.expectEqualSlices(u16, out_ref.slice(u16, rows * sh.n), out_1r.slice(u16, rows * sh.n));
            try std.testing.expectEqualSlices(u16, out_ref.slice(u16, rows * sh.n), out_4r.slice(u16, rows * sh.n));
            try std.testing.expect((try untiled.selection(p, xview, wview, sview, bview, v1r)) != null);
            try std.testing.expect((try tiled.selection(p, xview, wview, sview, bview, v4r)) != null);
            try std.testing.expect((try base.selection(p, xview, wview, sview, bview, rview)) == null);

            if (sh.bench and rows == 1) {
                const iters: usize = 30;
                {
                    const warm = queue.commandBuffer();
                    const we = warm.compute(.serial);
                    for (0..4) |_| try base.encode(we, p, xview, wview, sview, bview, rview);
                    we.end();
                    warm.commit();
                    warm.wait();
                }
                const c0 = queue.commandBuffer();
                const e0 = c0.compute(.serial);
                for (0..iters) |_| try base.encode(e0, p, xview, wview, sview, bview, rview);
                e0.end();
                const t0 = std.Io.Timestamp.now(std.testing.io, .awake);
                c0.commit();
                c0.wait();
                const us_ref = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                {
                    const warm = queue.commandBuffer();
                    const we = warm.compute(.serial);
                    for (0..4) |_| try tiled.encode(we, p, xview, wview, sview, bview, v1r);
                    we.end();
                    warm.commit();
                    warm.wait();
                }
                const c1 = queue.commandBuffer();
                const e1 = c1.compute(.serial);
                for (0..iters) |_| try tiled.encode(e1, p, xview, wview, sview, bview, v1r);
                e1.end();
                const t1 = std.Io.Timestamp.now(std.testing.io, .awake);
                c1.commit();
                c1.wait();
                const us_fast = @as(f64, @floatFromInt(t1.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                std.debug.print("BENCH MLX8 {s:10} [{d:4}x{d:4}] M=1 : ref={d:6.1} us  fast={d:6.1} us  speedup={d:5.2}x (bit_diff=0)\n", .{ sh.name, sh.n, sh.k, us_ref, us_fast, us_ref / us_fast });
            }
            if (sh.bench and rows == 32) {
                const iters: usize = 20;
                {
                    const warm = queue.commandBuffer();
                    const we = warm.compute(.serial);
                    for (0..4) |_| try untiled.encode(we, p, xview, wview, sview, bview, v1r);
                    we.end();
                    warm.commit();
                    warm.wait();
                }
                const c0 = queue.commandBuffer();
                const e0 = c0.compute(.serial);
                for (0..iters) |_| try untiled.encode(e0, p, xview, wview, sview, bview, v1r);
                e0.end();
                const t0 = std.Io.Timestamp.now(std.testing.io, .awake);
                c0.commit();
                c0.wait();
                const us_1r = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                {
                    const warm = queue.commandBuffer();
                    const we = warm.compute(.serial);
                    for (0..4) |_| try tiled.encode(we, p, xview, wview, sview, bview, v4r);
                    we.end();
                    warm.commit();
                    warm.wait();
                }
                const c1 = queue.commandBuffer();
                const e1 = c1.compute(.serial);
                for (0..iters) |_| try tiled.encode(e1, p, xview, wview, sview, bview, v4r);
                e1.end();
                const t1 = std.Io.Timestamp.now(std.testing.io, .awake);
                c1.commit();
                c1.wait();
                const us_4r = @as(f64, @floatFromInt(t1.durationTo(std.Io.Timestamp.now(std.testing.io, .awake)).nanoseconds)) / 1000.0 / @as(f64, @floatFromInt(iters));

                std.debug.print("BENCH MLX8 {s:10} [{d:4}x{d:4}] M=32: 1row={d:6.1} us  tiled4r={d:6.1} us  speedup={d:5.2}x (bit_diff=0)\n", .{ sh.name, sh.n, sh.k, us_1r, us_4r, us_1r / us_4r });
            }
        }
    }
}
