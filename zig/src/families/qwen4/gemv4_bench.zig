//! The 4-bit (mlx4) decode GEMV on this GPU (TF_QWEN4_RESIDENT_Q4).
const std = @import("std");
const wo = @import("core").weight_only;
const tg32 = @import("metal_tg32.zig");

const Kernel = struct { name: []const u8, fn_name: [:0]const u8, eight: bool = false, per_group: usize, threads: usize, exact: bool };
const kernels = [_]Kernel{
    .{ .name = "tg32", .fn_name = "qwen4_mlx4_gemv_tg32", .per_group = 4, .threads = 32, .exact = true },
    .{ .name = "tg32_8bit", .fn_name = "qwen4_mlx8_gemv_tg32", .eight = true, .per_group = 4, .threads = 32, .exact = true },
    .{ .name = "constw", .fn_name = "lab4_tg32_constw", .per_group = 4, .threads = 32, .exact = false },
    .{ .name = "constall", .fn_name = "lab4_tg32_constall", .per_group = 4, .threads = 32, .exact = false },
    .{ .name = "readonly", .fn_name = "lab4_tg32_readonly", .per_group = 4, .threads = 32, .exact = false },
    .{ .name = "lanes8", .fn_name = "qwen4_mlx4_gemv_lanes8", .per_group = 16, .threads = 128, .exact = true },
    .{ .name = "lanes32", .fn_name = "qwen4_mlx4_gemv_lanes32", .per_group = 4, .threads = 128, .exact = true },
    .{ .name = "lanes4", .fn_name = "qwen4_mlx4_gemv_lanes4", .per_group = 32, .threads = 128, .exact = true },
};

fn bf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn run(comptime mtl: type, device: mtl.Device, queue: mtl.Queue, lib: mtl.Library, n: usize, k: usize, timed: bool, label: []const u8) !void {
    const opts = mtl.ResourceOptions.shared;
    const G = k / 64;
    const x = try device.buffer(k * 2, opts);
    defer x.deinit();
    const w4 = try device.buffer(n * k / 2, opts);
    defer w4.deinit();
    const w8 = try device.buffer(n * k, opts);
    defer w8.deinit();
    const s = try device.buffer(n * G * 2, opts);
    defer s.deinit();
    const b = try device.buffer(n * G * 2, opts);
    defer b.deinit();
    var prng = std.Random.DefaultPrng.init(0x2026_1211_0005_4b17 ^ n ^ (k << 32));
    const rng = prng.random();
    for (x.slice(u16, k)) |*v| v.* = bf16(rng.float(f32) * 2 - 1);
    // codes: a cheap stream (xorshift), the 8-bit copy the same values
    var state: u64 = 0x9e37_79b9_7f4a_7c15 ^ n;
    const c4 = w4.slice(u8, n * k / 2);
    const c8 = w8.slice(u8, n * k);
    for (c4, 0..) |*v, i| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        v.* = @truncate(state);
        c8[2 * i] = v.* & 15;
        c8[2 * i + 1] = v.* >> 4;
    }
    for (s.slice(u16, n * G)) |*v| v.* = bf16((0.5 + rng.float(f32)) * 0.01);
    for (b.slice(u16, n * G)) |*v| v.* = bf16((rng.float(f32) - 0.5) * 0.08);
    const p: wo.Params = .{ .rows = 1, .n = @intCast(n), .k = @intCast(k), .format = .mlx4, .group = 64, .scale_kind = .bf16 };
    var outs: [kernels.len]mtl.Buffer = undefined;
    for (&outs) |*o| o.* = try device.buffer(n * 2, opts);
    defer for (outs) |o| o.deinit();
    var us: [kernels.len]f64 = @splat(0);
    for (kernels, 0..) |kern, i| {
        const pipe = try mtl.Pipeline.init(device, lib, kern.fn_name, false);
        defer pipe.deinit();
        if (n % kern.per_group != 0 or (std.mem.startsWith(u8, kern.name, "lanes") and G % (128 / kern.per_group) != 0)) continue;
        const reps: usize = if (timed) 20 else 1;
        var best: f64 = std.math.inf(f64);
        for (0..if (timed) @as(usize, 4) else 1) |_| {
            const cmd = queue.commandBuffer();
            const enc = cmd.compute(.serial);
            for (0..reps) |_| {
                enc.setPipeline(pipe);
                enc.setBuffer(x, 0, 0);
                enc.setBuffer(if (kern.eight) w8 else w4, 0, 1);
                enc.setBuffer(s, 0, 2);
                enc.setBuffer(b, 0, 3);
                enc.setBuffer(outs[i], 0, 4);
                var pk = p;
                if (kern.eight) pk.format = .mlx8;
                enc.setBytes(std.mem.asBytes(&pk), 5);
                enc.dispatchGroups(mtl.Size.of(n / kern.per_group, 1, 1), mtl.Size.of(kern.threads, 1, 1));
                enc.barrier();
            }
            enc.end();
            cmd.commit();
            cmd.wait();
            best = @min(best, cmd.gpuSeconds() / @as(f64, @floatFromInt(reps)));
        }
        us[i] = best * 1e6;
    }
    const want = outs[0].slice(u16, n);
    for (kernels, outs, us) |kern, o, t| if (kern.exact and t > 0) if (!std.mem.eql(u16, want, o.slice(u16, n))) return error.Qwen4Gemv4NotExact;
    if (!timed) return;
    const bytes4: f64 = @floatFromInt(n * k / 2 + n * G * 4);
    std.debug.print("GEMV4 {s} n={d} k={d} 4-bit bytes={d:.1} MiB:", .{ label, n, k, bytes4 / (1 << 20) });
    for (kernels, us) |kern, t| if (t > 0) std.debug.print(" {s}={d:.1}us", .{ kern.name, t });
    var lanes_us: f64 = 0;
    for (kernels, us) |kern, t| if (std.mem.startsWith(u8, kern.name, "lanes") and t > 0 and (lanes_us == 0 or t < lanes_us)) {
        lanes_us = t;
    };
    std.debug.print(" | GB/s tg32 {d:.1} best lanes {d:.1}\n", .{ bytes4 / (us[0] * 1e-6) / 1e9, if (lanes_us > 0) bytes4 / (lanes_us * 1e-6) / 1e9 else 0 });
}


/// Exactness on the model's shapes (small n), then with `timed` the timings on the model's decode shapes.
pub fn all(comptime mtl: type, a: std.mem.Allocator, device: mtl.Device, timed: bool) !void {
    const queue = try device.queue();
    defer queue.deinit();
    const base = try tg32.source(a);
    defer a.free(base);
    const text = try std.mem.concat(a, u8, &.{ base, @embedFile("../../../kernels/metal/qwen4/gemv4_lab.metal") });
    defer a.free(text);
    const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
    defer lib.deinit();
    for ([_][2]usize{ .{ 512, 2048 }, .{ 256, 8192 }, .{ 1024, 256 }, .{ 512, 4096 } }) |s| try run(mtl, device, queue, lib, s[0], s[1], false, "check");
    std.debug.print("GEMV4 exact: lanes4/8/32 = qwen4_mlx4_gemv_tg32 bit for bit on 512x2048, 256x8192, 1024x256, 512x4096\n", .{});
    if (!timed) return;
    const shapes = [_]struct { []const u8, usize, usize }{ .{ "lm_head", 248320, 2048 }, .{ "gdn_qkv", 8192, 2048 }, .{ "gdn_z", 4096, 2048 }, .{ "gdn_out", 2048, 4096 }, .{ "attn_q", 8192, 2048 }, .{ "hc_down", 256, 8192 }, .{ "hc_up", 8192, 256 }, .{ "shared_gate", 512, 2048 } };
    for (shapes) |s| try run(mtl, device, queue, lib, s[1], s[2], true, s[0]);
}
