//! DeepSeek V4.1 lean 4-SG 1-row FP8 GEMV on M5+ Metal 4.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const fp8 = @import("fp8_rows.zig");

pub const Ref = fp8.Ref;
pub const Out = fp8.Out;
pub const Call = fp8.Call;
pub const Batch = fp8.Batch;

const Args = extern struct { K: u32, N: u32, R: u32, xs: i64, ws: i64, ss: i64, ys: i64 };

pub fn available(device: mtl.Device) bool {
    return device.tensorUnits() and mtl.objc.osVersion().major >= 26;
}

pub const Pipelines = struct {
    fast1: [2]mtl.Pipeline,
    /// DSpark's wq_b NAX32 at 1..8 and 9..16 rows, f32 and bf16 out (null: its library did not build)
    nax32: ?[2][2]mtl.Pipeline = null,

    pub fn load(device: mtl.Device) !?Pipelines {
        if (!available(device)) return null;
        return try loadSource(device, sources.dsv41.fp8_nax_dec, sources.dsv41.fp8_dec_turbo);
    }

    /// `text` holds fast1 alone, as on main; `nax_text` the drafter's NAX32, a library of its own that may fail.
    pub fn loadSource(device: mtl.Device, text: []const u8, nax_text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const f32_p = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_fast1_f32", false);
        errdefer f32_p.deinit();
        const bf16_p = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_fast1_bf16", false);
        return .{ .fast1 = .{ f32_p, bf16_p }, .nax32 = loadNax32(device, nax_text) catch null };
    }

    fn loadNax32(device: mtl.Device, text: []const u8) ![2][2]mtl.Pipeline {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const names = [2][2][]const u8{
            .{ "tf_dsv41_fp8_nax32_r8_f32", "tf_dsv41_fp8_nax32_r8_bf16" },
            .{ "tf_dsv41_fp8_nax32_r16_f32", "tf_dsv41_fp8_nax32_r16_bf16" },
        };
        var out: [2][2]mtl.Pipeline = undefined;
        var n: usize = 0;
        errdefer for (0..n) |i| out[i / 2][i % 2].deinit();
        while (n < 4) : (n += 1) out[n / 2][n % 2] = try mtl.Pipeline.init(device, lib, names[n / 2][n % 2], false);
        return out;
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.fast1) |x| x.deinit();
        if (p.nax32) |q| for (q) |pair| for (pair) |x| x.deinit();
    }
};

pub fn fits(c: Call, launches: u32) bool {
    return c.rows == 1 and c.k == 4096 and launches > 1 and c.n > 0 and c.n % 32 == 0;
}

pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, c: Call, b: Batch) !void {
    if (!fits(c, b.n)) return error.BadFp8Shape;
    const oi: usize = @backingInt(c.out);
    const args = Args{ .K = c.k, .N = c.n, .R = c.rows, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys };
    e.setPipeline(p.fast1[oi]);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(s.buf, s.off, 2);
    e.setBuffer(y.buf, y.off, 3);
    e.setValue(args, 4);
    e.dispatchGroups(mtl.Size.of((c.n + 3) / 4, b.n, 1), mtl.Size.of(128, 1, 1));
}

test "fp8_nax_dec fits guards 1-row batched K=4096 shapes" {
    try std.testing.expect(fits(.{ .k = 4096, .n = 512, .rows = 1 }, 8));
    try std.testing.expect(fits(.{ .k = 4096, .n = 32, .rows = 1 }, 2));
    try std.testing.expect(!fits(.{ .k = 4096, .n = 512, .rows = 1 }, 1));
    try std.testing.expect(!fits(.{ .k = 4096, .n = 48, .rows = 1 }, 8));
    try std.testing.expect(!fits(.{ .k = 4096, .n = 512, .rows = 2 }, 8));
    try std.testing.expect(!fits(.{ .k = 2048, .n = 512, .rows = 1 }, 8));
}

test "fp8_nax_dec source matches fp8_rows per-element scale and fixed binary pair-tree" {
    const src = sources.dsv41.fp8_nax_dec;
    try std.testing.expect(std.mem.indexOf(u8, src, "fp contract(off)") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "float(a2.x) * x256") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "simd_shuffle_xor(p, m)") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "((rt[0] + rt[1]) + (rt[2] + rt[3])) + 0.0f") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "simd_sum(") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "fma(p, x256, acc)") == null);
}

test "fp8_dec_turbo.metal holds only the drafter's NAX32 kernels Pipelines.loadNax32 builds" {
    const src = sources.dsv41.fp8_dec_turbo;
    try std.testing.expectEqual(@as(usize, 4), std.mem.count(u8, src, "[[host_name("));
    for ([_][]const u8{ "r8_f32", "r8_bf16", "r16_f32", "r16_bf16" }) |n| {
        var buf: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "[[host_name(\"tf_dsv41_fp8_nax32_{s}\")]]", .{n});
        try std.testing.expect(std.mem.indexOf(u8, src, name) != null);
    }
    try std.testing.expect(std.mem.indexOf(u8, src, "tf_dsv41_fp8_fast1") == null);
}
