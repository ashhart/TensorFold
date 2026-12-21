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

    pub fn load(device: mtl.Device) !?Pipelines {
        if (!available(device)) return null;
        return try loadSource(device, sources.dsv41.fp8_nax_dec);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        p.fast1[0] = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_fast1_f32", false);
        errdefer p.fast1[0].deinit();
        p.fast1[1] = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_fast1_bf16", false);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.fast1) |x| x.deinit();
    }
};

/// Take lean 4-SG 1-row FP8 GEMV where it beats fp8_rows on M5 Ultra (K==4096, wide batched wo_a).
pub fn fits(c: Call, launches: u32) bool {
    if (launches == 0 or c.rows != 1) return false;
    if (c.k == 0 or c.k % 32 != 0 or c.n == 0 or c.n % 64 != 0) return false;
    return c.k == 4096 and @as(u64, c.n) * launches >= 4096;
}

/// Encode 1-row FP8 GEMV on 4 simdgroups (128 threads, 4 cols/TG).
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, c: Call, b: Batch) !void {
    if (!fits(c, b.n)) return error.BadFp8Shape;
    const args = Args{ .K = c.k, .N = c.n, .R = c.rows, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys };
    e.setPipeline(p.fast1[@backingInt(c.out)]);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(s.buf, s.off, 2);
    e.setBuffer(y.buf, y.off, 3);
    e.setValue(args, 4);
    e.dispatchGroups(mtl.Size.of((c.n + 3) / 4, b.n, 1), mtl.Size.of(128, 1, 1));
}

test "fp8_nax_dec fits guards shapes and widens n * launches to u64" {
    try std.testing.expect(fits(.{ .k = 4096, .n = 512, .rows = 1 }, 8));
    try std.testing.expect(fits(.{ .k = 4096, .n = 65536, .rows = 1 }, 65536));
    try std.testing.expect(!fits(.{ .k = 4096, .n = 512, .rows = 1 }, 4));
    try std.testing.expect(!fits(.{ .k = 4096, .n = 512, .rows = 2 }, 8));
}
