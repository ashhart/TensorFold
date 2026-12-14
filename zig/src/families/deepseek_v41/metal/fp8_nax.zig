//! DeepSeek V4.1 FP8 block-32x32 projections on Metal 4 NAX (r8/r16/r32, bit-invariant across row counts).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const fp8 = @import("fp8_rows.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Call = struct { k: u32, n: u32, rows: u32, out: Out = .bf16 };
pub const Batch = fp8.Batch;

const Args = extern struct {
    k: u32,
    n: u32,
    r: u32,
    pad0: u32 = 0,
    xs: i64,
    ws: i64,
    ss: i64,
    ys: i64,
};

comptime {
    std.debug.assert(@sizeOf(Args) == 48);
}

pub const Pipelines = struct {
    r8: [2]mtl.Pipeline,
    r16: [2]mtl.Pipeline,
    r32: [2]mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, sources.dsv41.fp8_nax, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        p.r8[0] = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_nax_r8_f32", false);
        errdefer p.r8[0].deinit();
        p.r8[1] = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_nax_r8_bf16", false);
        errdefer p.r8[1].deinit();
        p.r16[0] = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_nax_r16_f32", false);
        errdefer p.r16[0].deinit();
        p.r16[1] = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_nax_r16_bf16", false);
        errdefer p.r16[1].deinit();
        p.r32[0] = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_nax_r32_f32", false);
        errdefer p.r32[0].deinit();
        p.r32[1] = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_nax_r32_bf16", false);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.r8) |x| x.deinit();
        for (p.r16) |x| x.deinit();
        for (p.r32) |x| x.deinit();
    }
};

/// True when Metal 4 NAX block-FP8 handles this call shape (K multiple of 64, N multiple of 32).
pub fn takes(c: Call) bool {
    return c.rows > 0 and c.k >= 64 and c.k % 64 == 0 and c.n >= 32 and c.n % 32 == 0;
}

/// X [rows][K] bf16, W [N][K] E4M3, S [N/32][K/32] E8M0 -> Y [rows][N] (f32 or bf16), batched in grid.z.
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, c: Call, b: Batch) !void {
    if (!takes(c) or b.n == 0) return error.BadFp8Shape;
    const oi: usize = @backingInt(c.out);
    const pipe = if (c.rows <= 8) p.r8[oi] else if (c.rows <= 16) p.r16[oi] else p.r32[oi];
    const row_tile: u32 = if (c.rows <= 8) 8 else if (c.rows <= 16) 16 else 32;
    const args: Args = .{ .k = c.k, .n = c.n, .r = c.rows, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys };
    e.setPipeline(pipe);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(s.buf, s.off, 2);
    e.setBuffer(y.buf, y.off, 3);
    e.setValue(args, 4);
    e.dispatchGroups(mtl.Size.of(c.n / 32, (c.rows + row_tile - 1) / row_tile, b.n), mtl.Size.of(128, 1, 1));
}
