//! DeepSeek V4.1 release FP8 dense prompt rows: M5+ NAX 64x64/128x64 tiles or M1-M4 32x32 simdgroup MMA tiles.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
pub const shape = @import("fp8_mma_shape.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Call = struct { k: u32, n: u32, rows: u32, out: Out = .f32 };

const Args = extern struct { K: u32, N: u32, R: u32 };
const Args128 = extern struct { K: u32, N: u32, R: u32, x_stride: u32, w_stride: u32, s_stride: u32, y_stride: u32 };
const ArgsDual = extern struct { K: u32, N0: u32, N1: u32, R: u32, gx0: u32 };

/// Legacy M1-M4 row tile (32) and M5+ NAX row/col tile (64); threadgroups launch 128 threads.
pub const row_tile = 32;
pub const nax_tile = 64;
pub const threads = 128;

/// Whether this GPU runs the Metal 4 NAX BF16xBF16->FP32 path (M5+ on macOS 26+).
pub fn useUnits(device: mtl.Device) bool {
    return device.tensorUnits() and mtl.objc.osVersion().major >= 26;
}

pub const Pipelines = struct {
    f32: mtl.Pipeline,
    bf16: mtl.Pipeline,
    f32_128: ?mtl.Pipeline = null,
    bf16_128: ?mtl.Pipeline = null,
    dual_bf16: ?mtl.Pipeline = null,
    units: bool = false,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.fp8_mma);
    }

    /// Production loader: enables Metal 4 NAX 128x64x64 (4-SG) and dual-output FP8 MMA on M5+ GPUs.
    pub fn loadTurbo(device: mtl.Device) !Pipelines {
        if (!useUnits(device)) return load(device);
        const text = "#define TF_DSV41_NAX_QUALIFIED 1\n" ++ sources.dsv41.fp8_mma ++ "\n" ++ sources.dsv41.fp8_mma_dual;
        return loadSource(device, text);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const units = shape.qualified(text) and useUnits(device);
        var buf: [32768]u8 = undefined;
        const prefix = "#define TF_SIMD_FRAGS 1\n";
        const count = if (units) text.len else try std.math.add(usize, prefix.len, text.len);
        const src: []const u8 = if (units) text else blk: {
            if (count <= buf.len) {
                @memcpy(buf[0..prefix.len], prefix);
                @memcpy(buf[prefix.len..][0..text.len], text);
                break :blk buf[0..count];
            }
            const alloc = try std.heap.page_allocator.alloc(u8, count);
            @memcpy(alloc[0..prefix.len], prefix);
            @memcpy(alloc[prefix.len..], text);
            break :blk alloc;
        };
        defer if (!units and src.ptr != &buf) std.heap.page_allocator.free(src);
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const f32_pipe = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_mma_f32", false);
        errdefer f32_pipe.deinit();
        const bf16_pipe = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_mma_bf16", false);
        errdefer bf16_pipe.deinit();
        const f32_128 = if (units) mtl.Pipeline.initOptional(device, lib, "tf_dsv41_fp8_mma_nax128_f32", false) catch null else null;
        errdefer if (f32_128) |q| q.deinit();
        const bf16_128 = if (units) mtl.Pipeline.initOptional(device, lib, "tf_dsv41_fp8_mma_nax128_bf16", false) catch null else null;
        errdefer if (bf16_128) |q| q.deinit();
        const dual_bf16 = if (units) mtl.Pipeline.initOptional(device, lib, "tf_dsv41_fp8_mma_nax128_dual_bf16", false) catch null else null;
        return .{
            .f32 = f32_pipe,
            .bf16 = bf16_pipe,
            .f32_128 = f32_128,
            .bf16_128 = bf16_128,
            .dual_bf16 = dual_bf16,
            .units = units,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.f32.deinit();
        p.bf16.deinit();
        if (p.f32_128) |q| q.deinit();
        if (p.bf16_128) |q| q.deinit();
        if (p.dual_bf16) |q| q.deinit();
    }
};

pub fn check(c: Call) !void {
    _ = try shape.Layout.init(c.k, c.n, c.rows, c.out == .bf16, false);
}

/// X [rows][K] bf16, W [N][K] E4M3, S [N/32][K/32] E8M0, Y [rows][N]; each output depends only on its own row and K.
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, c: Call) !void {
    const layout = try shape.Layout.init(c.k, c.n, c.rows, c.out == .bf16, p.units);
    try shape.span(x.off, x.buf.length(), layout.x, 16);
    try shape.span(w.off, w.buf.length(), layout.w, 16);
    try shape.span(s.off, s.buf.length(), layout.s, 1);
    try shape.span(y.off, y.buf.length(), layout.y, if (c.out == .f32) 4 else 2);
    try disjoint(y, layout.y, x, layout.x);
    try disjoint(y, layout.y, w, layout.w);
    try disjoint(y, layout.y, s, layout.s);
    if (p.units and c.rows >= 128 and c.k % 64 == 0) {
        if (if (c.out == .f32) p.f32_128 else p.bf16_128) |pipe| {
            const args128 = Args128{ .K = c.k, .N = c.n, .R = c.rows, .x_stride = 0, .w_stride = 0, .s_stride = 0, .y_stride = 0 };
            e.setPipeline(pipe);
            e.setBuffer(x.buf, x.off, 0);
            e.setBuffer(w.buf, w.off, 1);
            e.setBuffer(s.buf, s.off, 2);
            e.setBuffer(y.buf, y.off, 3);
            e.setValue(args128, 4);
            e.dispatchGroups(mtl.Size.of((c.n + 63) / 64, (c.rows + 127) / 128, 1), mtl.Size.of(threads, 1, 1));
            return;
        }
    }
    const args = Args{ .K = c.k, .N = c.n, .R = c.rows };
    e.setPipeline(if (c.out == .f32) p.f32 else p.bf16);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(s.buf, s.off, 2);
    e.setBuffer(y.buf, y.off, 3);
    e.setValue(args, 4);
    e.dispatchGroups(mtl.Size.of(layout.gx, layout.gy, 1), mtl.Size.of(threads, 1, 1));
}

/// Batched 128x64x64 NAX projection over `batch` strided groups (e.g. wo_a); returns false if ineligible.
pub fn encodeBatched(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, c: Call, batch: u32, xs: u32, ws: u32, ss: u32, ys: u32) !bool {
    if (!p.units or batch == 0 or c.rows < 128 or c.k % 64 != 0) return false;
    if (batch > 1 and (xs % 8 != 0 or ws % 16 != 0)) return false;
    const pipe = (if (c.out == .f32) p.f32_128 else p.bf16_128) orelse return false;
    const layout = try shape.Layout.init(c.k, c.n, c.rows, c.out == .bf16, true);
    const y_elem: usize = if (c.out == .f32) 4 else 2;
    const bx = try batchSpan(layout.x, batch, @as(usize, xs) * 2);
    const bw = try batchSpan(layout.w, batch, ws);
    const bs = try batchSpan(layout.s, batch, ss);
    const by = try batchSpan(layout.y, batch, @as(usize, ys) * y_elem);
    try shape.span(x.off, x.buf.length(), bx, 16);
    try shape.span(w.off, w.buf.length(), bw, 16);
    try shape.span(s.off, s.buf.length(), bs, 1);
    try shape.span(y.off, y.buf.length(), by, y_elem);
    try disjoint(y, by, x, bx);
    try disjoint(y, by, w, bw);
    try disjoint(y, by, s, bs);
    const args128 = Args128{ .K = c.k, .N = c.n, .R = c.rows, .x_stride = xs, .w_stride = ws, .s_stride = ss, .y_stride = ys };
    e.setPipeline(pipe);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(s.buf, s.off, 2);
    e.setBuffer(y.buf, y.off, 3);
    e.setValue(args128, 4);
    e.dispatchGroups(mtl.Size.of((c.n + 63) / 64, (c.rows + 127) / 128, batch), mtl.Size.of(threads, 1, 1));
    return true;
}

/// Dual-output 128x64x64 NAX BF16 projection sharing X across two same-K weights; false if ineligible.
pub fn encodeDual(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x: Ref,
    w0: Ref,
    s0: Ref,
    y0: Ref,
    n0: u32,
    w1: Ref,
    s1: Ref,
    y1: Ref,
    n1: u32,
    k: u32,
    rows: u32,
) !bool {
    if (!p.units or rows < 128 or k % 64 != 0 or n0 == 0 or n1 == 0) return false;
    const pipe = p.dual_bf16 orelse return false;
    const l0 = try shape.Layout.init(k, n0, rows, true, true);
    const l1 = try shape.Layout.init(k, n1, rows, true, true);
    try shape.span(x.off, x.buf.length(), l0.x, 16);
    try shape.span(w0.off, w0.buf.length(), l0.w, 16);
    try shape.span(s0.off, s0.buf.length(), l0.s, 1);
    try shape.span(y0.off, y0.buf.length(), l0.y, 2);
    try shape.span(w1.off, w1.buf.length(), l1.w, 16);
    try shape.span(s1.off, s1.buf.length(), l1.s, 1);
    try shape.span(y1.off, y1.buf.length(), l1.y, 2);
    try disjoint(y0, l0.y, x, l0.x);
    try disjoint(y0, l0.y, w0, l0.w);
    try disjoint(y0, l0.y, s0, l0.s);
    try disjoint(y1, l1.y, x, l1.x);
    try disjoint(y1, l1.y, w1, l1.w);
    try disjoint(y1, l1.y, s1, l1.s);
    try disjoint(y0, l0.y, y1, l1.y);
    const gx0 = (n0 + 63) / 64;
    const gx1 = (n1 + 63) / 64;
    const ad = ArgsDual{ .K = k, .N0 = n0, .N1 = n1, .R = rows, .gx0 = gx0 };
    e.setPipeline(pipe);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w0.buf, w0.off, 1);
    e.setBuffer(s0.buf, s0.off, 2);
    e.setBuffer(y0.buf, y0.off, 3);
    e.setBuffer(w1.buf, w1.off, 4);
    e.setBuffer(s1.buf, s1.off, 5);
    e.setBuffer(y1.buf, y1.off, 6);
    e.setValue(ad, 7);
    e.dispatchGroups(mtl.Size.of(gx0 + gx1, (rows + 127) / 128, 1), mtl.Size.of(threads, 1, 1));
    return true;
}

fn batchSpan(base: usize, batch: u32, stride_bytes: usize) !usize {
    const step = try std.math.mul(usize, batch - 1, stride_bytes);
    return std.math.add(usize, step, base);
}

fn disjoint(a: Ref, an: usize, b: Ref, bn: usize) !void {
    if (a.buf.id != b.buf.id) return;
    if (a.off <= b.off) {
        if (b.off - a.off < an) return error.BadFp8Alias;
    } else if (a.off - b.off < bn) return error.BadFp8Alias;
}

test "fp8_mma batchSpan covers strided batches and rejects overflow" {
    try std.testing.expectEqual(@as(usize, 1024), try batchSpan(1024, 1, 0));
    try std.testing.expectEqual(@as(usize, 8192), try batchSpan(1024, 8, 1024));
    try std.testing.expectEqual(@as(usize, 15360), try batchSpan(1024, 8, 2048));
    try std.testing.expectError(error.Overflow, batchSpan(1024, 2, std.math.maxInt(usize)));
}
