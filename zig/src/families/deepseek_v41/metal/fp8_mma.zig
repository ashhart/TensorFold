//! DeepSeek V4.1 release FP8 dense prompt rows: M5+ NAX 64x64 tiles or M1-M4 32x32 simdgroup MMA tiles.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
pub const shape = @import("fp8_mma_shape.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Call = struct { k: u32, n: u32, rows: u32, out: Out = .f32 };

const Args = extern struct { K: u32, N: u32, R: u32 };

/// Legacy M1-M4 row tile (32) and M5+ NAX row/col tile (64); threadgroups always launch 128 threads.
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
    units: bool = false,
    turbo: bool = false,
    nax_f32: ?mtl.Pipeline = null,
    nax_bf16: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadWith(device, false);
    }

    pub fn loadWith(device: mtl.Device, turbo: bool) !Pipelines {
        return loadSourceWith(device, sources.dsv41.fp8_mma, turbo);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        return loadSourceWith(device, text, false);
    }

    pub fn loadSourceWith(device: mtl.Device, text: []const u8, turbo: bool) !Pipelines {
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
        return .{
            .f32 = f32_pipe,
            .bf16 = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_mma_bf16", false),
            .units = units,
            .turbo = turbo,
            .nax_f32 = if (units and turbo) mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_nax_f32", false) catch null else null,
            .nax_bf16 = if (units and turbo) mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_nax_bf16", false) catch null else null,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.f32.deinit();
        p.bf16.deinit();
        if (p.nax_f32) |x| x.deinit();
        if (p.nax_bf16) |x| x.deinit();
    }
};

pub fn check(c: Call) !void {
    _ = try shape.Layout.init(c.k, c.n, c.rows, c.out == .bf16, false);
}

/// X [rows][K] bf16, W [N][K] E4M3, S [N/32][K/32] E8M0, Y [rows][N]; uses Metal 4 NAX 128x64x64 when eligible.
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, c: Call) !void {
    const layout = try shape.Layout.init(c.k, c.n, c.rows, c.out == .bf16, p.units);
    try shape.span(x.off, x.buf.length(), layout.x, 16);
    try shape.span(w.off, w.buf.length(), layout.w, 16);
    try shape.span(s.off, s.buf.length(), layout.s, 1);
    try shape.span(y.off, y.buf.length(), layout.y, if (c.out == .f32) 4 else 2);
    try disjoint(y, layout.y, x, layout.x);
    try disjoint(y, layout.y, w, layout.w);
    try disjoint(y, layout.y, s, layout.s);
    const args = Args{ .K = c.k, .N = c.n, .R = c.rows };
    if (p.turbo and p.units and c.rows >= 32 and c.n % 64 == 0 and c.k % 64 == 0) {
        if (if (c.out == .f32) p.nax_f32 else p.nax_bf16) |np| {
            e.setPipeline(np);
            e.setBuffer(x.buf, x.off, 0);
            e.setBuffer(w.buf, w.off, 1);
            e.setBuffer(s.buf, s.off, 2);
            e.setBuffer(y.buf, y.off, 3);
            e.setValue(args, 4);
            e.dispatchGroups(mtl.Size.of(c.n / 64, (c.rows + 127) / 128, 1), mtl.Size.of(256, 1, 1));
            return;
        }
    }
    e.setPipeline(if (c.out == .f32) p.f32 else p.bf16);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(s.buf, s.off, 2);
    e.setBuffer(y.buf, y.off, 3);
    e.setValue(args, 4);
    e.dispatchGroups(mtl.Size.of(layout.gx, layout.gy, 1), mtl.Size.of(threads, 1, 1));
}

fn disjoint(a: Ref, an: usize, b: Ref, bn: usize) !void {
    if (a.buf.id != b.buf.id) return;
    if (a.off <= b.off) {
        if (b.off - a.off < an) return error.BadFp8Alias;
    } else if (a.off - b.off < bn) return error.BadFp8Alias;
}

test "fp8_mma: guarded E8M0 scale 248 preserves zero and finite weights and obeys TF_DSV41_NAX" {
    const e8m0 = struct {
        fn f(code: u8) f32 {
            if (code == 255) return std.math.nan(f32);
            return @bitCast(if (code == 0) @as(u32, 0x00400000) else @as(u32, code) << 23);
        }
    }.f;
    const e4m3 = struct {
        fn f(code: u8) f32 {
            if ((code & 0x7F) == 0x7F) return std.math.nan(f32);
            const h: f16 = @bitCast(@as(u16, @intCast(code & 0x7F)) << 7);
            const v: f32 = @as(f32, @floatCast(h)) * 256.0;
            return if ((code & 0x80) != 0) -v else v;
        }
    }.f;
    for ([_]u8{ 246, 247, 248, 249, 250, 251, 252, 253, 254 }) |sc| {
        try std.testing.expectEqual(@as(f32, 0.0), e4m3(0x00) * e8m0(sc));
        const one_scaled = e4m3(0x38) * e8m0(sc);
        try std.testing.expect(std.math.isFinite(one_scaled) and one_scaled == e8m0(sc));
    }
    try std.testing.expect(std.math.isNan(e4m3(0x00) * e8m0(255)));
    try std.testing.expect(std.mem.indexOf(u8, sources.dsv41.fp8_mma, "#if __METAL_VERSION__ >= 400 && TF_DSV41_NAX") != null);
    try std.testing.expect(std.mem.indexOf(u8, sources.dsv41.fp8_mma, "tf_dsv41_nax_stage16(dst, q, s_row[k0 >> 5]);") != null);
}
