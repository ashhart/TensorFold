//! DeepSeek V4.1 release FP8 dense prompt rows: M5+ NAX 64x64 tiles or M1-M4 32x32 simdgroup MMA tiles.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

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

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.fp8_mma);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const qualified = std.mem.indexOf(u8, text, "#define TF_DSV41_NAX_QUALIFIED 1") != null;
        const units = qualified and useUnits(device) and std.mem.indexOf(u8, text, "#define TF_SIMD_FRAGS") == null;
        var buf: [32768]u8 = undefined;
        const src: []const u8 = if (units) text else blk: {
            const prefix = "#define TF_SIMD_FRAGS 1\n";
            if (prefix.len + text.len <= buf.len) {
                @memcpy(buf[0..prefix.len], prefix);
                @memcpy(buf[prefix.len..][0..text.len], text);
                break :blk buf[0 .. prefix.len + text.len];
            }
            const alloc = try std.heap.page_allocator.alloc(u8, prefix.len + text.len);
            @memcpy(alloc[0..prefix.len], prefix);
            @memcpy(alloc[prefix.len..], text);
            break :blk alloc;
        };
        defer if (!units and src.ptr != &buf) std.heap.page_allocator.free(src);
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return .{
            .f32 = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_mma_f32", false),
            .bf16 = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_mma_bf16", false),
            .units = units,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.f32.deinit();
        p.bf16.deinit();
    }
};

pub fn check(c: Call) !void {
    if (c.rows == 0 or c.k == 0 or c.k % 32 != 0 or c.n == 0 or c.n % 32 != 0) return error.BadFp8Shape;
}

/// X [rows][K] bf16, W [N][K] E4M3, S [N/32][K/32] E8M0, Y [rows][N]; each output depends only on its own row and K.
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, s: Ref, y: Ref, c: Call) !void {
    try check(c);
    const args = Args{ .K = c.k, .N = c.n, .R = c.rows };
    e.setPipeline(if (c.out == .f32) p.f32 else p.bf16);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(s.buf, s.off, 2);
    e.setBuffer(y.buf, y.off, 3);
    e.setValue(args, 4);
    const gx = if (p.units) (c.n + nax_tile - 1) / nax_tile else c.n / 32;
    const gy = if (p.units) (c.rows + nax_tile - 1) / nax_tile else (c.rows + row_tile - 1) / row_tile;
    e.dispatchGroups(mtl.Size.of(gx, gy, 1), mtl.Size.of(threads, 1, 1));
}
