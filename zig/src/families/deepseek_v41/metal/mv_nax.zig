//! DeepSeek V4.1 BF16 prompt projections on M5+ Metal 4 NAX (direct device tensors, zero TGSM).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Call = struct { k: u32, n: u32, rows: u32, out: Out = .f32 };

const Args = extern struct { k: u32, n: u32, rows: u32 };

pub fn available(device: mtl.Device) bool {
    return device.tensorUnits() and mtl.objc.osVersion().major >= 26;
}

pub const Pipelines = struct {
    n64: [2]mtl.Pipeline,
    n32: [2]mtl.Pipeline,

    pub fn load(device: mtl.Device) !?Pipelines {
        if (!available(device)) return null;
        return try loadSource(device, sources.dsv41.mv_nax);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        p.n64[0] = try mtl.Pipeline.init(device, lib, "tf_dsv41_mv_nax_64_f32", false);
        errdefer p.n64[0].deinit();
        p.n64[1] = try mtl.Pipeline.init(device, lib, "tf_dsv41_mv_nax_64_bf16", false);
        errdefer p.n64[1].deinit();
        p.n32[0] = try mtl.Pipeline.init(device, lib, "tf_dsv41_mv_nax_32_f32", false);
        errdefer p.n32[0].deinit();
        p.n32[1] = try mtl.Pipeline.init(device, lib, "tf_dsv41_mv_nax_32_bf16", false);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.n64) |x| x.deinit();
        for (p.n32) |x| x.deinit();
    }
};

pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, c: Call) !void {
    if (c.rows == 0 or c.k == 0 or c.n == 0) return error.BadMvMmaShape;
    const oi: usize = @backingInt(c.out);
    const use64 = c.n >= 64;
    const bn: u32 = if (use64) 64 else 32;
    e.setPipeline(if (use64) p.n64[oi] else p.n32[oi]);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(y.buf, y.off, 2);
    e.setValue(Args{ .k = c.k, .n = c.n, .rows = c.rows }, 3);
    e.dispatchGroups(mtl.Size.of((c.n + bn - 1) / bn, (c.rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
}
