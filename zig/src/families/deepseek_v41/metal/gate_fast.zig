//! DeepSeek-V4.1 vectorized multi-row router gate (`dsv41_gate_fast_r{1,2,4}`): 4 warps/TG, ushort4, 0 TG mem.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

pub const Args = extern struct {
    rows: u32,
    k: u32,
    n: u32,
    x_stride: u32,
    bf16_w: u32,
};

comptime {
    std.debug.assert(@sizeOf(Args) == 20);
}

pub const Pipelines = struct {
    r1: mtl.Pipeline,
    r2: mtl.Pipeline,
    r4: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.gate_fast);
    }

    pub fn loadSource(device: mtl.Device, src: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const r1 = try mtl.Pipeline.init(device, lib, "dsv41_gate_fast_r1", false);
        errdefer r1.deinit();
        const r2 = try mtl.Pipeline.init(device, lib, "dsv41_gate_fast_r2", false);
        errdefer r2.deinit();
        const r4 = try mtl.Pipeline.init(device, lib, "dsv41_gate_fast_r4", false);
        return .{ .r1 = r1, .r2 = r2, .r4 = r4 };
    }

    pub fn deinit(p: *Pipelines) void {
        p.r1.deinit();
        p.r2.deinit();
        p.r4.deinit();
    }
};

/// Selects the multi-row tile height (`1`, `2`, or `4`) for a router gate call.
pub fn tileRows(rows: u32) u32 {
    return if (rows <= 1) 1 else if (rows == 2) 2 else 4;
}

/// `encode` without the trailing barrier, for a wave whose caller closes all of its independent writes.
pub fn encodeNoBarrier(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, d: Args) void {
    if (d.rows == 0 or d.n == 0) return;
    const rt = tileRows(d.rows);
    e.setPipeline(switch (rt) {
        1 => p.r1,
        2 => p.r2,
        else => p.r4,
    });
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(y.buf, y.off, 2);
    e.setValue(d, 3);
    e.dispatchGroups(.{ .width = (d.n + 3) / 4, .height = (d.rows + rt - 1) / rt }, .{ .width = 128 });
}

/// Computes `y[row][col] = dot(x[row], w[col])` (bf16 `x`, bf16 or f16 `w`, fp32 `y`) with a trailing barrier.
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, d: Args) void {
    if (d.rows == 0 or d.n == 0) return;
    encodeNoBarrier(p, e, x, w, y, d);
    e.barrier();
}

test "gate_fast tile selection covers 1, 2 and multi-row decode" {
    try std.testing.expectEqual(@as(u32, 1), tileRows(1));
    try std.testing.expectEqual(@as(u32, 2), tileRows(2));
    try std.testing.expectEqual(@as(u32, 4), tileRows(3));
    try std.testing.expectEqual(@as(u32, 4), tileRows(18));
}
