//! Prompt matvecs on Metal simdgroup MMA: bit-equal to metal_mv.zig at >= 16 rows and K >= 32.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Call = struct { k: u32, n: u32, rows: u32, out: Out = .f32 };

const Args = extern struct { k: u32, n: u32, rows: u32 };

pub const row_tile = 16;
pub const col_tile = 16;
pub const threads = 128;

pub const names = [2][:0]const u8{ "tf_dsv41_mv_mma_f32", "tf_dsv41_mv_mma_bf16" };
pub const nax_names = [2][:0]const u8{ "tf_dsv41_mv_nax_f32", "tf_dsv41_mv_nax_bf16" };
pub const nax_row_tile = 64;
pub const nax_col_tile = 64;
pub const nax_min_rows = 256;
pub const nax_threads = 128;

pub const Nax = struct {
    f32: mtl.Pipeline,
    bf16: mtl.Pipeline,

    pub fn deinit(n: *Nax) void {
        n.f32.deinit();
        n.bf16.deinit();
    }
};

pub const Pipelines = struct {
    f32: mtl.Pipeline,
    bf16: mtl.Pipeline,
    nax: ?Nax = null,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadWith(device, false);
    }

    pub fn loadWith(device: mtl.Device, enable_nax: bool) !Pipelines {
        return loadSourceWith(device, sources.dsv41.mv_mma, enable_nax and device.tensorUnits());
    }

    /// The same kernels from other text: the contract's planted controls prefix a TF_CTL define.
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        return loadSourceWith(device, text, false);
    }

    pub fn loadSourceWith(device: mtl.Device, text: []const u8, enable_nax: bool) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const f32_pipe = try mtl.Pipeline.init(device, lib, names[0], false);
        errdefer f32_pipe.deinit();
        const bf16_pipe = try mtl.Pipeline.init(device, lib, names[1], false);
        errdefer bf16_pipe.deinit();
        var p: Pipelines = .{ .f32 = f32_pipe, .bf16 = bf16_pipe };
        if (enable_nax) {
            const nf32 = try mtl.Pipeline.init(device, lib, nax_names[0], false);
            errdefer nf32.deinit();
            const nbf16 = try mtl.Pipeline.init(device, lib, nax_names[1], false);
            p.nax = .{ .f32 = nf32, .bf16 = nbf16 };
        }
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.f32.deinit();
        p.bf16.deinit();
        if (p.nax) |*n| n.deinit();
    }
};

pub fn check(c: Call) !void {
    if (c.rows == 0 or c.k == 0 or c.n == 0) return error.BadMvMmaShape;
}

/// Runtime dispatch to NAX: full 64x64 tiles, at least 256 rows, with no K tail.
pub fn naxEligible(c: Call) bool {
    return c.rows >= nax_min_rows and c.rows % nax_row_tile == 0 and
        c.n % nax_col_tile == 0 and c.k % 32 == 0;
}

/// x [rows][k] bf16, w [n][k] bf16, y [rows][n]; each output equals metal_mv.zig bit for bit.
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, c: Call) !void {
    try check(c);
    if (p.nax) |*np| {
        if (naxEligible(c)) return encodeNaxPipe(np, e, x, w, y, c);
    }
    e.setPipeline(if (c.out == .f32) p.f32 else p.bf16);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(y.buf, y.off, 2);
    e.setValue(Args{ .k = c.k, .n = c.n, .rows = c.rows }, 3);
    e.dispatchGroups(mtl.Size.of((c.n + col_tile - 1) / col_tile, (c.rows + row_tile - 1) / row_tile, 1), mtl.Size.of(threads, 1, 1));
}

/// Encode the NAX kernel directly, including shapes its runtime guard would leave to the exact MMA path.
pub fn encodeNax(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, c: Call) !void {
    try check(c);
    const np = if (p.nax) |*n| n else return error.NaxUnavailable;
    return encodeNaxPipe(np, e, x, w, y, c);
}

fn encodeNaxPipe(np: *const Nax, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, c: Call) !void {
    e.setPipeline(if (c.out == .f32) np.f32 else np.bf16);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(y.buf, y.off, 2);
    e.setValue(Args{ .k = c.k, .n = c.n, .rows = c.rows }, 3);
    e.dispatchGroups(mtl.Size.of((c.n + nax_col_tile - 1) / nax_col_tile, (c.rows + nax_row_tile - 1) / nax_row_tile, 1), mtl.Size.of(nax_threads, 1, 1));
}

test "dsv41 mv nax dispatch accepts only full aligned 64x64 tiles" {
    try std.testing.expect(naxEligible(.{ .k = 5120, .n = 384, .rows = 4096 }));
    try std.testing.expect(naxEligible(.{ .k = 5120, .n = 64, .rows = 256 }));
    try std.testing.expect(!naxEligible(.{ .k = 5120, .n = 32, .rows = 4096 }));
    try std.testing.expect(!naxEligible(.{ .k = 5120, .n = 63, .rows = 256 }));
    try std.testing.expect(!naxEligible(.{ .k = 5120, .n = 384, .rows = 255 }));
    try std.testing.expect(!naxEligible(.{ .k = 513, .n = 384, .rows = 4096 }));
    try std.testing.expect(!naxEligible(.{ .k = 5120, .n = 384, .rows = 300 }));
}
