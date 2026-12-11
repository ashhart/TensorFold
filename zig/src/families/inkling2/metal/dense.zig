//! Prompt projections on simdgroup matrices (pre-M5) and register-tiled outer products (M5+), bit-equal to matvec.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_metal");
const plan = @import("dense_plan.zig");
const mv = @import("../../../core/bf16_matvec.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

pub const multi_names = [_][:0]const u8{ "sp_matvec_1_o2", "sp_matvec_1_o4", "sp_matvec_1_o8" };

pub fn multiIndex(variant: usize, count: mv.Count) ?usize {
    if (variant != 0) return null;
    return switch (count) {
        .one => null,
        .two => 0,
        .four => 1,
        .eight => 2,
    };
}

pub fn groups(n: usize, rows: usize, count: mv.Count) usize {
    return mv.groups(n, mv.forRows(rows, count));
}

/// Rows of x [rows][k] against a bf16 weight [n][k] into y [rows][ldy]; n is a multiple of 8 and k of 256.
pub const Call = plan.Call;

/// Under this many rows a launch reads the weights for too few of them: the matvec kernels are as fast.
pub const min_rows = plan.min_rows;

/// Under this many rows on M5+, matvec keeps more threadgroups active with no staging overhead.
pub const tiled_min_rows = plan.tiled_min_rows;

const tile = 16;
const threads = 128;
pub const tiled_tile: u32 = 16;
pub const tiled_threads: u32 = 256;

pub const Mma = struct {
    pipe: mtl.Pipeline,

    /// Null where the GPU has tensor units, which take register-tiled projections instead.
    pub fn load(device: mtl.Device) !?Mma {
        if (device.tensorUnits()) return null;
        return try loadSource(device, src.dense_mma);
    }

    /// The kernel from `text`; the contract's controls pass an edited one.
    pub fn loadSource(device: mtl.Device, text: []const u8) !Mma {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return .{ .pipe = try mtl.Pipeline.init(device, lib, "tf_ink2_dense_mma", false) };
    }

    pub fn deinit(m: Mma) void {
        m.pipe.deinit();
    }

    /// A call the kernel takes.
    pub fn valid(c: Call) bool {
        return plan.valid(c);
    }

    /// A call worth the kernel: the matvec kernels serve fewer rows than `min_rows`.
    pub fn serves(c: Call) bool {
        return plan.mma(c);
    }

    pub fn launch(m: Mma, e: mtl.ComputeEncoder, x: Ref, w: Ref, out: Ref, c: Call) void {
        encodeLaunch(mtl.ComputeEncoder, m.pipe, e, x, w, out, c);
    }

    pub fn encodeLaunch(comptime Encoder: type, pipe: anytype, e: Encoder, x: Ref, w: Ref, out: Ref, c: Call) void {
        std.debug.assert(valid(c));
        for ([_]Ref{ x, w }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
        e.setValue(c, 2);
        e.setBuffer(out.buf, out.off, 3);
        e.setPipeline(pipe);
        e.dispatchGroups(mtl.Size.of((c.n + tile - 1) / tile, (c.rows + tile - 1) / tile, 1), mtl.Size.of(threads, 1, 1));
    }
};

pub const Tiled = struct {
    pipe: mtl.Pipeline,

    /// Loaded where the GPU has tensor units (M5+), where `Mma`'s 32 fragments spill registers.
    pub fn load(device: mtl.Device) !?Tiled {
        if (!device.tensorUnits()) return null;
        return try loadSource(device, src.dense_tiled);
    }

    /// The kernel from `text`; contracts and tests pass edited or unedited source on any GPU.
    pub fn loadSource(device: mtl.Device, text: []const u8) !Tiled {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const pipe = try mtl.Pipeline.init(device, lib, "tf_ink2_dense_tiled", false);
        errdefer pipe.deinit();
        if (pipe.maxThreads() < tiled_threads) return error.Inkling2Threads;
        return .{ .pipe = pipe };
    }

    pub fn deinit(t: Tiled) void {
        t.pipe.deinit();
    }

    /// A call the kernel takes: n is a multiple of 8 and k of 256.
    pub fn valid(c: Call) bool {
        return Mma.valid(c);
    }

    /// A call worth the kernel on M5+: fewer rows than `tiled_min_rows` take matvec.
    pub fn serves(c: Call) bool {
        return plan.tiled(c);
    }

    /// Grid `(row_tiles, col_tiles, 1)` keeps each 16-column weight strip hot in L2 across row tiles.
    pub fn grid(c: Call) mtl.Size {
        return mtl.Size.of((c.rows + tiled_tile - 1) / tiled_tile, (c.n + tiled_tile - 1) / tiled_tile, 1);
    }

    pub fn launch(t: Tiled, e: mtl.ComputeEncoder, x: Ref, w: Ref, out: Ref, c: Call) void {
        encodeLaunch(mtl.ComputeEncoder, t.pipe, e, x, w, out, c);
    }

    /// Encoder-generic launch so host tests verify exact grid, threadgroup, buffer offsets, and arguments.
    pub fn encodeLaunch(comptime Encoder: type, pipe: anytype, e: Encoder, x: Ref, w: Ref, out: Ref, c: Call) void {
        std.debug.assert(valid(c));
        for ([_]Ref{ x, w }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
        e.setValue(c, 2);
        e.setBuffer(out.buf, out.off, 3);
        e.setPipeline(pipe);
        e.dispatchGroups(grid(c), mtl.Size.of(tiled_threads, 1, 1));
    }
};

/// Six matvec argument entries in Q, K, V, relative, sink and gate order.
pub const VisitArgs = extern struct { a: [6]Call };

/// One launch for all six visit projections, with the core matvec row variants.
pub const VisitDense = struct {
    pipes: [6]mtl.Pipeline,

    pub fn variant(rows: u32) usize {
        std.debug.assert(rows > 0 and rows <= 32);
        return if (rows <= 1) 0 else if (rows <= 2) 1 else if (rows <= 4) 2 else if (rows <= 8) 3 else if (rows <= 16) 4 else 5;
    }

    /// This pipeline is independent of the GPU's prompt-projection strategy.
    pub fn load(device: mtl.Device) !VisitDense {
        return loadSource(device, src.dense_tiled);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !VisitDense {
        const lib = try mtl.Library.fromSource(device, text, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        defer lib.deinit();
        var out: VisitDense = undefined;
        var made: usize = 0;
        errdefer for (out.pipes[0..made]) |p| p.deinit();
        for ([_]u32{ 1, 2, 4, 8, 16, 32 }, 0..) |rows, i| {
            var buf: [40]u8 = undefined;
            const name = try std.fmt.bufPrintSentinel(&buf, "tf_ink2_visit_matvec_{d}", .{rows}, 0);
            out.pipes[i] = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
            if (out.pipes[i].maxThreads() < 256) return error.Inkling2Threads;
        }
        return out;
    }

    pub fn deinit(v: VisitDense) void {
        for (v.pipes) |p| p.deinit();
    }

    pub fn valid(a: VisitArgs) bool {
        for (a.a) |c| if (!Mma.valid(c) or c.rows > 32 or c.ldy != c.n or c.rows != a.a[0].rows or c.k != a.a[0].k) return false;
        return true;
    }

    pub fn totalN(a: VisitArgs) u32 {
        var total: u32 = 0;
        for (a.a) |c| total += c.n;
        return total;
    }

    pub fn launch(v: VisitDense, e: mtl.ComputeEncoder, inputs: [3]Ref, weights: [6]Ref, outputs: [6]Ref, a: VisitArgs) void {
        encodeLaunch(mtl.ComputeEncoder, v.pipes[variant(a.a[0].rows)], e, inputs, weights, outputs, a);
    }

    /// Slots 0-2 are Q/K/V, 4-9 weights and 10-15 outputs; slot 3 carries widths.
    pub fn encodeLaunch(comptime Encoder: type, pipe: anytype, e: Encoder, inputs: [3]Ref, weights: [6]Ref, outputs: [6]Ref, a: VisitArgs) void {
        std.debug.assert(valid(a));
        for (inputs, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
        e.setValue(a, 3);
        for (weights, 0..) |b, i| e.setBuffer(b.buf, b.off, i + 4);
        for (outputs, 0..) |b, i| e.setBuffer(b.buf, b.off, i + 10);
        e.setPipeline(pipe);
        e.dispatchGroups(mtl.Size.of(totalN(a) / 8, 1, 1), mtl.Size.of(256, 1, 1));
    }
};
