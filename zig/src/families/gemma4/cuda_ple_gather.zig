//! gemma4_ple_gather.cu: the opt-in fused per-layer gather (TF_CUDA_GEMMA4_FUSED_PLE_GATHER); no default open loads it.
const std = @import("std");
const cuda = @import("cuda");
const contract = @import("core").gemma4_ple_gather;

/// The image's kernels, by the table's stored element (contract.Dtype order).
pub const symbols = [_][:0]const u8{ "tf_gemma4_ple_gather_bf16", "tf_gemma4_ple_gather_f16" };

/// Threads a (row, part), as tf_gemma4_ple_rows.
pub const threads = 64;

/// The build's gemma4_ple_gather fatbin, as zig/build/gemma4_cuda.zig hands it over; empty in host-only builds.
const image: []const u8 = if (cuda.kernels.available) &Image.bytes else &.{};
const Image = struct {
    const bytes align(16) = @embedFile("fatbin_gemma4_ple_gather").*;
};

pub const PleGather = struct {
    mod: cuda.Module,
    fns: [symbols.len]cuda.Function,

    pub fn load(d: *const cuda.Driver) !PleGather {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, image);
        errdefer mod.unload();
        var g: PleGather = .{ .mod = mod, .fns = undefined };
        for (&g.fns, symbols) |*f, name| f.* = try mod.function(name);
        return g;
    }

    pub fn unload(g: *PleGather) void {
        g.mod.unload();
    }

    /// out [rows, count, 256]; a token id past the table sets the fault word and leaves its row unwritten.
    pub fn run(g: *const PleGather, s: cuda.Stream, b: contract.Device, l: contract.Layout, rows: usize, c: contract.Scalars) !void {
        var a = try args(b, l, rows, c);
        if (rows == 0) return;
        try cuda.launch.launch(g.fns[@backingInt(l.dtype)], .{ .grid = .{ .x = @intCast(rows), .y = l.count, .z = 1 }, .block = .{ .x = threads } }, s, &a);
    }
};

/// The checked launch's arguments in the kernels' parameter order.
pub fn args(b: contract.Device, l: contract.Layout, rows: usize, c: contract.Scalars) contract.Error!cuda.Args {
    try contract.checkDevice(l, rows, b);
    try contract.checkScalars(c);
    var a: cuda.Args = .{};
    for ([_]u64{ b.ids, b.p, b.table, b.w, b.out, b.fault }) |v| a.add(v);
    a.add(@as(i32, @intCast(l.count)));
    a.add(@as(i32, @intCast(l.first)));
    a.add(@as(i64, @intCast(l.stride)));
    a.add(l.vocab);
    for ([_]f32{ c.scale, c.token, c.mix, c.eps }) |v| a.add(v);
    return a;
}
