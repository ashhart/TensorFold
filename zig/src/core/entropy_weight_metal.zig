//! Entropy-coded MXFP4 and FP8 weights on Metal (core/entropy_weight_decode.metal): a row's product, or the bytes.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const weight = @import("entropy_weight.zig");

pub const Ref = @import("block_rows.zig").Ref;

/// The library's text: `ctl` plants a contract control (0: none).
pub fn source(a: std.mem.Allocator, ctl: u8) ![]u8 {
    return std.fmt.allocPrint(a, "#define TF_CTL {d}\n{s}", .{ ctl, ks.core_entropy_weight_decode });
}

/// A coded tensor in device memory: the words, starts and table of entropy_weight.Coded.
pub const Weights = struct { kind: weight.Kind, shape: weight.Shape, words: Ref, starts: Ref, table: Ref };

/// Refuses shapes the row kernels cannot sum: FP8 rows take 8 to 32 chains and at most 32 groups a chain.
pub fn check(kind: weight.Kind, s: weight.Shape) !void {
    try s.check();
    if (kind == .fp8 and (s.chains < 8 or s.groups / s.chains > 32)) return error.UnsupportedEntropyRows;
}

pub const Pipes = struct {
    mxfp4_rows: mtl.Pipeline,
    fp8_rows: mtl.Pipeline,
    mxfp4_unpack: mtl.Pipeline,
    fp8_unpack: mtl.Pipeline,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, ctl: u8) !Pipes {
        const text = try source(a, ctl);
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var out: Pipes = undefined;
        var made: usize = 0;
        const names = [_][]const u8{ "tf_ewd_mxfp4_rows", "tf_ewd_fp8_rows", "tf_ewd_mxfp4_unpack", "tf_ewd_fp8_unpack" };
        const slots = [_]*mtl.Pipeline{ &out.mxfp4_rows, &out.fp8_rows, &out.mxfp4_unpack, &out.fp8_unpack };
        errdefer for (slots[0..made]) |s| s.deinit();
        for (names, slots) |name, s| {
            s.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
            if (s.simdWidth() != weight.lanes) return error.UnsupportedEntropyPipeline;
        }
        return out;
    }

    pub fn deinit(p: Pipes) void {
        for ([_]mtl.Pipeline{ p.mxfp4_rows, p.fp8_rows, p.mxfp4_unpack, p.fp8_unpack }) |q| q.deinit();
    }

    /// y f32 [rows] = W x, x a bf16 row [groups * 32] at a multiple of 4; FP8 adds scales [rows / 32, up][groups].
    pub fn product(p: Pipes, e: mtl.ComputeEncoder, w: Weights, x: Ref, scales: ?Ref, y: Ref) !void {
        try check(w.kind, w.shape);
        if ((scales != null) != (w.kind == .fp8)) return error.EntropyScales;
        bind(e, if (w.kind == .mxfp4) p.mxfp4_rows else p.fp8_rows, w);
        e.setBuffer(x.buf, x.off, 4);
        e.setBuffer(y.buf, y.off, 5);
        if (scales) |s| e.setBuffer(s.buf, s.off, 6);
        launch(e, w.shape);
    }

    /// The checkpoint's codes [rows][groups] of 16 or 32 bytes, at a multiple of 4; MXFP4's scales [rows][groups].
    pub fn unpack(p: Pipes, e: mtl.ComputeEncoder, w: Weights, codes: Ref, scales: ?Ref) !void {
        try w.shape.check();
        if ((scales != null) != (w.kind == .mxfp4)) return error.EntropyScales;
        bind(e, if (w.kind == .mxfp4) p.mxfp4_unpack else p.fp8_unpack, w);
        e.setBuffer(codes.buf, codes.off, 4);
        if (scales) |s| e.setBuffer(s.buf, s.off, 5);
        launch(e, w.shape);
    }

    fn bind(e: mtl.ComputeEncoder, pipe: mtl.Pipeline, w: Weights) void {
        e.setPipeline(pipe);
        for ([_]Ref{ w.words, w.starts, w.table }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setValue(w.shape, 3);
    }

    /// One SIMD group a strip.
    fn launch(e: mtl.ComputeEncoder, s: weight.Shape) void {
        e.dispatchGroups(mtl.Size.of(s.strips(), 1, 1), mtl.Size.of(weight.lanes, 1, 1));
    }
};

test "FP8 rows need 8 chains or more and at most 32 groups a chain; MXFP4 takes any shape the codec does" {
    try check(.fp8, .{ .rows = 1280, .groups = 160 });
    try check(.fp8, .{ .rows = 1024, .groups = 304, .chains = 16 });
    try std.testing.expectError(error.UnsupportedEntropyRows, check(.fp8, .{ .rows = 1024, .groups = 304 }));
    try std.testing.expectError(error.UnsupportedEntropyRows, check(.fp8, .{ .rows = 8, .groups = 8, .chains = 4 }));
    try check(.mxfp4, .{ .rows = 2880, .groups = 90, .chains = 2 });
    try std.testing.expectError(error.BadEntropyShape, check(.mxfp4, .{ .rows = 2880, .groups = 90 }));
}
