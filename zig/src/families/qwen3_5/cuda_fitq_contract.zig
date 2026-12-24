//! The FITQ records a Qwen3.5 CUDA engine reads, checked against its geometry by the dry run, before device bytes.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const storage = @import("cuda_fitq_storage.zig");

const Record = core.fitq.Record;

/// Projection `name` as the dense kit packs it: a packed or plain8 [n, k] record whose kernel layout exists.
pub fn projection(index: core.fitq.Index, name: []const u8, n: usize, k: usize) !void {
    if (index.isFitq2()) return error.UnsupportedFitqVersion;
    const r = index.find(name) orelse {
        std.log.warn("FITQ: no packed projection {s}", .{name});
        return error.MissingTensor;
    };
    if (!storage.served(r)) {
        std.log.warn("FITQ {s}: kind {t}, rank {d}: not a packed or plain8 matrix", .{ name, r.kind, r.rank });
        return error.UnexpectedTensor;
    }
    if (r.shape[0] != n or r.shape[1] != k) {
        std.log.warn("FITQ {s}: [{d}, {d}], expected [{d}, {d}]", .{ name, r.shape[0], r.shape[1], n, k });
        return error.UnexpectedTensor;
    }
    const n32 = std.math.cast(u32, n) orelse return error.FitqShape;
    const k32 = std.math.cast(u32, k) orelse return error.FitqShape;
    _ = cuda.fitq.layout(try storage.recordCode(r), n32, k32) catch |err| {
        std.log.warn("FITQ {s}: [{d}, {d}] has no dense kernel layout", .{ name, n, k });
        return err;
    };
}

/// The embedding as rows the reference decoder returns unchanged: int8row, packedrow, or an unrotated matrix.
pub fn embedding(r: *const Record, vocab: usize, hidden: usize) !void {
    if (r.isFitq2()) return error.UnsupportedFitqVersion;
    if (r.rank != 2 or r.shape[0] != vocab or r.shape[1] != hidden) {
        std.log.warn("FITQ {s}: rank {d} [{d}, {d}], expected [{d}, {d}]", .{ r.name, r.rank, r.shape[0], r.shape[1], vocab, hidden });
        return error.UnexpectedTensor;
    }
    const matrix = r.kind == .@"packed" or r.kind == .plain8;
    if (r.kind == .exact or r.kind == .signs or (matrix and (r.rot_in > 1 or r.rot_out > 1))) {
        std.log.warn("FITQ {s}: kind {t}, rotations {d} in and {d} out: not served as embedding rows", .{ r.name, r.kind, r.rot_in, r.rot_out });
        return error.UnexpectedTensor;
    }
}

fn record(kind: core.fitq.Kind, n: usize, k: usize) Record {
    var shape: @FieldType(Record, "shape") = @splat(1);
    shape[0] = n;
    shape[1] = k;
    return .{ .name = "w", .kind = kind, .layer = 0, .role = "", .rank = 2, .shape = shape, .code = if (kind == .@"packed") .t4 else null };
}

test "FITQ contract: projections past the dense kernel layout or u32 widths are refused before any bytes" {
    const t = std.testing;
    var one = [_]Record{record(.plain8, 16, cuda.fitq.host.max_k)};
    const index: core.fitq.Index = .{ .records = &one };
    try projection(index, "w", 16, cuda.fitq.host.max_k);
    one[0].shape[1] = cuda.fitq.host.max_k + 16;
    try t.expectError(error.FitqShape, projection(index, "w", 16, cuda.fitq.host.max_k + 16));
    one[0] = record(.@"packed", (@as(usize, 1) << 32) + 16, 16);
    try t.expectError(error.FitqShape, projection(index, "w", (@as(usize, 1) << 32) + 16, 16));
    one[0] = record(.int8row, 16, 16);
    try t.expectError(error.UnexpectedTensor, projection(index, "w", 16, 16));
    try t.expectError(error.MissingTensor, projection(index, "v", 16, 16));
}

test "FITQ contract: embeddings decode as rows only when nothing rotates them" {
    const t = std.testing;
    for ([_]core.fitq.Kind{ .int8row, .packedrow, .plain8, .@"packed" }) |kind| try embedding(&record(kind, 32, 64), 32, 64);
    var r = record(.plain8, 32, 64);
    r.rot_in = 64;
    try t.expectError(error.UnexpectedTensor, embedding(&r, 32, 64));
    r = record(.@"packed", 32, 64);
    r.rot_out = 16;
    try t.expectError(error.UnexpectedTensor, embedding(&r, 32, 64));
    try t.expectError(error.UnexpectedTensor, embedding(&record(.exact, 32, 64), 32, 64));
    try t.expectError(error.UnexpectedTensor, embedding(&record(.int8row, 32, 64), 32, 128));
}
