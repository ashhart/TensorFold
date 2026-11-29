//! Fallible post-load allocations, synchronization and warmup before the engine takes ownership.
const std = @import("std");
const cuda = @import("cuda");
const DeviceBuffer = cuda.DeviceBuffer;
const tables_len = @import("cuda_round.zig").bytes;

pub fn finish(e: anytype, io: std.Io, started: i96) !void {
    errdefer if (e.kit) |k| k.deinit(e.gpa);
    errdefer if (comptime @hasField(@TypeOf(e.*), "tfq3")) if (e.tfq3) |t| t.deinit(e.gpa);
    e.tables = try DeviceBuffer.alloc(e.d, tables_len);
    errdefer e.tables.free();
    e.staged = try cuda.HostBuffer.alloc(e.d, tables_len);
    errdefer e.staged.free();
    e.host_logits = try cuda.HostBuffer.alloc(e.d, e.verify_rows * e.g.vocab * 2);
    errdefer e.host_logits.free();
    try e.stream.synchronize();
    try e.finishWarm(io, started);
}

pub fn readGeometry(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, bound: ?*const @import("core").checkpoint_identity.Bound) !@import("cuda_geometry.zig").Geometry {
    const gmod = @import("cuda_geometry.zig");
    const b = bound orelse return gmod.Geometry.read(gpa, io, dir);
    try b.referenced();
    const bytes = try b.readConfig(gpa);
    defer gpa.free(bytes);
    var g = try gmod.parse(gpa, bytes);
    if (g.kinds.ct) {
        const idx = (try b.readIndex(gpa)) orelse return error.UnsupportedQwenQuantization;
        defer gpa.free(idx);
        g.kinds = try @import("cuda_modelopt.zig").ctKindsBytes(gpa, idx, g);
    }
    if (!g.moe() and !g.exl3 and (!g.kinds.modelopt or g.bf16) and cuda.tfq3_format.hasDense(gpa, io, dir))
        return error.Tfq3HandoffUnsupported;
    return g;
}

pub fn finishBound(e: anytype, io: std.Io, started: i96, bound: ?*const @import("core").checkpoint_identity.Bound) !void {
    if (bound) |b| try b.referenced();
    return finish(e, io, started);
}

pub fn loadWeights(e: anytype, io: std.Io, dir: []const u8, ck: anytype) !void {
    const g = e.g;
    if (g.exl3) {
        const x3w = @import("cuda_exl3_weights.zig");
        e.kit = try x3w.Kit.init(e.gpa, e.d, g, @import("cuda_solo.zig").passRows(e));
        errdefer e.kit.?.deinit(e.gpa);
        try x3w.load(e, ck);
    } else if (g.tfq3) {
        const tfq3w = @import("cuda_tfq3_weights.zig");
        e.tfq3 = try tfq3w.Kit.init(e.gpa, io, e.d, dir, g);
        errdefer e.tfq3.?.deinit(e.gpa);
        try tfq3w.load(e, ck);
    } else {
        const weights = @import("cuda_weights.zig");
        // each projection as stored, packed from here; freed before the server counts what streams can use
        var stage = try DeviceBuffer.alloc(e.d, weights.stageBytes(g));
        defer stage.free();
        try weights.load(e, ck, &stage);
    }
}
