//! Fallible post-load allocations, synchronization and warmup before the engine takes ownership.
const std = @import("std");
const cuda = @import("cuda");
const DeviceBuffer = cuda.DeviceBuffer;
const Round = @import("cuda_round.zig");
const tables_len = Round.bytes;

/// The FITQ kit's release after a successful load: the field is cleared, so an outer guard cannot free it twice.
pub fn releaseFitq(e: anytype) void {
    if (comptime !@hasField(@TypeOf(e.*), "fitq")) return;
    if (e.fitq) |k| k.deinit(e.gpa);
    e.fitq = null;
}

pub fn finish(e: anytype, io: std.Io, started: i96) !void {
    errdefer releaseFitq(e);
    errdefer if (e.kit) |k| k.deinit(e.gpa);
    errdefer if (comptime @hasField(@TypeOf(e.*), "tfq3")) if (e.tfq3) |t| t.deinit(e.gpa);
    errdefer if (comptime @hasField(@TypeOf(e.*), "tfq5")) if (e.tfq5) |t| t.deinit(e.gpa);
    e.tables = try DeviceBuffer.alloc(e.d, Round.tableBytes(e.stateEntries()));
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

pub fn loadWeights(e: anytype, io: std.Io, dir: []const u8, ck: anytype, sm: u32) !void {
    const g = e.g;
    if (g.exl3 or g.tfq3 or g.tfq5 or g.fitq) {
        try @import("cuda_tfq5_weights.zig").loadQuantized(e, e.gpa, io, e.d, dir, g, ck, sm, @import("cuda_solo.zig").passRows(e));
    } else {
        const weights = @import("cuda_weights.zig");
        // each projection as stored, packed from here; freed before the server counts what streams can use
        var stage = try DeviceBuffer.alloc(e.d, weights.stageBytes(g));
        defer stage.free();
        try weights.load(e, ck, &stage);
    }
}
