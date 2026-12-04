//! Per-tensor activation flags and load-time shared-group validation.
const std = @import("std");
const tfq6 = @import("tfq3_format.zig").tfq6;

pub fn uniformMoe(layer: []const u8, metas: []align(1) const tfq6.Tfp6TensorMeta) !bool {
    if (metas.len == 0) return error.InvalidTfq6Shard;
    const a8 = metas[0].hasA8();
    for (metas[1..]) |*m| {
        if (m.hasA8() != a8) {
            std.debug.print("TFQ mixed A8 group {s}: tensors {s} and {s}\n", .{ layer, metas[0].nameSlice(), m.nameSlice() });
            return error.Tfq6MixedA8Group;
        }
    }
    return a8;
}

pub fn validateDenseMetas(layer: []const u8, metas: []align(1) const tfq6.Tfp6TensorMeta) !void {
    for (metas, 0..) |*a, i| {
        if (!a.hasSu()) continue;
        for (metas[i + 1 ..]) |*b| {
            if (b.hasSu() and a.su_off == b.su_off and a.c == b.c and a.origC() == b.origC() and a.hasA8() != b.hasA8()) {
                std.debug.print("TFQ mixed A8 group {s}: tensors {s} and {s}\n", .{ layer, a.nameSlice(), b.nameSlice() });
                return error.Tfq6MixedA8Group;
            }
        }
    }
}

pub fn uniformProjections(group: anytype) !bool {
    if (group.len == 0) return error.InvalidTfq6Geometry;
    const a8 = group[0].w.prefersA8();
    for (group[1..]) |p| {
        if (p.w.prefersA8() != a8) {
            const first = &group[0].w.name;
            const next = &p.w.name;
            std.debug.print("TFQ mixed A8 shared group: tensors {s} and {s}\n", .{
                first[0 .. std.mem.indexOfScalar(u8, first, 0) orelse first.len],
                next[0 .. std.mem.indexOfScalar(u8, next, 0) orelse next.len],
            });
            return error.Tfq6MixedA8Group;
        }
    }
    return a8;
}

pub fn validateMoeBackend(layer: []const u8, metas: []align(1) const tfq6.Tfp6TensorMeta, a8: bool, has_gate: bool, experts: u32) !void {
    if (!a8) return;
    if (!has_gate or experts > 1024) {
        std.debug.print("TFQ unsupported A8 group {s}: tensor {s}, gated={}, experts={d}\n", .{ layer, metas[0].nameSlice(), has_gate, experts });
        return error.Tfq6A8MoeUnsupported;
    }
}
