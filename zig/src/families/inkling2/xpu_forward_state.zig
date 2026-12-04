//! The forward's view of an `xpu_state.State`: per visit the K and V rings of slot 0 and the four conv states, the log.
const std = @import("std");
const attention = @import("xpu_attention.zig");
const fwd = @import("xpu_forward.zig");

pub const Owned = struct {
    state: fwd.State,
    gpa: std.mem.Allocator,

    pub fn deinit(o: *Owned) void {
        o.gpa.free(o.state.k);
        o.gpa.free(o.state.v);
        o.gpa.free(o.state.conv);
        o.* = undefined;
    }
};

fn ptr(a: u64) fwd.Ptr {
    return @ptrFromInt(a);
}

/// `s` is an `xpu_state.State(Dev)` instance; the slices live until `deinit`, the card memory stays the state's.
pub fn view(gpa: std.mem.Allocator, s: anytype) !Owned {
    const shape = &s.shape;
    const n = shape.n;
    const k = try gpa.alloc(fwd.Ptr, n);
    errdefer gpa.free(k);
    const v = try gpa.alloc(fwd.Ptr, n);
    errdefer gpa.free(v);
    const conv = try gpa.alloc([4]fwd.Ptr, n);
    errdefer gpa.free(conv);
    var global: ?attention.Layer = null;
    var sliding: ?attention.Layer = null;
    var elems: [2]usize = .{ 0, 0 };
    for (0..n) |i| {
        const vi: u32 = @intCast(i);
        k[i] = ptr(s.ring(vi, 0, 0));
        v[i] = ptr(s.ring(vi, 1, 0));
        for (0..4) |kind| conv[i][kind] = ptr(s.conv(@intCast(kind), vi, 0));
        const x = shape.v[i];
        if (x.global and global == null) {
            global = .{ .window = 0, .ring = x.ring, .chunk = attention.global_chunk };
            elems[0] = @intCast(shape.ringBytes(vi) / 2);
        } else if (!x.global and sliding == null) {
            sliding = .{ .window = shape.window, .ring = x.ring, .chunk = attention.sliding_chunk };
            elems[1] = @intCast(shape.ringBytes(vi) / 2);
        }
    }
    return .{ .gpa = gpa, .state = .{
        .k = k,
        .v = v,
        .conv = conv,
        .global = global orelse return error.Inkling2StateLayout,
        .sliding = sliding orelse return error.Inkling2StateLayout,
        .slot_elems = elems,
        .log = ptr(s.log()),
        .slots = s.nslots,
    } };
}
