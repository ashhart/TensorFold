//! The production CUDA selector (`cuda_open.select`) over stand-in families: rank filtering and claims, as on main.
const std = @import("std");
const api = @import("engine_api");
const select = @import("cuda_open.zig").select;
const t = std.testing;

/// Two families of one model_type, as main's two Ricursive variants: one serves any --tp, one only --tp 2.
const Any = struct {
    pub const model_type = "tf_select_twin";
};
const Two = struct {
    pub const model_type = "tf_select_twin";
    pub const ranks: u32 = 2;
};

/// A two-rank family that takes another family's model_type by its own check of the checkpoint (as Mini's EXL3 pack).
const Claimer = struct {
    pub const model_type = "tf_select_claimer";
    pub const also_model_types: []const []const u8 = &.{"tf_select_twin"};
    pub const ranks: u32 = 2;
    var probes: usize = 0;
    pub fn claims(_: std.mem.Allocator, _: std.Io, dir: []const u8) bool {
        probes += 1;
        return std.mem.eql(u8, dir, "ours");
    }
};

/// A family of an unrelated model_type whose probe would take anything: it must never run.
const Unrelated = struct {
    pub const model_type = "tf_select_unrelated";
    var probes: usize = 0;
    pub fn claims(_: std.mem.Allocator, _: std.Io, _: []const u8) bool {
        probes += 1;
        return true;
    }
};

fn open(model_type: []const u8, dir: []const u8, tp: u32) api.Open {
    return .{ .dir = dir, .model_type = model_type, .tp = tp };
}

fn pick(comptime registry: anytype, o: api.Open) ?usize {
    return select(registry, t.allocator, t.io, o);
}

test "inkling2_loop routing: the selector keeps main's rank filter for two families of one model_type, in either order" {
    const two_first = .{ Two, Any };
    try t.expectEqual(@as(?usize, 1), pick(two_first, open("tf_select_twin", "d", 1)));
    try t.expectEqual(@as(?usize, 0), pick(two_first, open("tf_select_twin", "d", 2)));
    const any_first = .{ Any, Two };
    try t.expectEqual(@as(?usize, 0), pick(any_first, open("tf_select_twin", "d", 1)));
    try t.expectEqual(@as(?usize, 0), pick(any_first, open("tf_select_twin", "d", 2)));
    try t.expectEqual(@as(?usize, null), pick(.{Two}, open("tf_select_twin", "d", 1)));
}

test "inkling2_loop routing: a claim at its ranks goes before the model_type's own family; else that family opens" {
    Claimer.probes = 0;
    Unrelated.probes = 0;
    const registry = .{ Unrelated, Any, Claimer };
    try t.expectEqual(@as(?usize, 2), pick(registry, open("tf_select_twin", "ours", 2)));
    try t.expectEqual(@as(?usize, 1), pick(registry, open("tf_select_twin", "theirs", 2)));
    try t.expectEqual(@as(?usize, 1), pick(registry, open("tf_select_twin", "ours", 1))); // one rank: no claim asked
    try t.expectEqual(@as(usize, 2), Claimer.probes);
    try t.expectEqual(@as(?usize, 2), pick(registry, open("tf_select_claimer", "theirs", 2))); // its own name
    try t.expectEqual(@as(usize, 0), Unrelated.probes);
    const before = Claimer.probes;
    try t.expectEqual(@as(?usize, null), pick(registry, open("tf_select_elsewhere", "ours", 2)));
    try t.expectEqual(before, Claimer.probes); // another model_type never runs a probe
    try t.expectEqual(@as(usize, 0), Unrelated.probes);
}
