//! The CUDA engines whose own family module opens them, before the registration table is consulted.
const std = @import("std");
const api = @import("engine_api");
const refusals = @import("cuda_refusal.zig");
const Allocator = std.mem.Allocator;

/// `opened`: a family outside the table answered (null: refused, `problem` set); `not_mine`: the table decides.
pub const Answer = union(enum) { not_mine, opened: ?api.Opened };

/// Drama's, ZONOS3's, Qwen4's and LFM2's own engines, by the model type each serves.
pub fn special(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !Answer {
    if (std.mem.eql(u8, o.model_type, "fish_omni")) return .{ .opened = try @import("drama_open.zig").open(a, gpa, io, o, problem) };
    if (std.mem.eql(u8, o.model_type, "zonos3")) return .{ .opened = try @import("zonos_open.zig").open(a, gpa, io, o, problem) };
    const qwen4 = @import("qwen4").family;
    const tfp6 = std.mem.eql(u8, o.model_type, "qwen4_exp") and qwen4.cuda_tfq6_pack.marked(io, o.dir);
    if (std.mem.eql(u8, o.model_type, "qwen4") or std.mem.eql(u8, o.model_type, "qwen4_text") or
        tfp6 or qwen4.moe_quant.matches(gpa, io, o.dir, o.model_type))
        return .{ .opened = try @import("qwen4_cuda.zig").open(a, gpa, io, o, problem) };
    const lfm2 = @import("lfm2.zig");
    if (!std.mem.eql(u8, o.model_type, lfm2.family.model_type)) return .not_mine;
    if (refusals.lfm2(o)) |why| {
        problem.* = why;
        return .{ .opened = null };
    }
    return .{ .opened = try lfm2.open(a, gpa, io, o, problem) };
}

/// The registry index `o` opens on: a family's own claim, then its model_type, then an alias, at the asked ranks.
pub fn select(comptime registry: anytype, a: Allocator, io: std.Io, o: api.Open) ?usize {
    const alias = @import("cuda_alias.zig");
    inline for (registry, 0..) |F, i| if (ranked(F, o) and alias.claims(F, a, io, o.model_type, o.dir)) return i;
    inline for (registry, 0..) |F, i| if (std.mem.eql(u8, o.model_type, F.model_type) and ranked(F, o)) return i;
    const at = alias.which(o.model_type); // indexes the production registry, which is what `select` is called with
    inline for (registry, 0..) |F, i| if (at == i and ranked(F, o)) return i;
    return null;
}

/// A family that names its `ranks` (--tp) opens only at them; another family of its model_type takes the rest.
pub fn ranked(comptime F: type, o: api.Open) bool {
    return !@hasDecl(F, "ranks") or o.tp == F.ranks;
}

test "a family that names its ranks opens only at them; one that names none at any" {
    const Two = struct {
        pub const ranks: u32 = 2;
    };
    const Any = struct {};
    try std.testing.expect(ranked(Two, .{ .dir = "d", .model_type = "m", .tp = 2 }));
    try std.testing.expect(!ranked(Two, .{ .dir = "d", .model_type = "m" }));
    try std.testing.expect(ranked(Any, .{ .dir = "d", .model_type = "m", .tp = 2 }));
    try std.testing.expect(ranked(Any, .{ .dir = "d", .model_type = "m" }));
}

test {
    _ = @import("cuda_select_test.zig");
}
