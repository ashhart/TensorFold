//! #3619's default: a family takes it only where its own refusals accept the flags.
const std = @import("std");
const api = @import("engine_api");
const spill = @import("spill_default.zig");

const Family = struct {
    pub const model_type = "whole";
};

const OnlyConversations = struct {
    pub const model_type = "conv_only";
    pub const cuda_also_model_types = &.{"conv_alias"};
};

const NoDisk = struct {
    pub const model_type = "ram_only";
};

const OneRank = struct {
    pub const model_type = "one_rank";
};

const refusals = struct {
    pub fn family(comptime F: type, o: api.Open) ?[]const u8 {
        if (F == NoDisk and (o.learn != null or o.learn_conversations or o.spill != .off)) return "this family keeps no states on disk";
        if (F == OnlyConversations and o.spill != .off) return "conversations only: serve without --spill-gib";
        if (F == OneRank and o.learn_conversations and o.tp > 1) return "one rank's states on disk only";
        if (o.slide) return "--slide is refused here";
        return null;
    }
};

const registry = [_]type{ Family, OnlyConversations, NoDisk, OneRank };

test "spill default: a family keeping whole and evicted states takes the spilled shape" {
    const o: api.Open = .{ .dir = "d", .model_type = "whole" };
    try std.testing.expectEqual(spill.Shape.spilled, spill.shape(refusals, registry, o));
}

test "spill default: a family refusing evicted spill still takes conversations, by alias too" {
    const o: api.Open = .{ .dir = "d", .model_type = "conv_alias" };
    try std.testing.expectEqual(spill.Shape.conversations, spill.shape(refusals, registry, o));
}

test "spill default: a family refusing the flags takes none, so its serve is untouched" {
    const o: api.Open = .{ .dir = "d", .model_type = "ram_only" };
    try std.testing.expectEqual(spill.Shape.none, spill.shape(refusals, registry, o));
    try std.testing.expectEqual(spill.Shape.none, spill.shape(refusals, registry, .{ .dir = "d", .model_type = "unlisted" }));
}

test "spill default: a TP serve of a one-rank family takes none, as its flags refuse" {
    const o: api.Open = .{ .dir = "d", .model_type = "one_rank", .tp = 4, .rank = 1, .given = .{ .rank = true } };
    try std.testing.expectEqual(spill.Shape.none, spill.shape(refusals, registry, o));
    try std.testing.expectEqual(spill.Shape.none, spill.shape(refusals, registry, .{ .dir = "d", .model_type = "one_rank", .tp = 4 }));
    try std.testing.expectEqual(spill.Shape.spilled, spill.shape(refusals, registry, .{ .dir = "d", .model_type = "one_rank" }));
}

test "spill default: the flags' other refusals still hold when the default engages" {
    const o: api.Open = .{ .dir = "d", .model_type = "whole", .slide = true };
    try std.testing.expectEqual(spill.Shape.spilled, spill.shape(refusals, registry, o));
}

test "spill default: naming a disk flag keeps explicit semantics" {
    try std.testing.expect(spill.requested(true, false, null));
    try std.testing.expect(spill.requested(false, true, null));
    try std.testing.expect(spill.requested(false, false, 0));
    try std.testing.expect(!spill.requested(false, false, null));
}

test "spill default: the flags written match --learn-conversations and --spill-gib" {
    var o: api.Open = .{ .dir = "d", .model_type = "m" };
    spill.flags(&o, "/root", .conversations);
    try std.testing.expectEqualStrings("/root", o.learn.?);
    try std.testing.expect(o.learn_conversations);
    try std.testing.expectEqual(api.prompt_cache.rows.Spill.off, o.spill);
    spill.flags(&o, "/root", .spilled);
    try std.testing.expectEqual(api.prompt_cache.rows.Spill.evicted, o.spill);
}
