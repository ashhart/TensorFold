//! Mixed launch settings must change the real TP digest; equivalent settings must keep it identical.
const std = @import("std");
const t = std.testing;
const settings = @import("serve_tp_settings.zig");
const Config = @import("tp").Config;

const Fake = struct {
    var pairs: []const [2][]const u8 = &.{};
    fn get(name: []const u8) ?[]const u8 {
        for (pairs) |p| if (std.mem.eql(u8, p[0], name)) return p[1];
        return null;
    }
};

fn digest(previous: []const u8) ![32]u8 {
    const bytes = try settings.append(t.allocator, previous, Fake.get);
    defer t.allocator.free(bytes);
    return (Config{ .family_settings = bytes }).digest();
}

test "served TP settings: defaults and explicit zero preserve the existing family digest" {
    defer Fake.pairs = &.{};
    for ([_][]const u8{ "", "TF_DSV41_PREFILL=cone", "TF_DSV41_INDEX_TP_SHARD=0" }) |prior| {
        const want = (Config{ .family_settings = prior }).digest();
        Fake.pairs = &.{};
        try t.expectEqual(want, try digest(prior));
        Fake.pairs = &.{ .{ "TF_DSV41_STREAM_RB", "0" }, .{ "TF_DSV41_PF_OVERLAP", "1" } };
        try t.expectEqual(want, try digest(prior));
    }
}

test "served TP settings: each overlap and launch choice separates mismatched ranks" {
    defer Fake.pairs = &.{};
    Fake.pairs = &.{};
    const base = try digest("TF_DSV41_PREFILL=cone");
    const choices = [_][2][]const u8{
        .{ "TF_DSV41_PREFILL_CHUNK", "1024" },  .{ "TF_DSV41_PF_OVERLAP", "2" },
        .{ "TF_DSV41_PF_OVERLAP_SITE", "1" },   .{ "TF_DSV41_PF_TBO", "1" },
        .{ "TF_DSV41_BRANCHES", "1" },          .{ "TF_DSV41_MHC_SITE_ROWS", "256" },
        .{ "TF_DSV41_STREAM_RB", "1" },         .{ "TF_DSV41_KV_NORM_STORE", "1" },
        .{ "TF_DSV41_ROUTER_GROUP_ROT", "1" },  .{ "TF_DSV41_R1", "1" },
        .{ "TF_DSV41_X3LD_EPI", "1" },          .{ "TF_DSV41_CUDA_FUSE_DEC", "1" },
        .{ "TF_DSV41_INDEX_BOUND", "1" },       .{ "TF_DSV41_MHC_PFDEC", "16" },
        .{ "TF_DSV41_DRAFT_FULL_MARKOV", "1" },
    };
    for (choices) |choice| {
        Fake.pairs = &.{choice};
        try t.expect(!std.mem.eql(u8, &base, &(try digest("TF_DSV41_PREFILL=cone"))));
    }
    Fake.pairs = &.{.{ "TF_DSV41_PF_OVERLAP", "2" }};
    const two = try digest("");
    Fake.pairs = &.{.{ "TF_DSV41_PF_OVERLAP", "4" }};
    try t.expect(!std.mem.eql(u8, &two, &(try digest(""))));
}

test "served TP settings: row aliases and parsed values agree, malformed settings refuse" {
    defer Fake.pairs = &.{};
    Fake.pairs = &.{ .{ "TF_DSV41_PREFILL_ROWS", "1024" }, .{ "TF_DSV41_BRANCHES", "1" } };
    const want = try digest("");
    Fake.pairs = &.{ .{ "TF_DSV41_PREFILL_CHUNK", "2048" }, .{ "TF_DSV41_PREFILL_ROWS", "1024" }, .{ "TF_DSV41_BRANCHES", " 1 " } };
    try t.expectEqual(want, try digest(""));
    Fake.pairs = &.{.{ "TF_DSV41_STREAM_RB", "3" }};
    try t.expectError(error.InvalidEnvironment, digest(""));
    Fake.pairs = &.{.{ "TF_DSV41_PF_OVERLAP", "9" }};
    try t.expectError(error.InvalidEnvironment, digest(""));
}

test "served TP settings: PF_4K explicit off differs from automatic wide prefill" {
    defer Fake.pairs = &.{};
    Fake.pairs = &.{};
    const automatic = try digest("");
    Fake.pairs = &.{.{ "TF_DSV41_PF_4K", "0" }};
    const off = try digest("");
    try t.expect(!std.mem.eql(u8, &automatic, &off));
    Fake.pairs = &.{ .{ "TF_DSV41_PF_4K", "1" }, .{ "TF_DSV41_PF_4K_MEMORY_OK", "1" } };
    const four = try digest("");
    try t.expect(!std.mem.eql(u8, &automatic, &four));
    try t.expect(!std.mem.eql(u8, &off, &four));
}

test "served TP settings: model attaches the choices before bootstrap" {
    const source = @embedFile("cuda_model.zig");
    const choices = std.mem.indexOf(u8, source, "@import(\"serve_tp_settings.zig\").append(") orelse return error.TestUnexpectedResult;
    const bootstrap = std.mem.indexOf(u8, source, "m.session.open(&m.driver, m.tcfg, image)") orelse return error.TestUnexpectedResult;
    try t.expect(choices < bootstrap);
}
