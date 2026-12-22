//! NemoChonk registry rows and docs/environment.md coverage for TF_NEMOCHONK_* flags.
const std = @import("std");
const e = @import("environment.zig");
const nc = @import("environment_nemochonk.zig");
const t = std.testing;

const Fixture = struct {
    name: []const u8,
    raw: ?[]const u8,
    pub fn get(f: Fixture, key: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, key, f.name)) f.raw else null;
    }
};

test "NemoChonk env: each flag accepts 0 and 1" {
    for (nc.rules) |r| {
        try t.expect(!try e.value(bool, r.name, "0", true));
        try t.expect(try e.value(bool, r.name, "1", false));
        try t.expectError(error.InvalidEnvironment, e.parse(r.name, "2"));
    }
}

test "NemoChonk env: compact storage defaults off, is Metal only and refuses bad values" {
    const name = "TF_NEMOCHONK_MOE_COMPACT";
    try t.expect(!try e.value(bool, name, null, false));
    try t.expect(!try e.value(bool, name, "0", true));
    try t.expect(try e.value(bool, name, "1", false));
    try e.checkScope(.metal, Fixture{ .name = name, .raw = "1" });
    try t.expect(e.rule(name).matches(.metal));
    for ([_]e.Scope{ .cuda, .hip, .cpu }) |scope| try t.expect(!e.rule(name).matches(scope));
    try t.expectError(error.InvalidEnvironment, e.parse(name, "true"));
    try t.expectError(error.InvalidEnvironment, e.checkScope(.metal, Fixture{ .name = name, .raw = "2" }));
    const message = (try e.refusal(t.allocator, Fixture{ .name = name, .raw = "2" }, .{ .metal = true })).?;
    defer t.allocator.free(message);
    try t.expect(std.mem.indexOf(u8, message, name) != null);
    try t.expect(std.mem.indexOf(u8, message, "0 or 1") != null);
}

test "NemoChonk env: MTP is checked on Metal and CUDA; graphs/shortlist CUDA only" {
    try e.checkScope(.metal, Fixture{ .name = "TF_NEMOCHONK_MTP", .raw = "1" });
    try e.checkScope(.cuda, Fixture{ .name = "TF_NEMOCHONK_MTP", .raw = "0" });
    try e.checkScope(.cuda, Fixture{ .name = "TF_NEMOCHONK_GRAPHS", .raw = "1" });
    try t.expect(try e.refusal(t.allocator, Fixture{ .name = "TF_NEMOCHONK_GRAPHS", .raw = "0" }, .{ .metal = true }) == null);
    try e.checkScope(.metal, Fixture{ .name = "TF_NEMOCHONK_PRIVATE_EXPERTS", .raw = "1" });
}
