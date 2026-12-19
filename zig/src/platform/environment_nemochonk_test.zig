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

test "NemoChonk env: MTP is checked on Metal and CUDA; graphs/shortlist CUDA only" {
    try e.checkScope(.metal, Fixture{ .name = "TF_NEMOCHONK_MTP", .raw = "1" });
    try e.checkScope(.cuda, Fixture{ .name = "TF_NEMOCHONK_MTP", .raw = "0" });
    try e.checkScope(.cuda, Fixture{ .name = "TF_NEMOCHONK_GRAPHS", .raw = "1" });
    try t.expect(try e.refusal(t.allocator, Fixture{ .name = "TF_NEMOCHONK_GRAPHS", .raw = "0" }, .{ .metal = true }) == null);
    try e.checkScope(.metal, Fixture{ .name = "TF_NEMOCHONK_PRIVATE_EXPERTS", .raw = "1" });
}

test "docs/environment.md lists every NemoChonk registry flag" {
    var file = try std.fs.cwd().openFile("docs/environment.md", .{});
    defer file.close();
    const doc = try file.readToEndAlloc(t.allocator, 8 * 1024 * 1024);
    defer t.allocator.free(doc);
    for (nc.rules) |r| try t.expect(std.mem.indexOf(u8, doc, r.name) != null);
}
