//! The prompt-only MTP head's lean default on both CUDA shapes, through the reader cuda_mtp.zig's prefillLean calls.
const std = @import("std");
const t = std.testing;
const environment = @import("sys").environment;
const geom = @import("cuda_shape.zig");
const lean = @import("cuda_mtp_lean.zig");

/// The portable environment fixture: the setting's raw text, every other name unset.
const Fixture = struct {
    raw: ?[]const u8 = null,
    pub fn get(f: Fixture, key: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, key, lean.name)) f.raw else null;
    }
};

test "Flash Next MTP lean prefill: unset, empty and blank text keep the full head on both shapes until device qualification" {
    try t.expect(!geom.isQwen4Moe(geom.flashnext) and geom.isQwen4Moe(geom.qwen4_moe));
    for ([_]?[]const u8{ null, "", " ", "\t", " \t\r\n" }) |raw| {
        try t.expect(!lean.from(geom.flashnext, Fixture{ .raw = raw }));
        try t.expect(!lean.from(geom.qwen4_moe, Fixture{ .raw = raw }));
    }
}

test "Flash Next MTP lean prefill: explicit 0 and 1 override the default on both shapes" {
    for ([_]geom.Shape{ geom.flashnext, geom.qwen4_moe }) |s| {
        try t.expect(!lean.from(s, Fixture{ .raw = "0" }));
        try t.expect(lean.from(s, Fixture{ .raw = "1" }));
    }
}

test "Flash Next MTP lean prefill: the startup check still refuses malformed text by name" {
    for ([_][]const u8{ "2", "-1", "00", "01", " 1", "0 ", "true", "false", "on", "yes" }) |raw| {
        const fx: Fixture = .{ .raw = raw };
        try t.expectError(error.InvalidEnvironment, environment.checkScope(.flashnext, fx));
        const why = (try environment.refusal(t.allocator, fx, .{ .flashnext = true })).?;
        defer t.allocator.free(why);
        try t.expect(std.mem.startsWith(u8, why, lean.name));
    }
}

test "Flash Next MTP lean prefill: the head's prompt pass reads the setting only through this reader" {
    const head = @embedFile("cuda_mtp.zig");
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, head, "return @import(\"cuda_mtp_lean.zig\").from(S, @import(\"sys\").environment.Process{});"));
    try t.expectEqual(@as(usize, 0), std.mem.count(u8, head, lean.name));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, @embedFile("cuda_mtp_ops.zig"), "prefillLean()"));
}
