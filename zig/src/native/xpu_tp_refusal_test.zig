//! XPU startup refusal checks for --vision, unsupported --tp and TF_FLASHNEXT_MTP_WEIGHTS before device access.
const std = @import("std");
const native = @import("xpu.zig");

test "draft sources: XPU refuses --vision and unsupported --tp before device access" {
    if (comptime @import("builtin").os.tag != .windows) {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        for (native.families) |f| {
            var problem: []const u8 = "";
            try std.testing.expect(try native.open(a, std.testing.allocator, std.testing.io, .{ .dir = "does-not-exist", .model_type = f.model_type, .vision = .{} }, &problem) == null);
            try std.testing.expect(std.mem.indexOf(u8, problem, "--vision") != null);
        }
        if (@import("xpu_engine_options").qwen27) {
            for ([_][]const u8{ "qwen3_5", "qwen4_exp" }) |mt| {
                var problem: []const u8 = "";
                try std.testing.expect(try native.open(a, std.testing.allocator, std.testing.io, .{ .dir = "does-not-exist", .model_type = mt, .tp = 3 }, &problem) == null);
                try std.testing.expect(std.mem.indexOf(u8, problem, "--tp 1, 2 or 4") != null);
            }
        }
    }
    if (@import("xpu_engine_options").qwen27) {
        const fn_nat = @import("xpu_flashnext.zig");
        const d = try fn_nat.parseChunkOpts(null, null);
        try std.testing.expectEqual(@as(u32, 64), d.busy);
        try std.testing.expectEqual(@as(u32, 2048), d.solo);
        const hi = try fn_nat.parseChunkOpts("128", "1024");
        try std.testing.expectEqual(@as(u32, 128), hi.busy);
        try std.testing.expectEqual(@as(u32, 1024), hi.solo);
        const hi8k = try fn_nat.parseChunkOpts("512", "8192");
        try std.testing.expectEqual(@as(u32, 512), hi8k.busy);
        try std.testing.expectEqual(@as(u32, 8192), hi8k.solo);
        try std.testing.expectError(error.BadChunk, fn_nat.parseChunkOpts("0", null));
        try std.testing.expectError(error.BadChunk, fn_nat.parseChunkOpts("8193", null));
        try std.testing.expectError(error.BadChunkSolo, fn_nat.parseChunkOpts("128", "64"));
        try std.testing.expectError(error.BadChunkSolo, fn_nat.parseChunkOpts(null, "8193"));
    }
    const env = @import("sys").environment;
    try std.testing.expectError(error.InvalidEnvironment, env.parse("XPU_TP", "3"));
    try std.testing.expectEqual(@as(?u64, 4), try env.parse("XPU_TP", "4"));
    try std.testing.expectError(error.InvalidEnvironment, env.parse("XPU_DUMP_H", "bad\npath"));
}

test "draft sources: XPU refuses TF_FLASHNEXT_MTP_WEIGHTS=mxfp8 before checkpoint or device work" {
    if (@import("xpu_engine_options").qwen27) {
        const name = "TF_FLASHNEXT_MTP_WEIGHTS";
        const setters = @import("sys").env;
        const Saved = struct {
            value: ?[:0]u8,
            fn take() !@This() {
                return .{ .value = if (std.c.getenv(name)) |v| try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null };
            }
            fn restore(s: @This()) void {
                if (s.value) |v| {
                    _ = setters.setenv(name, v, 1);
                    std.testing.allocator.free(v);
                } else _ = setters.unsetenv(name);
            }
        };
        const saved = try Saved.take();
        defer saved.restore();
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var problem: []const u8 = "";
        // unset keeps the stored rows: the native path goes on to the checkpoint, and never names the setting
        try std.testing.expectEqual(@as(c_int, 0), setters.unsetenv(name));
        const gate = @import("xpu_flashnext.zig").refusal;
        try std.testing.expect(gate(.{}) == null);
        // Windows tests the same preflight gate; the full XPU open graph requires POSIX and Level Zero.
        if (comptime @import("builtin").os.tag != .windows) {
            try std.testing.expect(try native.open(a, std.testing.allocator, std.testing.io, .{ .dir = "does-not-exist", .model_type = "qwen4_exp" }, &problem) == null);
            try std.testing.expect(std.mem.indexOf(u8, problem, name) == null);
            try std.testing.expect(std.mem.indexOf(u8, problem, "does-not-exist") != null);
        }
        // mxfp8 stops the start naming the setting, before the checkpoint read or a device open
        try std.testing.expectEqual(@as(c_int, 0), setters.setenv(name, "mxfp8", 1));
        const want = "TF_FLASHNEXT_MTP_WEIGHTS=mxfp8: Flash Next on XPU has no MXFP8 projection for the drafter; unset it or set checkpoint";
        try std.testing.expectEqualStrings(want, gate(.{}).?);
        if (comptime @import("builtin").os.tag != .windows) {
            problem = "";
            try std.testing.expect(try native.open(a, std.testing.allocator, std.testing.io, .{ .dir = "does-not-exist", .model_type = "qwen4_exp" }, &problem) == null);
            try std.testing.expectEqualStrings(want, problem);
        }
        // the refusal sits in open() ahead of Engine.init, so it cannot drift behind a checkpoint read or a device open
        const src = @embedFile("xpu_flashnext.zig");
        const at = std.mem.indexOf(u8, src, "pub fn open(");
        const call = if (at) |i| std.mem.indexOfPos(u8, src, i, "if (refusal(o)) |why|") else null;
        const load = if (at) |i| std.mem.indexOfPos(u8, src, i, "fn_xpu.Engine.init(") else null;
        try std.testing.expect(at != null and call != null and load != null and call.? < load.?);
        try std.testing.expectEqualStrings("--kv-cache fp8: Flash Next on XPU keeps bf16 caches; serve without it", gate(.{ .kv8 = true }).?);
        try std.testing.expectEqual(@as(c_int, 0), setters.unsetenv(name));
        const kv8 = @import("sys").flashnext_kv_fp8;
        try std.testing.expectEqual(@as(c_int, 0), setters.setenv(kv8.env_name, "1", 1));
        defer _ = setters.unsetenv(kv8.env_name);
        try std.testing.expectEqualStrings(kv8.unavailable("XPU"), gate(.{}).?);
        if (comptime @import("builtin").os.tag != .windows) {
            try @import("slide_open_test.zig").checkFlashNextKvFp8(native.open, "XPU", &.{ "qwen4_moe", "qwen3_5", "nemotron_h" });
            try @import("slide_open_test.zig").checkFlashNextKvFp8(@import("xpu_nem.zig").open, "XPU", &.{ "nemotron_h", "lfm3" });
        }
    }
}
