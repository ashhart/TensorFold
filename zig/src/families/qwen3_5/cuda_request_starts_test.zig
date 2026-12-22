//! Startup compatibility for the explicit message-cut opt-in, through the actual dense and MoE entry points.
const std = @import("std");
const cuda = @import("cuda");
const native = @import("cuda_native.zig");
const moe = @import("cuda_native_moe.zig");
const prefix = @import("cuda_prefix.zig");
const env = @import("sys").env;
const radix = prefix.radix;
const t = std.testing;

const Saved = struct {
    const names = [_][:0]const u8{ "TF_QWEN_REQUEST_STARTS", "TF_QWEN_KV_SHARE", "TF_QWEN_KV_PAGES" };
    values: [names.len]?[:0]u8 = @splat(null),
    fn take() !Saved {
        var s: Saved = .{};
        errdefer for (s.values) |v| if (v) |old| t.allocator.free(old);
        for (names, 0..) |n, i| if (@import("sys").getenv(n)) |v| {
            s.values[i] = try t.allocator.dupeSentinel(u8, v, 0);
        };
        return s;
    }
    fn restore(s: *Saved) void {
        for (names, s.values) |n, v| if (v) |old| {
            _ = env.setenv(n, old, 1);
            t.allocator.free(old);
        } else {
            _ = env.unsetenv(n);
        };
    }
};

fn put(name: [:0]const u8, value: ?[:0]const u8) !void {
    try t.expectEqual(@as(c_int, 0), if (value) |v| env.setenv(name, v, 1) else env.unsetenv(name));
}

test "request starts: shared KV with pages off the GDN chunk refuses at dense and MoE startup before loading" {
    var saved = try Saved.take();
    defer saved.restore();
    try put("TF_QWEN_REQUEST_STARTS", "1");
    try put("TF_QWEN_KV_SHARE", "32");
    var d = @import("cuda_sm110_open_test.zig").driver(121);
    const ctx: cuda.Context = .{ .d = &d, .device = 0, .handle = null };
    inline for (.{ native, moe }) |F| {
        try put("TF_QWEN_KV_PAGES", "200");
        try t.expectError(error.QwenStartsOffGdnChunk, F.open(t.allocator, t.io, &ctx, "missing-request-starts-checkpoint", null, .{ .context = 8192, .drafts = false }));
        const reason = F.explain(null, error.QwenStartsOffGdnChunk) orelse return error.MissingNamedRefusal;
        try t.expect(std.mem.indexOf(u8, reason, "TF_QWEN_KV_PAGES to a multiple of 64") != null);
        try put("TF_QWEN_KV_PAGES", "256"); // on the chunk: startup goes on to read the (missing) checkpoint
        const err = F.open(t.allocator, t.io, &ctx, "missing-request-starts-checkpoint", null, .{ .context = 8192, .drafts = false });
        try t.expect(err != error.QwenStartsOffGdnChunk and err != error.QwenShareNeedsPages);
    }
}

test "request starts: only explicit 1 keeps message starts on the shared store; other values keep main's store" {
    var saved = try Saved.take();
    defer saved.restore();
    try put("TF_QWEN_KV_SHARE", "32");
    for ([_]?[:0]const u8{ null, "", "0", "off", "false", "no", "on", "true", "2", " 0", " 1" }) |v| {
        try put("TF_QWEN_REQUEST_STARTS", v);
        try t.expectEqual(@as(usize, 32), try prefix.sharing());
        try t.expect(!native.requestStartsOn());
        try t.expectEqual(@as(u8, 0), prefix.startsKept());
        try t.expect(!prefix.fewSnapshots(32, 8) and prefix.fewSnapshots(31, 8)); // main's 4 a stream
        try t.expectEqual(@as(u8, 0), prefix.rules(256).message_starts); // main's rules, field for field
        try t.expectEqual(std.mem.asBytes(&radix.Rules{ .page = 256, .min_gap = 256, .min_prompt = 0, .tail = true }).*, std.mem.asBytes(&prefix.rules(256)).*);
        try prefix.checkPages(200); // main never refused a page size with share alone
        try t.expectError(error.QwenShareNeedsPages, prefix.checkPages(0));
    }
    try put("TF_QWEN_REQUEST_STARTS", "1");
    for ([_][:0]const u8{ "1", "32", "00032" }) |v| {
        try put("TF_QWEN_KV_SHARE", v);
        try t.expectEqual(try std.fmt.parseInt(usize, v, 10), try prefix.sharing());
    }
    try t.expectEqual(@as(u8, 4), prefix.rules(256).message_starts);
    try t.expect(prefix.fewSnapshots(32, 8) and prefix.fewSnapshots(63, 8) and !prefix.fewSnapshots(64, 8)); // 8 a stream
    for ([_]usize{ 64, 128, 256, 512 }) |n| try prefix.checkPages(n);
    for ([_]usize{ 1, 63, 65, 100, 200, 255 }) |n| try t.expectError(error.QwenStartsOffGdnChunk, prefix.checkPages(n));
    try t.expectError(error.QwenShareNeedsPages, prefix.checkPages(0));
    try put("TF_QWEN_KV_SHARE", "bad");
    try t.expectError(error.BadQwenKvShare, prefix.sharing());
}

const Fake = struct {
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 1;
    }
    fn save(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!radix.Saved {
        return @ptrFromInt(8);
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: radix.Saved) anyerror!void {}
    fn drop(_: *anyopaque, _: radix.Saved) void {}
    fn retain(_: *anyopaque, _: u32) void {}
    fn holders(_: *anyopaque, _: u32) u32 {
        return 1;
    }
    fn available(_: *anyopaque) usize {
        return 64;
    }
    const snaps: radix.Snapshots.VTable = .{ .bytes = bytes, .save = save, .restore = restore, .drop = drop };
    const pages: radix.Pages.VTable = .{ .retain = retain, .release = retain, .holders = holders, .available = available };
};

test "request starts: a shared pass keeps the latest message starts on page edges, each on the GDN chunk" {
    var saved = try Saved.take();
    defer saved.restore();
    var x: u8 = 0;
    // starts of a 9-message agent history; the edited turn's start (5000) floors to the page edge below it
    const starts = [_]u32{ 0, 300, 1100, 2047, 2048, 3333, 5000, 7000, 9001 };
    const prompt = try t.allocator.alloc(u32, 10_000);
    defer t.allocator.free(prompt);
    for (prompt, 0..) |*w, i| w.* = @intCast(i);
    for ([_]?[:0]const u8{ null, "1" }) |v| {
        try put("TF_QWEN_REQUEST_STARTS", v);
        var s = try radix.Store.init(t.allocator, .{ .ptr = &x, .vtable = &Fake.snaps }, .{ .ptr = &x, .vtable = &Fake.pages, .bytes = 1 }, prefix.rules(256));
        defer s.deinit();
        s.limit(.{ .pages = 64, .snaps = 32 });
        var q: radix.Query = .of(prompt);
        q.message_starts = &starts;
        const marks = try s.marks(t.allocator, q, 0, 9_600, &.{}, &.{});
        defer t.allocator.free(marks);
        if (v == null) {
            try t.expectEqualSlices(u32, &.{ 9_472, 9_984 }, marks); // main: the history and the tail alone
            continue;
        }
        try t.expectEqualSlices(u32, &.{ 3_328, 4_864, 6_912, 8_960, 9_472, 9_984 }, marks);
        for (marks) |m| try t.expect(m % 256 == 0 and m % prefix.gdn_chunk == 0);
    }
}
