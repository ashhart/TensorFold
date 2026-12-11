//! Actual Metal Learn constructors and row options into a real host rows store, without loading a model.
const std = @import("std");
const api = @import("engine_api");
const spill = @import("src/native/metal_spill.zig");
const pc = api.prompt_cache;
const t = std.testing;

const Fixture = struct {
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 64;
    }
    fn save(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!pc.Saved {
        return error.NotUsed;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {
        return error.NotUsed;
    }
    fn drop(_: *anyopaque, _: pc.Saved) void {}
    fn parts(_: *anyopaque, _: u32, out: *std.ArrayList(pc.rows.image.Part), a: std.mem.Allocator) anyerror!void {
        try out.append(a, .{ .bytes = 64 });
    }
    fn gather(_: *anyopaque, _: pc.Saved, _: []const pc.rows.image.Range, _: []u8) anyerror!void {
        return error.NotUsed;
    }
    fn blank(_: *anyopaque, _: u32) anyerror!pc.Saved {
        return error.NotUsed;
    }
    fn scatter(_: *anyopaque, _: pc.Saved, _: []const pc.rows.image.Range, _: []const u8) anyerror!void {
        return error.NotUsed;
    }
    fn snapshots(f: *Fixture) pc.Snapshots {
        return .{ .ptr = f, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop, .rows = &.{ .parts = parts, .gather = gather, .blank = blank, .scatter = scatter } } };
    }
};

test "spill age Metal: all three actual Learn constructors and row adapters retain server settings" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    for ([_]u64{ 0, 1, 43200, 604800 }) |age| {
        const o: api.Open = .{ .dir = "checkpoint", .model_type = "qwen3_5", .learn = root, .learn_conversations = true, .learn_max_age_s = age, .learn_gib = 2, .learn_min_free_gib = 0, .learn_daily_gib = 3, .spill = .finish, .keep = 4 };
        const qwen = spill.qwen27(o, "drafter").?;
        const flash = spill.flashnext(o).?;
        const glm = spill.glm(o).?;
        try t.expectEqualStrings("checkpoint", qwen.dir);
        try t.expectEqualStrings("drafter", qwen.drafter.?);
        try t.expect(flash.conversations and glm.conversations);
        inline for (.{ qwen, flash, glm }) |l| {
            try t.expectEqual(age, l.max_age_s);
            var f: Fixture = .{};
            var store = pc.Store.init(t.allocator, f.snapshots(), .{ .lookahead = 3, .planned = true }, 1 << 20);
            const opts = spill.rowOptions(l, 7, store.rules, 64);
            const r = pc.rows.attach(t.allocator, &store, opts) catch |err| {
                store.deinit();
                return err;
            };
            defer {
                store.deinit();
                r.deinit();
            }
            try t.expectEqual(age, r.max_age_s);
            try t.expectEqual(@as(u64, 2 << 30), r.cap);
            try t.expectEqual(@as(u64, 0), r.admission.floor);
            try t.expectEqual(@as(u64, 3 << 30), r.daily);
            try t.expectEqual(pc.rows.Spill.finish, r.spill);
            try t.expectEqual(@as(usize, 4), store.most);
            try t.expectEqual(@as(u32, 3), r.keying.lookahead);
            try t.expect(r.keying.planned);
        }
    }
}

test "spill age Metal: no store stays absent and Qwen conversation gating stays intact" {
    const o: api.Open = .{ .dir = "checkpoint", .model_type = "qwen3_5" };
    try t.expect(spill.qwen27(o, null) == null);
    try t.expect(spill.flashnext(o) == null);
    try t.expect(spill.glm(o) == null);
    var enabled = o;
    enabled.learn = "states";
    try t.expect(spill.qwen27(enabled, null) == null);
    try t.expect(!spill.flashnext(enabled).?.conversations);
    try t.expect(!spill.glm(enabled).?.conversations);
}
