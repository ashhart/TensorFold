//! Spill reads outlive cancelled prefetch waiters until worker cleanup completes.
const std = @import("std");
const pc = @import("prompt_cache.zig");

const SpillReadGate = struct {
    load_entered: std.Io.Event = .unset,
    load_resume: std.Io.Event = .unset,
    unlink_entered: std.Io.Event = .unset,
    unlink_resume: std.Io.Event = .unset,

    fn load(ctx: ?*anyopaque, _: []const u8, _: @import("eviction_spill_data.zig").Name, _: u64) !*@import("eviction_spill_data.zig").Blob {
        const g: *@This() = @ptrCast(@alignCast(ctx.?));
        g.load_entered.set(std.testing.io);
        g.load_resume.waitUncancelable(std.testing.io);
        return error.PlantedReadFailure;
    }

    fn unlink(ctx: ?*anyopaque, path: [:0]const u8) !void {
        const g: *@This() = @ptrCast(@alignCast(ctx.?));
        if (std.mem.endsWith(u8, path, ".ev")) {
            g.unlink_entered.set(std.testing.io);
            g.unlink_resume.waitUncancelable(std.testing.io);
        }
        try @import("rows_file.zig").IO.unlinkDefault(null, path);
    }

    fn noWaiter(_: void, _: @import("eviction_spill_data.zig").Name) bool {
        return false;
    }
};

test "lane_host_rows_test. lane host idle: cancelled spill prefetch remains pending through failed-read unlink" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const t = std.testing;
    const support = @import("active_kv_spill_fixture.zig");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    var gate: SpillReadGate = .{};
    var image: support.Fake = .{ .gpa = t.allocator };
    var store = pc.Store.init(t.allocator, image.snapshots(), .{ .lookahead = 1, .min_gap = 1, .min_prompt = 0 }, 1 << 20);
    const disk = try pc.rows.attach(t.allocator, &store, .{
        .root = root,
        .identity = 13,
        .cap = 1 << 24,
        .floor = 0,
        .daily = 1 << 24,
        .lookahead = 1,
        .spill = .evicted,
        .eviction = .{ .ctx = &gate, .load = SpillReadGate.load, .wait_lock = true, .io = .{ .ctx = &gate, .unlink = SpillReadGate.unlink } },
    });
    defer disk.deinit();
    defer store.deinit();
    defer gate.unlink_resume.set(t.io);
    defer gate.load_resume.set(t.io);
    const ev = disk.eviction.?;
    const prompt = support.fx.prompt(87);
    image.prompt = &prompt;
    image.at = 300;
    try t.expect(store.keep(&prompt, 300, null, image.starts, image.spans));
    store.remove(0);
    try support.wait(ev, struct {
        fn ready(s: @TypeOf(ev)) bool {
            return s.written.load(.acquire) == 1;
        }
    }.ready);
    const name = @import("prompt_cache_eviction_spill.zig").plan(&store, &prompt, image.starts, image.spans, null) orelse return error.NoPrefetch;
    const timeout: std.Io.Timeout = .{ .duration = .{ .raw = .fromSeconds(5), .clock = .awake } };
    try gate.load_entered.waitTimeout(t.io, timeout);
    ev.sweep({}, SpillReadGate.noWaiter);
    try t.expect(!ev.pending(name));
    gate.load_resume.set(t.io);
    try gate.unlink_entered.waitTimeout(t.io, timeout);
    const host = .{ .cache = @as(?*pc.Store, &store) };
    try t.expect(@import("lane_activity.zig").hasPendingDiskWrites(&host));
    try t.expectEqual(@as(usize, 1), support.fx.files(ev.dir, ".ev"));
    gate.unlink_resume.set(t.io);
    try support.wait(ev, struct {
        fn ready(s: @TypeOf(ev)) bool {
            return !s.hasPending();
        }
    }.ready);
    try t.expectEqual(@as(usize, 0), support.fx.files(ev.dir, ".ev"));
}
