//! Actual lane startup checks ordering against cache mutation, trace truncation and the worker callback.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api");
const pc = api.prompt_cache;
const t = std.testing;
const Env = struct {
    extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;
    extern "c" fn unsetenv([*:0]const u8) c_int;
};
const Record = struct {
    started: std.atomic.Value(bool) = .init(false),
    fn start(ctx: *anyopaque) !void {
        const r: *Record = @ptrCast(@alignCast(ctx));
        r.started.store(true, .release);
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 0;
    }
    fn save(_: *anyopaque, _: ?*anyopaque, _: u32) !pc.Saved {
        return error.UnexpectedSave;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) !void {
        return error.UnexpectedRestore;
    }
    fn drop(_: *anyopaque, _: pc.Saved) void {
        @panic("unexpected saved state");
    }
};
fn check(priced: bool, shared: bool) !void {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const directory = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(directory);
    const path = try std.fmt.allocPrintSentinel(t.allocator, "{s}/trace.jsonl", .{directory}, 0);
    defer t.allocator.free(path);
    const prior = if (@import("sys").environment.rawText("TF_LANE_TRACE")) |v| try t.allocator.dupeSentinel(u8, v, 0) else null;
    defer if (prior) |v| t.allocator.free(v);
    try t.expectEqual(@as(c_int, 0), Env.setenv("TF_LANE_TRACE", path, 1));
    defer {
        _ = if (prior) |v| Env.setenv("TF_LANE_TRACE", v, 1) else Env.unsetenv("TF_LANE_TRACE");
    }
    const marker = "not opened by refused startup";
    try tmp.dir.writeFile(t.io, .{ .sub_path = "trace.jsonl", .data = marker });
    const costs: @FieldType(lanes.Model, "shared_costs") = &.{ .{ .width = 1, .ms = 2 }, .{ .width = 32, .ms = 4 } };
    var cfg = try lanes.Config.init(t.allocator, .{
        .exact_width = 32,
        .mtp = true,
        .speculate = true,
        .drafts = 4,
        .hidden_rows = true,
        .batch_rows = 128,
        .shared_heads = shared,
        .shared_costs = if (priced) costs else &.{},
    }, 32, 15);
    defer cfg.deinit(t.allocator);
    cfg.edit_cache = true;
    var fake: lanes.fake.Fake = .{ .gpa = t.allocator };
    defer fake.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(t.allocator, &cfg, fake.backend(), clock.clock());
    defer core.deinit();
    var record: Record = .{};
    var store = pc.Store.init(t.allocator, .{ .ptr = &record, .vtable = &.{ .bytes = Record.bytes, .save = Record.save, .restore = Record.restore, .drop = Record.drop } }, .{}, 0);
    defer store.deinit();
    var host = api.LaneHost.init(t.allocator, t.io, &core, .{ .lanes = 2 });
    host.cache = &store;
    host.on_thread = .{ .ctx = &record, .run = Record.start };
    defer host.stop();
    if (!priced and shared) {
        try t.expectError(error.UnpricedSharedDrafts, host.start());
        try t.expect(store.rules.edit_cache == null);
        try t.expect(host.trace == null and host.thread == null);
        try t.expect(!record.started.load(.acquire));
        const text = try tmp.dir.readFileAlloc(t.io, "trace.jsonl", t.allocator, .limited(1024));
        defer t.allocator.free(text);
        try t.expectEqualStrings(marker, text);
    } else {
        try host.start();
        try t.expectEqual(@as(?bool, true), store.rules.edit_cache);
        try t.expect(host.trace != null and host.thread != null);
        const deadline = std.Io.Clock.awake.now(t.io).toNanoseconds() + 5 * std.time.ns_per_s;
        while (!record.started.load(.acquire)) {
            if (std.Io.Clock.awake.now(t.io).toNanoseconds() > deadline) return error.WorkerDidNotStart;
            try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
        }
        const text = try tmp.dir.readFileAlloc(t.io, "trace.jsonl", t.allocator, .limited(1024));
        defer t.allocator.free(text);
        try t.expectEqual(@as(usize, 0), text.len);
    }
}
test "lane startup: unpriced refusal precedes cache policy, trace and thread effects" {
    try check(false, true);
}
test "lane startup: priced shared and disabled shared-head configurations start normally" {
    try check(true, true);
    try check(false, false);
}
