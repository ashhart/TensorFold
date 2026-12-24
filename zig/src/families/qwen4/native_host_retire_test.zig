//! Drive every parent, snapshot and engine drain through a real Metal session on recording command buffers.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const Api = @import("core").api;
const L = @import("core").lanes;
const M = @import("../../../tests/qwen4/metal_session_test.zig").Fake;
const Storage = @import("metal_storage.zig").Backend(M);

fn drain(ctx: *anyopaque, teardown: bool) !void {
    const storage: *Storage = @ptrCast(@alignCast(ctx));
    if (teardown) return storage.drainForTeardown();
    try storage.drain();
}

pub fn run(comptime P: type) !void {
    var f = try @import("lanes_adapter_test.zig").Fixture.open();
    defer f.close();
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
    defer a.free(path);
    const options: Api.Open = .{ .dir = path, .model_type = "qwen4", .context = 32, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0.01 };
    try closeAndReopen(P, options, false);
    try closeAndReopen(P, options, true);
}

fn closeAndReopen(comptime P: type, options: Api.Open, timeout: bool) !void {
    const H = @import("native_host.zig").Host(P, Api, L);
    var problem: @import("config.zig").Problem = .{};
    const before = P.freed;
    M.reset();
    var commands = M.CommandSession.init(a, .{});
    defer commands.deinit() catch unreachable;
    var storage: Storage = .{ .device = .{}, .queue = .{}, .commands = &commands };
    const opened = try H.open(a, t.io, options, &problem);
    // Join the worker before driving its adapter and cache from this thread.
    opened.halt.?(opened.ctx, "test");
    const h: *H = @ptrCast(@alignCast(opened.ctx));
    const b = &h.p.?.storage;
    b.queue = .{ .ctx = &storage, .drain = drain };
    var stream = try L.Stream.init(a, .{ .id = "source", .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_new = 8 });
    defer stream.deinit(a);
    const backend = h.adapter.backend();
    try backend.prefill(&stream);
    try t.expect(h.store.keep(stream.prompt(), 6, &stream, &.{}, &.{}));
    const cached = b.held;
    try commands.begin();
    try commands.submit();
    M.bad[0] = true;
    M.never_signals = timeout;
    const family = h.hooks.snapshots();
    const failure = if (timeout) error.MetalCommandTimeout else error.MetalDeviceFailed;
    try t.expectError(failure, family.vtable.save(family.ptr, &stream, 6));
    backend.release(&stream);
    try t.expectEqual(1, h.store.entries.items.len);
    try t.expect(h.hooks.retained != null and b.held > cached);
    try t.expect(!h.e.?.healthy());
    try t.expectEqual(@as(usize, @intFromBool(timeout)), commands.pending.items.len);
    try t.expectError(failure, b.drain());
    try t.expectError(error.MetalDeviceFailed, commands.begin());
    const held = b.held;
    opened.close(opened.ctx);
    if (timeout) {
        try t.expectEqual(before, P.freed);
        try t.expect(!h.started and h.host.thread == null);
        try t.expectError(error.Qwen4RetainedOwner, H.open(a, t.io, options, &problem));
        try t.expectEqual(1, commands.pending.items.len);
        try t.expectEqual(held, b.held);
        // The late completion is itself faulty: the first drain to see that error must still retain the parent.
        M.never_signals = false;
        try t.expectError(error.Qwen4RetainedOwner, H.open(a, t.io, options, &problem));
        try t.expectEqual(0, commands.pending.items.len);
        try t.expectEqual(before, P.freed);
        try t.expectEqual(held, b.held);
        try t.expectEqual(1, h.store.entries.items.len);
        try t.expect(h.hooks.retained != null);
    }

    const freed_on_close = P.freed;
    const reopened = try H.open(a, t.io, options, &problem);
    if (!timeout) try t.expectEqual(before + 1, freed_on_close);
    try t.expectEqual(before + 1, P.freed);
    try t.expectError(error.MetalDeviceFailed, commands.drain());
    try t.expectError(error.MetalDeviceFailed, commands.submit());
    reopened.halt.?(reopened.ctx, "test");
    const fresh: *H = @ptrCast(@alignCast(reopened.ctx));
    try t.expect(fresh.e.?.healthy());
    try t.expectEqual(0, fresh.store.entries.items.len);
    try t.expectEqual(0, fresh.store.held);
    try t.expect(fresh.hooks.retained == null);
    reopened.close(reopened.ctx);
    try t.expect(H.recover());
    try t.expectEqual(before + 2, P.freed);
}
