//! Cancellation and requeue preserve page ownership in the native Qwen4 host.
const std = @import("std");
const helpers = @import("native_host_test.zig");
const t = helpers.t;
const a = helpers.a;
const Api = helpers.Api;
const L = helpers.L;
const fixture = helpers.fixture;
const P = helpers.P;

test "Qwen4 paged cancellation releases its lease and a later request completes" {
    var case_fixture = try fixture.Fixture.openWithConfig(@embedFile("fixtures/paged-dense.json"));
    defer case_fixture.close();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const case_path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{case_fixture.tmp.sub_path});
    const H = @import("native_host.zig").Host(P, Api, L);
    var problem: @import("config.zig").Problem = .{};
    const opened = try H.open(a, std.testing.io, .{
        .dir = case_path,
        .model_type = "qwen4",
        .device = 1,
        .context = 768,
        .lanes = 2,
        .lanes_fixed = true,
        .drafts = false,
        .prompt_cache_gib = 0.01,
    }, &problem);
    defer opened.close(opened.ctx);
    const host: *H = @ptrCast(@alignCast(opened.ctx));
    const backend = host.adapter.backend();
    const Cancel = struct {
        cancelled: bool = false,
        fn check(ptr: *anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.cancelled;
        }
    };
    var tokens: [512]u32 = undefined;
    for (&tokens, 0..) |*token, i| token.* = @intCast(i % 29);
    var cancel: Cancel = .{};
    var interrupted = try L.Stream.init(a, .{
        .id = "cancelled-paged-prefill",
        .prompt = &tokens,
        .max_new = 2,
        .drafts = false,
        .prefix_policy = .enabled,
        .cancel_check = .{ .ptr = &cancel, .check = Cancel.check },
    });
    defer interrupted.deinit(a);
    try t.expect(!try backend.vtable.prefill_step.?(backend.ptr, &interrupted, 0));
    const partial = interrupted.fill_at.load(.acquire);
    try t.expect(partial > 0 and partial < @as(u32, @intCast(tokens.len)));
    cancel.cancelled = true;
    try t.expectError(error.Cancelled, backend.vtable.prefill_step.?(backend.ptr, &interrupted, 0));
    backend.vtable.release(backend.ptr, &interrupted);
    try t.expect(host.e.?.healthy());
    try t.expectEqual(@as(usize, 0), host.e.?.pages.?.pool.census().promised);
    try t.expectEqual(@as(usize, host.e.?.plan.state_run_pages * host.e.?.o.streams), host.e.?.pages.?.pool.census().leased);

    var resumed = try L.Stream.init(a, .{
        .id = "requeued-after-cancel",
        .prompt = &tokens,
        .max_new = 2,
        .drafts = false,
        .prefix_policy = .enabled,
    });
    defer resumed.deinit(a);
    try backend.vtable.prefill(backend.ptr, &resumed);
    try t.expectEqual(@as(u32, @intCast(tokens.len)), resumed.fill_at.load(.acquire));
    backend.vtable.release(backend.ptr, &resumed);
    try t.expect(host.e.?.healthy());
    try t.expectEqual(@as(usize, 0), host.e.?.pages.?.pool.census().promised);
}
