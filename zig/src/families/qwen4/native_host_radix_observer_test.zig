//! Committed radix measurements stay safe while page notifications fire during multi-branch teardown.
const std = @import("std");
const helpers = @import("native_host_test.zig");
const t = helpers.t;
const a = helpers.a;
const Api = helpers.Api;
const L = helpers.L;
const fixture = helpers.fixture;
const P = helpers.P;
const Box = helpers.Box;

fn hasBranch(node: *const Api.prompt_radix.Node) bool {
    if (node.kids.items.len > 1) return true;
    for (node.kids.items) |kid| if (hasBranch(kid)) return true;
    return false;
}

test "Qwen4 radix observer stays safe through multi-branch flush, eviction and teardown" {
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
    var closed = false;
    defer if (!closed) opened.close(opened.ctx);
    const host: *H = @ptrCast(@alignCast(opened.ctx));
    const prefix = host.adapter.prefix.?;
    const pages = &host.e.?.pages.?.pool;
    const observer_baseline = host.prefix_observer_invocations.load(.acquire);
    const observer_cpu_baseline = host.prefix_observer_cpu_ns.load(.acquire);
    try t.expect(prefix.store.observer != null);
    try t.expect(pages.notify != null);

    var first_tokens: [512]u32 = undefined;
    var second_tokens: [512]u32 = undefined;
    for (&first_tokens, 0..) |*token, i| token.* = @intCast(i % 29);
    @memcpy(&second_tokens, &first_tokens);
    for (second_tokens[256..]) |*token| token.* = (token.* + 1) % 29;
    const request_a: Api.Request = .{ .prompt = &first_tokens, .max_tokens = 2, .history_len = 512, .drafts = false, .prefix_policy = .enabled };
    const request_b: Api.Request = .{ .prompt = &second_tokens, .max_tokens = 2, .history_len = 512, .drafts = false, .prefix_policy = .enabled };
    var first: Box = .{};
    try opened.engine.submit(1, &request_a, .{ .ctx = &first, .event = Box.event });
    try first.wait();
    var second: Box = .{};
    try opened.engine.submit(2, &request_b, .{ .ctx = &second, .event = Box.event });
    try second.wait();
    try t.expect(hasBranch(prefix.store.tree.root));
    try t.expect(prefix.store.tree.snaps > 1);

    const flushed = try prefix.store.flush(0);
    try t.expect(flushed.states > 1);
    try t.expectEqual(@as(usize, 0), prefix.store.tree.snaps);
    try t.expectEqual(Api.prompt_radix.support.metadataBytes(&prefix.store), host.host.load.pool.?.dynamic_radix_metadata_bytes.?);
    try t.expectEqual(@as(u64, 0), host.host.load.pool.?.snapshot_pages.?);

    // Rebuild two branches, then force leaf and state eviction with both observers attached.
    var third: Box = .{};
    try opened.engine.submit(3, &request_a, .{ .ctx = &third, .event = Box.event });
    try third.wait();
    var fourth: Box = .{};
    try opened.engine.submit(4, &request_b, .{ .ctx = &fourth, .event = Box.event });
    try fourth.wait();
    try t.expect(hasBranch(prefix.store.tree.root));
    prefix.store.limit(.{ .pages = 0, .snaps = 0 });
    try t.expectEqual(@as(usize, 0), prefix.store.tree.snaps);
    try t.expectEqual(@as(usize, 0), prefix.store.tree.heldPages());
    try t.expectEqual(Api.prompt_radix.support.metadataBytes(&prefix.store), host.host.load.pool.?.dynamic_radix_metadata_bytes.?);
    try t.expectEqual(@as(u64, 0), host.host.load.pool.?.snapshot_pages.?);

    // Leave a live branch for adapter teardown; the pool observer must already be detached then.
    prefix.store.limit(.{ .pages = 64, .snaps = 8 });
    var final: Box = .{};
    try opened.engine.submit(5, &request_a, .{ .ctx = &final, .event = Box.event });
    try final.wait();
    const observer_calls = host.prefix_observer_invocations.load(.acquire) - observer_baseline;
    const observer_cpu_total = host.prefix_observer_cpu_ns.load(.acquire);
    const observer_cpu_ns = observer_cpu_total - observer_cpu_baseline;
    try t.expect(observer_calls > 0);
    try t.expectEqual(host.prefix_observer_invocations.load(.acquire), host.host.load.pool.?.radix_observer_invocations.?);
    if (host.prefix_observer_cpu_supported) {
        try t.expectEqual(observer_cpu_total, host.host.load.pool.?.radix_observer_cpu_ns.?);
        std.debug.print("R15-04 radix observer receipt: invocations={d} cpu_ns={d}\n", .{ observer_calls, observer_cpu_ns });
    } else {
        try t.expectEqual(@as(?u64, null), host.host.load.pool.?.radix_observer_cpu_ns);
        std.debug.print("R15-04 radix observer receipt: invocations={d} cpu_clock=unavailable\n", .{observer_calls});
    }
    opened.close(opened.ctx);
    closed = true;
}
