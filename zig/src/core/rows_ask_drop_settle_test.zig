//! Forget selection settles queued writes in both write modes, including saves not yet staged on the worker.
const std = @import("std");
const fixture = @import("rows_async_fixture.zig");
const Ask = @import("rows_ask.zig").Ask;
const t = std.testing;

fn queuedSave(x: *fixture.Fixture) !void {
    const theirs = fixture.prompt(22);
    const unknown = fixture.prompt(23);
    x.f.prompt = &theirs;
    x.f.at = 600;
    try t.expect(x.s.keep(&theirs, 600, null, x.f.starts, x.f.spans)); // deliberately no write.step
    var named: Ask = .{ .op = .drop, .prompt = &unknown };
    named.answer(&x.s, .{});
    try t.expect(named.done.load(.acquire));
    try t.expectEqual(@as(u32, 0), named.dropped + named.disk_dropped + named.shared);
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    try t.expectEqualSlices(u32, theirs[0..601], x.r.states.items[0].tokens);
}

test "forget one conversation: a synchronous queued save publishes before selection" {
    const x = try fixture.Fixture.open("ask-drop-sync-queued", .off, true, 1 << 30);
    defer x.close();
    try queuedSave(x);
}

test "forget one conversation: an asynchronous queued save publishes before selection" {
    const x = try fixture.Fixture.open("ask-drop-async-queued", .off, false, 1 << 30);
    defer x.close();
    try queuedSave(x);
}
