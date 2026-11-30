//! Native submission refuses malformed biases and prompt-only work before calling a backend.
const std = @import("std");
const api = @import("engine_api.zig");

const Spy = struct {
    offered: bool = true,
    submissions: usize = 0,
    fn engine(s: *Spy) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(ctx: *anyopaque) api.Info {
        const s: *Spy = @ptrCast(@alignCast(ctx));
        return .{ .context_window = 8, .logit_bias = s.offered };
    }
    fn submit(ctx: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        const s: *Spy = @ptrCast(@alignCast(ctx));
        s.submissions += 1;
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
    fn event(_: *anyopaque, _: api.Id, _: *const api.Event) void {}
};

test "bias admission: malformed native entries and prompt-only requests never reach the backend" {
    var spy: Spy = .{};
    const engine = spy.engine();
    const sink: api.Sink = .{ .ctx = &spy, .event = Spy.event };
    var request: api.Request = .{ .prompt = &.{1}, .max_tokens = 1 };
    for ([_][]const api.LogitBias{
        &.{ .{ .token = 1, .value = 0 }, .{ .token = 1, .value = 2 } },
        &.{ .{ .token = 2, .value = 0 }, .{ .token = 1, .value = 2 } },
        &.{.{ .token = 1, .value = std.math.nan(f32) }},
        &.{.{ .token = 1, .value = 101 }},
    }) |entries| {
        request.logit_bias = entries;
        try std.testing.expectError(error.InvalidRequest, engine.submit(1, &request, sink));
    }
    request.logit_bias = &.{.{ .token = 1, .value = 2 }};
    spy.offered = false;
    try std.testing.expectError(error.InvalidRequest, engine.submit(1, &request, sink));
    spy.offered = true;
    var vector: [1]f32 = undefined;
    request.embedding = .{ .ends = &.{1}, .dimensions = 1, .output = &vector };
    try std.testing.expectError(error.InvalidRequest, engine.submit(1, &request, sink));
    try std.testing.expectEqual(@as(usize, 0), spy.submissions);
    request.embedding = null;
    try engine.submit(1, &request, sink);
    try std.testing.expectEqual(@as(usize, 1), spy.submissions);
    spy.offered = false;
    request.logit_bias = &.{};
    try engine.submit(2, &request, sink);
    try std.testing.expectEqual(@as(usize, 2), spy.submissions);
}
