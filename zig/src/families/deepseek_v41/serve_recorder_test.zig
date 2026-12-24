const std = @import("std");
const api = @import("engine_api");
const Recorder = @import("serve_engine.zig").Recorder;

test "token recorder: stall configuration reaches the inner engine" {
    const Fixture = struct {
        timeout_ns: u64 = 0,
        fn configure(ctx: *anyopaque, config: api.stall.Config) !void {
            const f: *@This() = @ptrCast(@alignCast(ctx));
            f.timeout_ns = config.timeout_ns;
        }
    };
    var f: Fixture = .{};
    const inner: api.Engine = .{ .ctx = &f, .vtable = &.{
        .info = undefined,
        .submit = undefined,
        .cancel = undefined,
        .status = undefined,
        .memory = undefined,
        .configure_stall = Fixture.configure,
    } };
    var r: Recorder = .{ .gpa = std.testing.allocator, .io = std.testing.io, .inner = inner, .path = "unused" };
    defer r.deinit();
    const engine_ = r.engine();
    try std.testing.expect(engine_.vtable.configure_stall != null);
    try engine_.vtable.configure_stall.?(engine_.ctx, .{ .timeout_ns = 17 });
    try std.testing.expectEqual(@as(u64, 17), f.timeout_ns);
}

test "token recorder: a refused submission releases its prompt and live entry" {
    const Fixture = struct {
        calls: usize = 0,
        fn info(_: *anyopaque) api.Info {
            return .{};
        }
        fn submit(ctx: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
            const f: *@This() = @ptrCast(@alignCast(ctx));
            f.calls += 1;
            return error.Closed;
        }
        fn event(_: *anyopaque, _: api.Id, _: *const api.Event) void {}
    };
    var f: Fixture = .{};
    const inner: api.Engine = .{ .ctx = &f, .vtable = &.{
        .info = Fixture.info,
        .submit = Fixture.submit,
        .cancel = undefined,
        .status = undefined,
        .memory = undefined,
    } };
    var r: Recorder = .{ .gpa = std.testing.allocator, .io = std.testing.io, .inner = inner, .path = "unused" };
    defer r.deinit();
    const engine_ = r.engine();
    const request: api.Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 1 };
    const sink: api.Sink = .{ .ctx = &f, .event = Fixture.event };
    for ([_]api.Id{ 41, 42 }) |id| try std.testing.expectError(error.Closed, engine_.submit(id, &request, sink));
    try std.testing.expectEqual(@as(usize, 2), f.calls);
    try std.testing.expectEqual(@as(usize, 0), r.live.count());
}

test "token trace: the recorder wrapping the engine still serves its hand-off exports, and adds none" {
    const Ex = api.LaneHost.Export;
    const Inner = struct {
        var held: u8 = 0;
        fn info(_: *anyopaque) api.Info {
            unreachable;
        }
        fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
            unreachable;
        }
        fn cancel(_: *anyopaque, _: api.Id) void {}
        fn status(_: *anyopaque, _: *api.Status, _: []u32) void {}
        fn memory(_: *anyopaque, _: bool) ?api.Memory {
            return null;
        }
        fn openExport(_: *anyopaque, _: [16]u8, _: *[]const u8) Ex.Serve.OpenError!Ex.Stream {
            return error.NotHeld;
        }
        fn releaseExport(_: *anyopaque, _: [16]u8) bool {
            return false;
        }
        fn handoff(_: *anyopaque) ?Ex.Serve {
            return .{ .ptr = &held, .open = openExport, .release = releaseExport };
        }
    };
    const serving: api.Engine = .{ .ctx = &Inner.held, .vtable = &.{ .info = Inner.info, .submit = Inner.submit, .cancel = Inner.cancel, .status = Inner.status, .memory = Inner.memory, .handoff = Inner.handoff } };
    const plain: api.Engine = .{ .ctx = &Inner.held, .vtable = &.{ .info = Inner.info, .submit = Inner.submit, .cancel = Inner.cancel, .status = Inner.status, .memory = Inner.memory } };
    for ([_]api.Engine{ serving, plain }) |inner| {
        var r: Recorder = .{ .gpa = std.testing.allocator, .io = std.testing.io, .inner = inner, .path = "unwritten-trace.jsonl" };
        defer r.deinit();
        const traced = r.engine();
        try std.testing.expect(traced.ctx == @as(*anyopaque, &r)); // tracing: the recorder's own table, not the inner one
        const want: ?*anyopaque = if (inner.vtable.handoff == null) null else &Inner.held;
        try std.testing.expectEqual(want, if (Ex.serving(traced)) |s| s.ptr else null);
    }
}
