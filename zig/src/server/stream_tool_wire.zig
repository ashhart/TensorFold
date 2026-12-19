const std = @import("std");
const json = @import("json");
const stream = @import("core").stream_tool;
const V = json.Value;

pub fn emit(r: anytype, event: stream.StreamEvent) error{Closed}!void {
    var frame: std.heap.ArenaAllocator = .init(r.srv.gpa);
    defer frame.deinit();
    const a = frame.allocator();
    const id = if (event == .tool_call_start)
        r.call_ids.id(a, r.plan.input.choice, event.tool_call_start.index) catch return error.Closed
    else
        "";
    if (r.out.vt.stream_event) |send| return send(r.out.ctx, event, id);
    const saved = r.a;
    r.a = a;
    defer r.a = saved;
    if (!r.streamed_prose) try r.prose();
    const delta: V = switch (event) {
        .text_delta => |b| .{ .string = b },
        .thinking_delta => |b| @import("chat_delta.zig").deltaOf(a, "reasoning_content", b) catch return error.Closed,
        .tool_call_start => |s| call(a, s.index, s.name, id, "") catch return error.Closed,
        .tool_call_args_delta => |d| call(a, d.index, null, "", d.bytes) catch return error.Closed,
        else => return,
    };
    try r.emit(r.chunk(delta, null) catch return error.Closed);
}

fn call(a: std.mem.Allocator, index: u32, name: ?[]const u8, id: []const u8, args: []const u8) !V {
    const f = try json.newObject(a);
    try f.put(a, "arguments", .{ .string = args });
    const c = try json.newObject(a);
    try c.put(a, "index", try json.intValue(a, index));
    try c.put(a, "function", .{ .object = f });
    if (name) |n| {
        try f.put(a, "name", .{ .string = n });
        try c.put(a, "id", .{ .string = id });
        try c.put(a, "type", .{ .string = "function" });
    }
    return @import("tool_streaming.zig").wrapCalls(a, .{ .object = c });
}
