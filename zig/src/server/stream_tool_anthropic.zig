const std = @import("std");
const json = @import("json");
const stream = @import("core").stream_tool;

pub fn emit(r: anytype, event: stream.StreamEvent, id: []const u8) error{Closed}!void {
    var frame: std.heap.ArenaAllocator = .init(r.conn.gpa);
    defer frame.deinit();
    const saved = r.a;
    r.a = frame.allocator();
    defer r.a = saved;
    switch (event) {
        .thinking_delta => |b| try r.text("thinking", b),
        .text_delta => |b| try r.text("text", b),
        .tool_call_start => |s| {
            try r.close();
            r.index += 1;
            r.kind = "tool_use";
            const block = try r.obj("tool_use");
            try r.put(block, "id", .{ .string = id });
            try r.put(block, "name", .{ .string = s.name });
            try r.put(block, "input", .{ .object = json.newObject(r.a) catch return error.Closed });
            const o = try r.obj("content_block_start");
            try r.put(o, "index", json.intValue(r.a, r.index) catch return error.Closed);
            try r.put(o, "content_block", .{ .object = block });
            try r.send("content_block_start", o);
        },
        .tool_call_args_delta => |d| {
            const delta = try r.obj("input_json_delta");
            try r.put(delta, "partial_json", .{ .string = d.bytes });
            const o = try r.obj("content_block_delta");
            try r.put(o, "index", json.intValue(r.a, r.index) catch return error.Closed);
            try r.put(o, "delta", .{ .object = delta });
            try r.send("content_block_delta", o);
        },
        .tool_call_end => try r.close(),
        .truncated => try r.close(),
        .stop_matched => {},
    }
}
