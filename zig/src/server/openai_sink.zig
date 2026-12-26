const std = @import("std");
const json = @import("json");
const Value = json.Value;
const roleDelta = @import("chat_delta.zig").role;
const frame = @import("fast_sse/frame.zig");

pub fn StreamSink(comptime Run: type) type {
    return struct {
        run: *Run,
        tools: bool,
        prompt_len: usize,
        opened: bool = false,
        pending: std.ArrayList(Value) = .empty, // research progress waits for actual engine admission

        pub fn begin(ctx: *anyopaque, _: usize) error{Closed}!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            if (s.opened) return;
            const r = s.run;
            try r.out.vt.open(r.out.ctx, s.prompt_len);
            s.opened = true;
            if (!s.tools and r.is_chat) try r.emit(r.chunk(roleDelta(r.a) catch return error.Closed, null) catch return error.Closed);
            for (s.pending.items) |delta| try call(ctx, delta);
            s.pending.clearRetainingCapacity();
        }

        /// Prompt progress as a chunk with no choices, which clients reading choices skip.
        pub fn progress(ctx: *anyopaque, p: @import("engine_api").Progress) error{Closed}!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            if (!s.opened) return; // nothing goes before the stream's head
            if (s.run.out.vt.progress) |own| return own(s.run.out.ctx, p);
            const c = s.run.chunk(null, null) catch return error.Closed;
            @import("prompt_progress.zig").put(s.run.a, c.object, p) catch return error.Closed;
            return s.run.emit(c);
        }

        pub fn streamEvent(ctx: *anyopaque, event: @import("core").stream_tool.StreamEvent) error{Closed}!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            return @import("stream_tool_wire.zig").emit(s.run, event);
        }

        pub fn call(ctx: *anyopaque, delta: Value) error{Closed}!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            const r = s.run;
            if (!s.opened) return s.pending.append(r.a, delta) catch error.Closed;
            if (!s.tools) {
                // completions stream text only, with its logprob rows when asked
                if (!r.is_chat and delta != .string and (delta != .object or delta.object.get("content") == null)) return;
                if (try frame.send(r, delta)) return;
                return r.emit(r.chunk(delta, null) catch return error.Closed);
            }
            @import("openai_calls.zig").streamed(r, delta) catch return error.Closed;
            const filtered = r.policyDelta(delta) catch return error.Closed;
            const d = filtered orelse return;
            try r.prose();
            r.prose_sent.appendSlice(r.a, if (d == .string) d.string else d.strField("content") orelse "") catch return error.Closed;
            if (try frame.send(r, d)) return;
            return r.emit(r.chunk(d, null) catch return error.Closed);
        }
    };
}
