//! The streamed completion writer: SSE chunks, stop-sequence hold-back and the final flush.
const server = @import("server.zig");
const std = @import("std");
const StopMatcher = server.StopMatcher;
const appendJsonEscaped = server.appendJsonEscaped;

pub fn SseCtx(comptime Tokenizer: type, comptime writeAll: fn (c_int, []const u8) bool) type {
    return struct {
        a: std.mem.Allocator,
        fd: c_int,
        tok: *Tokenizer,
        model_name: []const u8,
        is_chat: bool,
        stops: StopMatcher,
        pending: std.ArrayList(u8) = .empty,
        chunk: std.ArrayList(u8) = .empty,
        hit_stop: bool = false,

        pub fn deinit(s: *@This()) void {
            s.pending.deinit(s.a);
            s.chunk.deinit(s.a);
        }

        fn writeDelta(s: *@This(), text: []const u8) void {
            if (text.len == 0) return;
            s.chunk.clearRetainingCapacity();
            s.appendDelta(text) catch {
                s.hit_stop = true;
                return;
            };
            if (!writeAll(s.fd, s.chunk.items)) s.hit_stop = true;
        }

        fn appendDelta(s: *@This(), text: []const u8) !void {
            const buf = &s.chunk;
            if (s.is_chat) {
                try buf.appendSlice(s.a, "data: {\"id\":\"mlx_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"");
                try appendJsonEscaped(s.a, buf, s.model_name);
                try buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"");
                try appendJsonEscaped(s.a, buf, text);
                try buf.appendSlice(s.a, "\"},\"finish_reason\":null}]}\n\n");
            } else {
                try buf.appendSlice(s.a, "data: {\"id\":\"mlx_tf\",\"object\":\"text_completion\",\"model\":\"");
                try appendJsonEscaped(s.a, buf, s.model_name);
                try buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"text\":\"");
                try appendJsonEscaped(s.a, buf, text);
                try buf.appendSlice(s.a, "\",\"finish_reason\":null}]}\n\n");
            }
        }

        pub fn emit(raw: ?*anyopaque, tok_id: u32) void {
            const ptr = raw orelse return;
            const s: *@This() = @ptrCast(@alignCast(ptr));
            if (s.hit_stop) return;
            s.push(s.tok.decodeToken(tok_id));
        }

        pub fn push(s: *@This(), piece: []const u8) void {
            if (s.hit_stop) return;
            if (s.stops.count == 0) {
                s.writeDelta(piece);
                return;
            }
            s.pending.appendSlice(s.a, piece) catch {
                s.pending.clearRetainingCapacity();
                s.hit_stop = true;
                return;
            };
            if (s.stops.findEarliest(s.pending.items)) |pos| {
                s.writeDelta(s.pending.items[0..pos]);
                s.pending.clearRetainingCapacity();
                s.hit_stop = true;
                return;
            }
            const hold = s.stops.max_len -| 1;
            if (s.pending.items.len > hold) {
                const flush_n = s.pending.items.len - hold;
                s.writeDelta(s.pending.items[0..flush_n]);
                if (s.hit_stop) {
                    s.pending.clearRetainingCapacity();
                    return;
                }
                std.mem.copyForwards(u8, s.pending.items[0..hold], s.pending.items[flush_n..]);
                s.pending.items.len = hold;
            }
        }

        pub fn flushRemainder(s: *@This()) void {
            if (!s.hit_stop and s.pending.items.len > 0) {
                s.writeDelta(s.pending.items);
                s.pending.clearRetainingCapacity();
            }
        }
    };
}
