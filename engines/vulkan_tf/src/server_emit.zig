//! The completion-local response emitter, with its literal type and method bodies.
const ParsedToolCall = @import("server_request.zig").ParsedToolCall;
const StopMatcher = @import("server_request.zig").StopMatcher;
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const appendJsonEscaped = @import("server_request.zig").appendJsonEscaped;
const net = @import("server_net.zig").net;
const parseInkling2ToolPayload = @import("server_request.zig").parseInkling2ToolPayload;
const std = @import("std");

pub const Emitter = struct {
    pub fn Context() type {
        const Ink2Phase = enum { idle, after_model, thinking, text, tool_json };

        const EmitCtx = struct {
            a: std.mem.Allocator,
            sock: net.Socket,
            tok: *Tokenizer,
            model_name: []const u8,
            is_chat: bool,
            is_inkling2: bool,
            stream: bool,
            stops: StopMatcher,
            pending: std.ArrayList(u8) = .empty,
            full_text: std.ArrayList(u8) = .empty,
            full_reasoning: std.ArrayList(u8) = .empty,
            tool_calls: std.ArrayList(ParsedToolCall) = .empty,
            ink2_phase: Ink2Phase = .idle,
            ink2_header: std.ArrayList(u8) = .empty,
            ink2_tool_buf: std.ArrayList(u8) = .empty,
            sse: std.ArrayList(u8) = .empty,
            hit_stop: bool = false,

            pub fn deinit(s: *@This()) void {
                s.pending.deinit(s.a);
                s.full_text.deinit(s.a);
                s.full_reasoning.deinit(s.a);
                for (s.tool_calls.items) |*tc| tc.deinit(s.a);
                s.tool_calls.deinit(s.a);
                s.ink2_header.deinit(s.a);
                s.ink2_tool_buf.deinit(s.a);
                s.sse.deinit(s.a);
            }

            fn sendChunk(s: *@This()) void {
                if (!net.sendAll(s.sock, s.sse.items)) s.hit_stop = true;
            }

            fn writeDeltaField(s: *@This(), field: []const u8, text: []const u8) void {
                if (text.len == 0) return;
                s.sse.clearRetainingCapacity();
                s.appendDeltaField(field, text) catch {
                    s.hit_stop = true;
                    return;
                };
                s.sendChunk();
            }

            fn appendDeltaField(s: *@This(), field: []const u8, text: []const u8) !void {
                const buf = &s.sse;
                if (s.is_chat) {
                    try buf.appendSlice(s.a, "data: {\"id\":\"vulkan_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"");
                    try appendJsonEscaped(s.a, buf, s.model_name);
                    try buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"");
                    try buf.appendSlice(s.a, field);
                    try buf.appendSlice(s.a, "\":\"");
                    try appendJsonEscaped(s.a, buf, text);
                    try buf.appendSlice(s.a, "\"},\"finish_reason\":null}]}\n\n");
                } else {
                    try buf.appendSlice(s.a, "data: {\"id\":\"vulkan_tf\",\"object\":\"text_completion\",\"model\":\"");
                    try appendJsonEscaped(s.a, buf, s.model_name);
                    try buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"text\":\"");
                    try appendJsonEscaped(s.a, buf, text);
                    try buf.appendSlice(s.a, "\",\"finish_reason\":null}]}\n\n");
                }
            }

            fn writeDelta(s: *@This(), text: []const u8) void {
                s.writeDeltaField("content", text);
            }

            fn writeToolCallDelta(s: *@This(), idx: usize, tc: ParsedToolCall) void {
                s.sse.clearRetainingCapacity();
                s.appendToolCallDelta(idx, tc) catch {
                    s.hit_stop = true;
                    return;
                };
                s.sendChunk();
            }

            fn appendToolCallDelta(s: *@This(), idx: usize, tc: ParsedToolCall) !void {
                const buf = &s.sse;
                try buf.appendSlice(s.a, "data: {\"id\":\"vulkan_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"");
                try appendJsonEscaped(s.a, buf, s.model_name);
                var id_hdr: [96]u8 = undefined;
                const hdr = try std.fmt.bufPrint(&id_hdr, "\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"", .{idx});
                try buf.appendSlice(s.a, hdr);
                try appendJsonEscaped(s.a, buf, tc.id);
                try buf.appendSlice(s.a, "\",\"type\":\"function\",\"function\":{\"name\":\"");
                try appendJsonEscaped(s.a, buf, tc.name);
                try buf.appendSlice(s.a, "\",\"arguments\":\"");
                try appendJsonEscaped(s.a, buf, tc.args_json);
                try buf.appendSlice(s.a, "\"}}]},\"finish_reason\":null}]}\n\n");
            }

            fn emitContentText(s: *@This(), piece: []const u8) bool {
                if (piece.len == 0) return true;
                if (!s.stream) {
                    s.full_text.appendSlice(s.a, piece) catch return false;
                    if (s.stops.count > 0) {
                        if (s.stops.findEarliest(s.full_text.items)) |pos| {
                            s.full_text.items.len = pos;
                            s.hit_stop = true;
                            return false;
                        }
                    }
                    return true;
                }
                if (s.stops.count == 0) {
                    s.writeDelta(piece);
                    return !s.hit_stop;
                }
                s.pending.appendSlice(s.a, piece) catch return false;
                if (s.stops.findEarliest(s.pending.items)) |pos| {
                    s.writeDelta(s.pending.items[0..pos]);
                    s.pending.clearRetainingCapacity();
                    s.hit_stop = true;
                    return false;
                }
                const hold = s.stops.max_len - 1;
                if (s.pending.items.len > hold) {
                    const flush_n = s.pending.items.len - hold;
                    s.writeDelta(s.pending.items[0..flush_n]);
                    std.mem.copyForwards(u8, s.pending.items[0..hold], s.pending.items[flush_n..]);
                    s.pending.items.len = hold;
                }
                return !s.hit_stop;
            }

            fn finalizeToolCall(s: *@This()) void {
                const tc = parseInkling2ToolPayload(s.a, s.tool_calls.items.len, s.ink2_header.items, s.ink2_tool_buf.items) catch return;
                const idx = s.tool_calls.items.len;
                s.tool_calls.append(s.a, tc) catch {
                    var tmp = tc;
                    tmp.deinit(s.a);
                    return;
                };
                if (s.stream) {
                    s.writeToolCallDelta(idx, s.tool_calls.items[idx]);
                }
            }

            fn onInk2Piece(s: *@This(), piece: []const u8) bool {
                if (std.mem.eql(u8, piece, "<|content_model_end_sampling|>")) {
                    if (s.ink2_phase == .tool_json and s.ink2_tool_buf.items.len > 0) {
                        s.finalizeToolCall();
                        s.ink2_tool_buf.clearRetainingCapacity();
                    }
                    s.ink2_phase = .idle;
                    return false;
                }
                if (std.mem.eql(u8, piece, "<|message_model|>")) {
                    s.ink2_phase = .after_model;
                    s.ink2_header.clearRetainingCapacity();
                    return true;
                }
                if (std.mem.eql(u8, piece, "<|content_thinking|>")) {
                    s.ink2_phase = .thinking;
                    return true;
                }
                if (std.mem.eql(u8, piece, "<|content_text|>")) {
                    s.ink2_phase = .text;
                    return true;
                }
                if (std.mem.eql(u8, piece, "<|content_invoke_tool_json|>") or std.mem.eql(u8, piece, "<|content_invoke_tool_text|>")) {
                    s.ink2_phase = .tool_json;
                    s.ink2_tool_buf.clearRetainingCapacity();
                    return true;
                }
                if (std.mem.eql(u8, piece, "<|end_message|>")) {
                    if (s.ink2_phase == .tool_json) {
                        s.finalizeToolCall();
                        s.ink2_tool_buf.clearRetainingCapacity();
                    }
                    s.ink2_header.clearRetainingCapacity();
                    s.ink2_phase = .idle;
                    return !s.hit_stop;
                }
                switch (s.ink2_phase) {
                    .after_model => {
                        s.ink2_header.appendSlice(s.a, piece) catch return false;
                        return true;
                    },
                    .thinking => {
                        if (s.stream) {
                            s.writeDeltaField("reasoning_content", piece);
                            return !s.hit_stop;
                        }
                        s.full_reasoning.appendSlice(s.a, piece) catch return false;
                        return true;
                    },
                    .tool_json => {
                        s.ink2_tool_buf.appendSlice(s.a, piece) catch return false;
                        return true;
                    },
                    .text, .idle => return s.emitContentText(piece),
                }
            }

            pub fn onTok(raw: ?*anyopaque, tok_id: u32) bool {
                const s: *@This() = @ptrCast(@alignCast(raw.?));
                if (s.hit_stop) return false;
                const piece = s.tok.decodeToken(tok_id);
                if (s.is_inkling2) return s.onInk2Piece(piece);
                return s.emitContentText(piece);
            }

            pub fn flushRemainder(s: *@This()) void {
                if (s.is_inkling2 and s.ink2_phase == .tool_json and s.ink2_tool_buf.items.len > 0) {
                    s.finalizeToolCall();
                    s.ink2_tool_buf.clearRetainingCapacity();
                    s.ink2_phase = .idle;
                }
                if (!s.hit_stop and s.pending.items.len > 0) {
                    s.writeDelta(s.pending.items);
                    s.pending.clearRetainingCapacity();
                }
            }
        };
        return EmitCtx;
    }
};
