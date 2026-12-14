//! Several prompts answered at once on parallel streams.
const server = @import("server.zig");
const batch_mod = @import("batch.zig");
const std = @import("std");
const ServerEngine = server.ServerEngine;
const Tokenizer = server.Tokenizer;
const appendJsonEscaped = server.appendJsonEscaped;
const getJsonBool = server.getJsonBool;
const getJsonF32 = server.getJsonF32;
const getJsonUsize = server.getJsonUsize;
const sendError = server.sendError;
const sendJson = server.sendJson;
const writeAll = server.writeAll;
const shape = @import("server_request_shape.zig");

pub const handleStreamParallel = Methods.handleStreamParallel;

pub const Methods = struct {
    pub fn handleStreamParallel(self: *ServerEngine, fd: c_int, body: []const u8) !void {
        const parsed = std.json.parseFromSlice(std.json.Value, self.a, body, .{}) catch {
            sendError(fd, 400, "invalid_request_error", "invalid JSON body");
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            sendError(fd, 400, "invalid_request_error", "JSON body must be an object");
            return;
        }
        const obj = parsed.value.object;
        if (shape.checkStreamParallel(obj)) |msg| {
            sendError(fd, 400, "invalid_request_error", msg);
            return;
        }

        const stream_sse = getJsonBool(obj, "stream", false);
        const enable_thinking = getJsonBool(obj, "enable_thinking", false);
        const default_max = getJsonUsize(obj, "max_tokens", 256);
        const default_temp = getJsonF32(obj, "temperature", 0.0);

        const streams_val = obj.get("streams") orelse return sendError(fd, 400, "invalid_request_error", "missing streams array");
        const n = streams_val.array.items.len;
        batch_mod.host.admit(self.max_streams, n) catch {
            return sendError(fd, 400, "invalid_request_error", "streams count exceeds max_streams or is not a positive uint32");
        };

        const shared_text = if (obj.get("shared_messages")) |sm| blk: {
            var msgs = try self.a.alloc(Tokenizer.ChatMessage, sm.array.items.len);
            defer self.a.free(msgs);
            for (sm.array.items, 0..) |item, i| {
                const mo = item.object;
                msgs[i] = .{
                    .role = mo.get("role").?.string,
                    .content = if (mo.get("content")) |cv| (if (cv == .string) cv.string else "") else "",
                };
            }
            break :blk try self.tok.formatChatStyleMessages(self.a, msgs, false, enable_thinking);
        } else if (obj.get("shared_prompt")) |sp|
            try self.a.dupe(u8, sp.string)
        else
            try self.a.dupe(u8, "");
        defer self.a.free(shared_text);

        const shared_ids = try self.tok.encode(self.a, shared_text);
        defer self.a.free(shared_ids);

        var specs = try self.a.alloc(batch_mod.StreamSpec, n);
        defer self.a.free(specs);
        var stream_labels = try self.a.alloc([]const u8, n);
        defer self.a.free(stream_labels);
        var delta_allocs = try self.a.alloc([]u32, n);
        @memset(delta_allocs, &.{});
        defer {
            for (delta_allocs) |d| self.a.free(d);
            self.a.free(delta_allocs);
        }

        for (streams_val.array.items, 0..) |item, i| {
            const so = item.object;
            stream_labels[i] = if (so.get("id")) |idv| idv.string else "stream";
            const d_text = if (so.get("delta_messages")) |dm| blk: {
                var msgs = try self.a.alloc(Tokenizer.ChatMessage, dm.array.items.len);
                defer self.a.free(msgs);
                for (dm.array.items, 0..) |mi, k| {
                    const mo = mi.object;
                    msgs[k] = .{
                        .role = mo.get("role").?.string,
                        .content = if (mo.get("content")) |cv| (if (cv == .string) cv.string else "") else "",
                    };
                }
                break :blk try self.tok.formatChatStyleMessages(self.a, msgs, true, enable_thinking);
            } else if (so.get("delta_prompt")) |dp|
                try self.a.dupe(u8, dp.string)
            else
                try self.a.dupe(u8, "");
            defer self.a.free(d_text);

            delta_allocs[i] = try self.tok.encode(self.a, d_text);
            specs[i] = .{
                .delta_tokens = delta_allocs[i],
                .max_tokens = getJsonUsize(so, "max_tokens", default_max),
                .sampling = .{
                    .temperature = getJsonF32(so, "temperature", default_temp),
                    .top_p = getJsonF32(so, "top_p", 1.0),
                    .top_k = shape.getJsonU32(so, "top_k", 0),
                    .min_p = getJsonF32(so, "min_p", 0.0),
                    .seed = @intCast(getJsonUsize(so, "seed", 42 + i)),
                },
            };
        }

        if (self.prefix_cache) |*pc| pc.invalidate();
        const fe = try self.ensureForkEngine(n);

        const WaveSseCtx = struct {
            a: std.mem.Allocator,
            fd: c_int,
            tok: *Tokenizer,
            labels: []const []const u8,
            fn emit(raw: ?*anyopaque, sidx: usize, tok_id: u32) void {
                const s: *@This() = @ptrCast(@alignCast(raw.?));
                const piece = s.tok.decodeToken(tok_id);
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(s.a);
                const hdr = std.fmt.allocPrint(s.a, "data: {{\"stream_index\":{d},\"id\":\"", .{sidx}) catch return;
                defer s.a.free(hdr);
                buf.appendSlice(s.a, hdr) catch return;
                appendJsonEscaped(s.a, &buf, s.labels[sidx]) catch return;
                buf.appendSlice(s.a, "\",\"delta\":\"") catch return;
                appendJsonEscaped(s.a, &buf, piece) catch return;
                buf.appendSlice(s.a, "\"}\n\n") catch return;
                _ = writeAll(s.fd, buf.items);
            }
        };

        var ws_ctx = WaveSseCtx{ .a = self.a, .fd = fd, .tok = self.tok, .labels = stream_labels };
        if (stream_sse) {
            _ = writeAll(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
        }

        const out_lists = try self.a.alloc(std.ArrayList(u32), n);
        for (out_lists) |*l| l.* = .empty;
        defer {
            for (out_lists) |*l| l.deinit(self.a);
            self.a.free(out_lists);
        }

        const cb: ?batch_mod.StreamTokenCallback = if (stream_sse) WaveSseCtx.emit else null;
        var stats = try fe.runWave(shared_ids, specs, out_lists, self.a, cb, &ws_ctx);
        defer stats.deinit(self.a);

        if (stream_sse) {
            const summary = try std.fmt.allocPrint(self.a, "data: {{\"done\":true,\"num_streams\":{d},\"prefix_tokens\":{d},\"cached_tokens\":{d},\"total_generated\":{d},\"decode_tok_per_sec\":{d:.1},\"e2e_tok_per_sec\":{d:.1}}}\n\ndata: [DONE]\n\n", .{
                stats.num_streams, stats.prefix_tokens, stats.cached_tokens, stats.total_generated, stats.decodeTokPerSec(), stats.e2eTokPerSec(),
            });
            defer self.a.free(summary);
            _ = writeAll(fd, summary);
            return;
        }

        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(self.a);
        try json_buf.appendSlice(self.a, "{\"object\":\"stream_parallel.wave\",\"streams\":[");
        for (0..n) |i| {
            if (i > 0) try json_buf.append(self.a, ',');
            var tb: std.ArrayList(u8) = .empty;
            defer tb.deinit(self.a);
            for (out_lists[i].items) |tid| try tb.appendSlice(self.a, self.tok.decodeToken(tid));

            const pre = try std.fmt.allocPrint(self.a, "{{\"index\":{d},\"id\":\"", .{i});
            defer self.a.free(pre);
            try json_buf.appendSlice(self.a, pre);
            try appendJsonEscaped(self.a, &json_buf, stream_labels[i]);
            try json_buf.appendSlice(self.a, "\",\"text\":\"");
            try appendJsonEscaped(self.a, &json_buf, tb.items);
            const post = try std.fmt.allocPrint(self.a, "\",\"completion_tokens\":{d}}}", .{stats.per_stream_tokens[i]});
            defer self.a.free(post);
            try json_buf.appendSlice(self.a, post);
        }
        const foot = try std.fmt.allocPrint(self.a, "],\"usage\":{{\"num_streams\":{d},\"prefix_tokens\":{d},\"cached_tokens\":{d},\"total_generated\":{d},\"prefill_ms\":{d:.2},\"fork_ms\":{d:.2},\"delta_prefill_ms\":{d:.2},\"decode_ms\":{d:.2},\"decode_tok_per_sec\":{d:.1},\"e2e_tok_per_sec\":{d:.1}}}}}", .{
            stats.num_streams,
            stats.prefix_tokens,
            stats.cached_tokens,
            stats.total_generated,
            stats.prefill_ms,
            stats.fork_ms,
            stats.delta_prefill_ms,
            stats.decode_ms,
            stats.decodeTokPerSec(),
            stats.e2eTokPerSec(),
        });
        defer self.a.free(foot);
        try json_buf.appendSlice(self.a, foot);
        sendJson(fd, 200, json_buf.items);
    }
};
