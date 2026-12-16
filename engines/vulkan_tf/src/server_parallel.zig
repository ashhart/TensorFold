//! Parallel-stream request handling for the Vulkan server.
const ServerEngine = @import("server.zig").ServerEngine;
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const appendJsonEscaped = @import("server_request.zig").appendJsonEscaped;
const batch_mod = @import("batch.zig");
const getJsonBool = @import("server_request.zig").getJsonBool;
const getJsonF32 = @import("server_request.zig").getJsonF32;
const getJsonU32 = @import("server_request.zig").getJsonU32;
const getJsonUsize = @import("server_request.zig").getJsonUsize;
const net = @import("server_net.zig").net;
const os = @import("os.zig");
const runInkling2Generate = @import("server_inkling.zig").runInkling2Generate;
const sendError = @import("server_http.zig").sendError;
const sendJson = @import("server_http.zig").sendJson;
const std = @import("std");

pub const Methods = struct {
    pub fn handleStreamParallel(self: *ServerEngine, sock: net.Socket, body: []const u8) !void {
        if (self.backend == .qwen4) {
            sendError(sock, 400, "invalid_request_error", "Qwen4 Ultra Vulkan runs one request at a time");
            return;
        }
        const parsed = std.json.parseFromSlice(std.json.Value, self.a, body, .{}) catch {
            sendError(sock, 400, "invalid_request_error", "invalid JSON body");
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            sendError(sock, 400, "invalid_request_error", "JSON body must be an object");
            return;
        }
        const obj = parsed.value.object;
        const stream = getJsonBool(obj, "stream", false);
        const def_max_tokens: u32 = getJsonU32(obj, "max_tokens", 128);
        const def_temp: f32 = getJsonF32(obj, "temperature", 0.0);
        const seed: u64 = @intCast(getJsonUsize(obj, "seed", 42));

        var shared_str: []const u8 = "";
        if (obj.get("shared_prompt")) |v| {
            if (v == .string) shared_str = v.string;
        } else if (obj.get("shared_prefix")) |v| {
            if (v == .string) shared_str = v.string;
        }

        var raw_deltas: std.ArrayList([]const u8) = .empty;
        defer raw_deltas.deinit(self.a);
        var stream_max: std.ArrayList(u32) = .empty;
        defer stream_max.deinit(self.a);
        var stream_temp: std.ArrayList(f32) = .empty;
        defer stream_temp.deinit(self.a);
        var use_full_prompts = false;

        if (obj.get("delta_prompts")) |dpv| {
            if (dpv != .array) {
                sendError(sock, 400, "invalid_request_error", "delta_prompts must be an array");
                return;
            }
            for (dpv.array.items) |it| {
                if (it != .string) {
                    sendError(sock, 400, "invalid_request_error", "delta_prompts entries must be strings");
                    return;
                }
                try raw_deltas.append(self.a, it.string);
                try stream_max.append(self.a, def_max_tokens);
                try stream_temp.append(self.a, def_temp);
            }
        } else if (obj.get("streams")) |sv| {
            if (sv != .array) {
                sendError(sock, 400, "invalid_request_error", "streams must be an array");
                return;
            }
            for (sv.array.items) |it| {
                if (it == .string) {
                    try raw_deltas.append(self.a, it.string);
                    try stream_max.append(self.a, def_max_tokens);
                    try stream_temp.append(self.a, def_temp);
                } else if (it == .object) {
                    const so = it.object;
                    const dv = so.get("delta") orelse so.get("prompt");
                    const ds = if (dv != null and dv.? == .string) dv.?.string else "";
                    try raw_deltas.append(self.a, ds);
                    try stream_max.append(self.a, getJsonU32(so, "max_tokens", def_max_tokens));
                    try stream_temp.append(self.a, getJsonF32(so, "temperature", def_temp));
                }
            }
        } else if (obj.get("prompts")) |pv| {
            if (pv != .array) {
                sendError(sock, 400, "invalid_request_error", "prompts must be an array");
                return;
            }
            use_full_prompts = true;
            for (pv.array.items) |it| {
                if (it != .string) {
                    sendError(sock, 400, "invalid_request_error", "prompts entries must be strings");
                    return;
                }
                try raw_deltas.append(self.a, it.string);
                try stream_max.append(self.a, def_max_tokens);
                try stream_temp.append(self.a, def_temp);
            }
        } else {
            sendError(sock, 400, "invalid_request_error", "missing delta_prompts, streams, or prompts");
            return;
        }

        const n_streams = raw_deltas.items.len;
        batch_mod.host.admit(0, n_streams) catch {
            sendError(sock, 400, "invalid_request_error", "stream count must be a positive uint32");
            return;
        };

        if (obj.get("max_tokens")) |mv| {
            if (mv == .array) {
                for (0..@min(mv.array.items.len, n_streams)) |i| {
                    if (mv.array.items[i] == .integer and mv.array.items[i].integer >= 0) {
                        stream_max.items[i] = std.math.cast(u32, mv.array.items[i].integer) orelse continue;
                    }
                }
            }
        }
        if (obj.get("temperature")) |tv| {
            if (tv == .array) {
                for (0..@min(tv.array.items.len, n_streams)) |i| {
                    stream_temp.items[i] = switch (tv.array.items[i]) {
                        .float => |f| @floatCast(f),
                        .integer => |iv| @floatFromInt(iv),
                        else => stream_temp.items[i],
                    };
                }
            }
        }

        var owned_tok_lists: std.ArrayList([]u32) = .empty;
        defer {
            for (owned_tok_lists.items) |sl| self.a.free(sl);
            owned_tok_lists.deinit(self.a);
        }

        var shared_ids: []const u32 = &.{};
        const delta_slices = try self.a.alloc([]const u32, n_streams);
        defer self.a.free(delta_slices);

        if (use_full_prompts) {
            const full_slices = try self.a.alloc([]const u32, n_streams);
            defer self.a.free(full_slices);
            for (0..n_streams) |i| {
                const enc = try self.tok.encode(self.a, raw_deltas.items[i]);
                owned_tok_lists.append(self.a, enc) catch |err| {
                    self.a.free(enc);
                    return err;
                };
                full_slices[i] = enc;
            }
            const lcp = batch_mod.longestCommonPrefix(full_slices[0..n_streams]);
            shared_ids = full_slices[0][0..lcp];
            for (0..n_streams) |i| delta_slices[i] = full_slices[i][lcp..];
        } else {
            if (shared_str.len > 0) {
                const enc_s = try self.tok.encode(self.a, shared_str);
                owned_tok_lists.append(self.a, enc_s) catch |err| {
                    self.a.free(enc_s);
                    return err;
                };
                shared_ids = enc_s;
            }
            for (0..n_streams) |i| {
                if (raw_deltas.items[i].len > 0) {
                    const enc_d = try self.tok.encode(self.a, raw_deltas.items[i]);
                    owned_tok_lists.append(self.a, enc_d) catch |err| {
                        self.a.free(enc_d);
                        return err;
                    };
                    delta_slices[i] = enc_d;
                } else {
                    delta_slices[i] = &.{};
                }
            }
        }

        const max_ctx = self.maxContext();
        const specs = try self.a.alloc(batch_mod.StreamSpec, n_streams);
        defer self.a.free(specs);
        for (0..n_streams) |i| {
            const total_in = shared_ids.len + delta_slices[i].len;
            if (total_in == 0 or total_in >= max_ctx) {
                sendError(sock, 400, "invalid_request_error", "stream prompt empty or exceeds max_context");
                return;
            }
            const avail: u32 = @intCast(@as(usize, max_ctx) - total_in);
            specs[i] = .{
                .delta_tokens = delta_slices[i],
                .max_tokens = @min(stream_max.items[i], avail),
                .sampling = .{
                    .temperature = stream_temp.items[i],
                    .seed = seed +% i,
                },
            };
        }

        const WaveEmit = struct {
            a: std.mem.Allocator,
            sock: net.Socket,
            tok: *Tokenizer,
            stream: bool,
            texts: []std.ArrayList(u8),
            counts: []usize,
            dead: bool = false,

            fn deinit(w: *@This(), n: usize) void {
                for (0..n) |i| w.texts[i].deinit(w.a);
                w.a.free(w.texts);
                w.a.free(w.counts);
            }

            fn onWaveTok(raw: ?*anyopaque, sid: usize, tok_id: u32) bool {
                const w: *@This() = @ptrCast(@alignCast(raw.?));
                if (w.dead) return false;
                const piece = w.tok.decodeToken(tok_id);
                w.counts[sid] += 1;
                if (!w.stream) {
                    w.texts[sid].appendSlice(w.a, piece) catch return false;
                    return true;
                }
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(w.a);
                var hdr: [96]u8 = undefined;
                const hs = std.fmt.bufPrint(&hdr, "data: {{\"stream\":{d},\"token_id\":{d},\"text\":\"", .{ sid, tok_id }) catch return false;
                buf.appendSlice(w.a, hs) catch return false;
                appendJsonEscaped(w.a, &buf, piece) catch return false;
                buf.appendSlice(w.a, "\"}\n\n") catch return false;
                if (!net.sendAll(w.sock, buf.items)) {
                    w.dead = true;
                    return false;
                }
                return true;
            }
        };

        var emit = make_emit: {
            const texts = try self.a.alloc(std.ArrayList(u8), n_streams);
            @memset(texts, .empty);
            errdefer self.a.free(texts);
            const counts = try batch_mod.host.zeroed(usize, self.a, n_streams);
            break :make_emit WaveEmit{
                .a = self.a,
                .sock = sock,
                .tok = self.tok,
                .stream = stream,
                .texts = texts,
                .counts = counts,
            };
        };
        defer emit.deinit(n_streams);

        const runner = try self.ensureWaveRunner(n_streams);
        if (stream) {
            self.stream_started = true;
            _ = net.sendAll(sock, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
        }

        var wstats: batch_mod.WaveStats = .{};
        defer wstats.deinit(self.a);
        if (runner) |wr| {
            wstats = try wr.streamParallel(shared_ids, specs[0..n_streams], WaveEmit.onWaveTok, &emit);
        } else {
            wstats.num_streams = n_streams;
            wstats.prefix_tokens = shared_ids.len;
            wstats.per_stream_tokens = try batch_mod.host.zeroed(usize, self.a, n_streams);
            const t_all = os.nowMs();
            var full_ids: std.ArrayList(u32) = .empty;
            defer full_ids.deinit(self.a);
            for (0..n_streams) |sid| {
                full_ids.clearRetainingCapacity();
                try full_ids.appendSlice(self.a, shared_ids);
                try full_ids.appendSlice(self.a, specs[sid].delta_tokens);
                const SeqCtx = struct {
                    emit: *WaveEmit,
                    sid: usize,
                    fn cb(raw: ?*anyopaque, tid: u32) bool {
                        const c: *@This() = @ptrCast(@alignCast(raw.?));
                        return WaveEmit.onWaveTok(c.emit, c.sid, tid);
                    }
                };
                var sctx = SeqCtx{ .emit = &emit, .sid = sid };
                const st = switch (self.backend) {
                    .qwen4 => unreachable,
                    .standard => |m| try m.generate(full_ids.items, .{
                        .max_tokens = specs[sid].max_tokens,
                        .sampling = specs[sid].sampling,
                        .stop_on_eos = true,
                    }, SeqCtx.cb, &sctx),
                    .inkling2 => |ink2| try runInkling2Generate(
                        self.a,
                        ink2,
                        full_ids.items,
                        .{
                            .max_tokens = specs[sid].max_tokens,
                            .sampling = specs[sid].sampling,
                            .stop_on_eos = true,
                        },
                        self.draft_depth,
                        false,
                        &self.ink2_prev_tokens,
                        SeqCtx.cb,
                        &sctx,
                    ),
                };
                wstats.per_stream_tokens[sid] = st.completion_tokens;
                wstats.total_generated += st.completion_tokens;
                wstats.prefill_ms += st.prefill_ms;
                wstats.decode_ms += st.decode_ms;
            }
            if (wstats.decode_ms <= 0.0) wstats.decode_ms = os.nowMs() - t_all;
        }

        if (stream) {
            const done = try std.fmt.allocPrint(self.a, "data: {{\"done\":true,\"usage\":{{\"prefix_tokens\":{d},\"cached_tokens\":{d},\"total_generated\":{d},\"tok_per_sec\":{d:.1}}}}}\n\ndata: [DONE]\n\n", .{
                wstats.prefix_tokens, wstats.cached_tokens, wstats.total_generated, wstats.decodeTokPerSec(),
            });
            defer self.a.free(done);
            _ = net.sendAll(sock, done);
            return;
        }

        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(self.a);
        try json_buf.appendSlice(self.a, "{\"object\":\"parallel.wave\",\"model\":\"");
        try appendJsonEscaped(self.a, &json_buf, self.model_name);
        try json_buf.appendSlice(self.a, "\",\"streams\":[");
        for (0..n_streams) |i| {
            if (i > 0) try json_buf.append(self.a, ',');
            var s_hdr: [64]u8 = undefined;
            const sh = std.fmt.bufPrint(&s_hdr, "{{\"index\":{d},\"text\":\"", .{i}) catch unreachable;
            try json_buf.appendSlice(self.a, sh);
            try appendJsonEscaped(self.a, &json_buf, emit.texts[i].items);
            var s_tail: [64]u8 = undefined;
            const stail = std.fmt.bufPrint(&s_tail, "\",\"tokens\":{d}}}", .{emit.counts[i]}) catch unreachable;
            try json_buf.appendSlice(self.a, stail);
        }
        const tail = try std.fmt.allocPrint(self.a, "],\"usage\":{{\"prefix_tokens\":{d},\"cached_tokens\":{d},\"total_generated\":{d},\"prefill_ms\":{d:.2},\"decode_ms\":{d:.2},\"tok_per_sec\":{d:.1}}}}}", .{
            wstats.prefix_tokens, wstats.cached_tokens, wstats.total_generated, wstats.prefill_ms, wstats.decode_ms, wstats.decodeTokPerSec(),
        });
        defer self.a.free(tail);
        try json_buf.appendSlice(self.a, tail);
        sendJson(sock, 200, json_buf.items);
    }
};
