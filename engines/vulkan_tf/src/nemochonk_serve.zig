//! NemoChonk chat-completions API HTTP/SSE server (/v1/chat/completions, /v1/completions, /v1/models, /health).
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const samp = @import("sampler.zig");
const net = @import("server_net.zig").net;
const shttp = @import("server_http.zig");
const sreq = @import("server_request.zig");
const semit = @import("server_emit.zig");
const nc_model = @import("nemochonk_model.zig");
const nc_cfg = @import("nemochonk_config.zig");
const nc_text = @import("nemochonk_text.zig");
const nc_cli = @import("nemochonk_cli.zig");

const NemochonkModel = nc_model.NemochonkModel;
const NemochonkTokenizer = nc_text.NemochonkTokenizer;
const outPrint = nc_cli.outPrint;
const errPrint = nc_cli.errPrint;
const parseCommonFlags = nc_cli.parseCommonFlags;

pub const NcEmitCtx = struct {
    const Phase = enum { normal, thinking, tool_call };

    a: std.mem.Allocator,
    sock: net.Socket,
    tok: *const NemochonkTokenizer,
    model_name: []const u8,
    is_chat: bool,
    stream: bool,
    stops: sreq.StopMatcher,
    phase: Phase = .normal,
    pending: std.ArrayList(u8) = .empty,
    tool_buf: std.ArrayList(u8) = .empty,
    full_text: std.ArrayList(u8) = .empty,
    full_reasoning: std.ArrayList(u8) = .empty,
    tool_calls: std.ArrayList(nc_text.ParsedToolCall) = .empty,
    hit_stop: bool = false,

    pub fn deinit(self: *NcEmitCtx) void {
        self.pending.deinit(self.a);
        self.tool_buf.deinit(self.a);
        self.full_text.deinit(self.a);
        self.full_reasoning.deinit(self.a);
        for (self.tool_calls.items) |*tc| tc.deinit(self.a);
        self.tool_calls.deinit(self.a);
    }

    fn writeDeltaField(self: *NcEmitCtx, field: []const u8, text: []const u8) void {
        if (text.len == 0) return;
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.a);
        if (self.is_chat) {
            buf.appendSlice(self.a, "data: {\"id\":\"vulkan_tf_nc\",\"object\":\"chat.completion.chunk\",\"model\":\"") catch return;
            sreq.appendJsonEscaped(self.a, &buf, self.model_name) catch return;
            buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"") catch return;
            buf.appendSlice(self.a, field) catch return;
            buf.appendSlice(self.a, "\":\"") catch return;
            sreq.appendJsonEscaped(self.a, &buf, text) catch return;
            buf.appendSlice(self.a, "\"},\"finish_reason\":null}]}\n\n") catch return;
        } else {
            buf.appendSlice(self.a, "data: {\"id\":\"vulkan_tf_nc\",\"object\":\"text_completion\",\"model\":\"") catch return;
            sreq.appendJsonEscaped(self.a, &buf, self.model_name) catch return;
            buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"text\":\"") catch return;
            sreq.appendJsonEscaped(self.a, &buf, text) catch return;
            buf.appendSlice(self.a, "\"},\"finish_reason\":null}]}\n\n") catch return;
        }
        if (!net.sendAll(self.sock, buf.items)) self.hit_stop = true;
    }

    fn writeToolCallDelta(self: *NcEmitCtx, idx: usize, tc: nc_text.ParsedToolCall) void {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.a);
        buf.appendSlice(self.a, "data: {\"id\":\"vulkan_tf_nc\",\"object\":\"chat.completion.chunk\",\"model\":\"") catch return;
        sreq.appendJsonEscaped(self.a, &buf, self.model_name) catch return;
        var hdr_b: [96]u8 = undefined;
        const hdr = std.fmt.bufPrint(&hdr_b, "\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"", .{idx}) catch return;
        buf.appendSlice(self.a, hdr) catch return;
        sreq.appendJsonEscaped(self.a, &buf, tc.id) catch return;
        buf.appendSlice(self.a, "\",\"type\":\"function\",\"function\":{\"name\":\"") catch return;
        sreq.appendJsonEscaped(self.a, &buf, tc.name) catch return;
        buf.appendSlice(self.a, "\",\"arguments\":\"") catch return;
        sreq.appendJsonEscaped(self.a, &buf, tc.args_json) catch return;
        buf.appendSlice(self.a, "\"}}]},\"finish_reason\":null}]}\n\n") catch return;
        if (!net.sendAll(self.sock, buf.items)) self.hit_stop = true;
    }

    fn emitText(self: *NcEmitCtx, s: []const u8) void {
        if (s.len == 0) return;
        if (self.phase == .thinking) {
            if (self.stream) self.writeDeltaField("reasoning_content", s) else self.full_reasoning.appendSlice(self.a, s) catch {};
        } else {
            if (self.stream) self.writeDeltaField("content", s) else self.full_text.appendSlice(self.a, s) catch {};
        }
    }

    pub fn flushToolCalls(self: *NcEmitCtx) void {
        while (self.tool_buf.items.len > 0) {
            const parsed = nc_text.parseOneMistralToolCall(self.a, self.tool_buf.items, self.tool_calls.items.len) catch return orelse break;
            const idx = self.tool_calls.items.len;
            self.tool_calls.append(self.a, parsed.call) catch {
                var owned = parsed.call;
                owned.deinit(self.a);
                return;
            };
            if (self.stream) self.writeToolCallDelta(idx, parsed.call);
            const rem = self.tool_buf.items[parsed.consumed..];
            std.mem.copyForwards(u8, self.tool_buf.items[0..rem.len], rem);
            self.tool_buf.items.len = rem.len;
            // Trim whitespace before next [TOOL_CALLS]
            var ws: usize = 0;
            while (ws < self.tool_buf.items.len and (self.tool_buf.items[ws] == ' ' or self.tool_buf.items[ws] == '\n' or self.tool_buf.items[ws] == '\r')) : (ws += 1) {}
            if (ws > 0) {
                const rem2 = self.tool_buf.items[ws..];
                std.mem.copyForwards(u8, self.tool_buf.items[0..rem2.len], rem2);
                self.tool_buf.items.len = rem2.len;
            }
            if (self.tool_buf.items.len == 0) {
                self.phase = .normal;
                break;
            }
        }
    }

    fn onToken(ud: ?*anyopaque, tok_id: u32) bool {
        const self: *NcEmitCtx = @ptrCast(@alignCast(ud.?));
        if (self.hit_stop) return false;
        const piece = self.tok.tokenPiece(tok_id);
        if (piece.len == 0) return true;

        if (self.is_chat) {
            if (std.mem.eql(u8, piece, "[THINK]")) {
                self.phase = .thinking;
                return true;
            }
            if (std.mem.eql(u8, piece, "[/THINK]")) {
                self.phase = .normal;
                return true;
            }
            if (std.mem.eql(u8, piece, "[TOOL_CALLS]")) {
                self.phase = .tool_call;
                self.tool_buf.appendSlice(self.a, piece) catch return false;
                return true;
            }
            if (self.phase == .tool_call) {
                self.tool_buf.appendSlice(self.a, piece) catch return false;
                self.flushToolCalls();
                return !self.hit_stop;
            }
        }

        if (self.stops.count == 0) {
            self.emitText(piece);
            return !self.hit_stop;
        }
        self.pending.appendSlice(self.a, piece) catch return false;
        if (self.stops.findEarliest(self.pending.items)) |pos| {
            self.emitText(self.pending.items[0..pos]);
            self.pending.clearRetainingCapacity();
            self.hit_stop = true;
            return false;
        }
        const hold = self.stops.max_len - 1;
        if (self.pending.items.len > hold) {
            const send_n = self.pending.items.len - hold;
            self.emitText(self.pending.items[0..send_n]);
            const rem = self.pending.items[send_n..];
            std.mem.copyForwards(u8, self.pending.items[0..rem.len], rem);
            self.pending.items.len = rem.len;
        }
        return !self.hit_stop;
    }

    fn finish(self: *NcEmitCtx) void {
        if (self.pending.items.len > 0 and !self.hit_stop) {
            self.emitText(self.pending.items);
            self.pending.clearRetainingCapacity();
        }
        if (self.tool_buf.items.len > 0) self.flushToolCalls();
    }
};

/// Resolve Mistral 5 request sampling params (model-card defaults: temp=1.0, top_p=1.0, min_p=0.005).
pub fn resolveSamplingParams(obj: std.json.ObjectMap) samp.SamplingParams {
    return .{
        .temperature = sreq.getJsonF32(obj, "temperature", nc_cfg.DEFAULT_TEMPERATURE),
        .top_p = sreq.getJsonF32(obj, "top_p", nc_cfg.DEFAULT_TOP_P),
        .top_k = sreq.getJsonU32(obj, "top_k", nc_cfg.DEFAULT_TOP_K),
        .min_p = sreq.getJsonF32(obj, "min_p", nc_cfg.DEFAULT_MIN_P),
        .seed = @intCast(sreq.getJsonUsize(obj, "seed", 42)),
        .repetition_penalty = sreq.getJsonF32(obj, "repetition_penalty", 1.0),
    };
}

pub fn sliceHttpBody(req: []const u8, he: usize, content_len: usize) []const u8 {
    if (he >= req.len) return &.{};
    return req[he .. he + @min(req.len - he, content_len)];
}

fn handleRequest(a: std.mem.Allocator, sock: net.Socket, m: *NemochonkModel, tok: *const NemochonkTokenizer, model_name: []const u8, enable_prefix_cache: bool) void {
    var req: std.ArrayList(u8) = .empty;
    defer req.deinit(a);
    var tmp: [8192]u8 = undefined;
    var hdr_end: ?usize = null;
    var content_len: usize = 0;

    while (req.items.len < 4 * 1024 * 1024) {
        const n = net.recvChunk(sock, &tmp);
        if (n <= 0) break;
        req.appendSlice(a, tmp[0..@intCast(n)]) catch return;
        if (hdr_end == null) {
            if (std.mem.indexOf(u8, req.items, "\r\n\r\n")) |p| {
                hdr_end = p + 4;
                content_len = shttp.parseContentLength(req.items[0..p]);
            }
        }
        if (hdr_end) |he| {
            if (req.items.len - he >= content_len) break;
        }
    }
    const he = hdr_end orelse return;
    const first_line_end = std.mem.indexOf(u8, req.items[0..he], "\r\n") orelse return;
    const req_line = req.items[0..first_line_end];
    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method = parts.next() orelse return;
    const path = parts.next() orelse return;
    const body = sliceHttpBody(req.items, he, content_len);

    if (std.mem.eql(u8, method, "OPTIONS")) {
        _ = net.sendAll(sock, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n");
        return;
    }
    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/health") or std.mem.eql(u8, path, "/"))) {
        shttp.sendJson(sock, 200, "{\"status\":\"ok\",\"engine\":\"vulkan_tf\",\"arch\":\"nemochonk\"}");
        return;
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
        var b: std.ArrayList(u8) = .empty;
        defer b.deinit(a);
        b.appendSlice(a, "{\"object\":\"list\",\"data\":[{\"id\":\"") catch return;
        sreq.appendJsonEscaped(a, &b, model_name) catch return;
        b.appendSlice(a, "\",\"object\":\"model\",\"owned_by\":\"tensorfold\"}]}") catch return;
        shttp.sendJson(sock, 200, b.items);
        return;
    }

    const is_chat = std.mem.eql(u8, path, "/v1/chat/completions");
    const is_comp = std.mem.eql(u8, path, "/v1/completions");
    if (!std.mem.eql(u8, method, "POST") or (!is_chat and !is_comp)) {
        shttp.sendError(sock, 404, "not_found", "unknown endpoint");
        return;
    }

    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch {
        shttp.sendError(sock, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        shttp.sendError(sock, 400, "invalid_request_error", "JSON body must be an object");
        return;
    }
    const obj = parsed.value.object;

    const max_tokens = sreq.getJsonUsize(obj, "max_tokens", sreq.getJsonUsize(obj, "max_completion_tokens", 1024));
    const stream = sreq.getJsonBool(obj, "stream", false);
    var enable_thinking = sreq.getJsonBool(obj, "enable_thinking", false);
    if (obj.get("chat_template_kwargs")) |ctk| {
        if (ctk == .object) enable_thinking = sreq.getJsonBool(ctk.object, "enable_thinking", enable_thinking);
    }

    const sampling = resolveSamplingParams(obj);

    const t_tok0 = os.nowNs();
    const prompt_ids = if (is_chat)
        tok.encodeChatRequest(a, obj, enable_thinking) catch {
            shttp.sendError(sock, 400, "invalid_request_error", "failed to encode chat messages");
            return;
        }
    else blk: {
        const pv = obj.get("prompt") orelse {
            shttp.sendError(sock, 400, "invalid_request_error", "missing prompt");
            return;
        };
        if (pv != .string) {
            shttp.sendError(sock, 400, "invalid_request_error", "prompt must be a string");
            return;
        }
        break :blk tok.encode(a, pv.string, true) catch {
            shttp.sendError(sock, 500, "internal_error", "tokenization failed");
            return;
        };
    };
    defer a.free(prompt_ids);
    const tok_ms = @as(f64, @floatFromInt(os.nowNs() - t_tok0)) / 1e6;

    if (stream) {
        _ = net.sendAll(sock, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
    }

    var emit = NcEmitCtx{
        .a = a,
        .sock = sock,
        .tok = tok,
        .model_name = model_name,
        .is_chat = is_chat,
        .stream = stream,
        .stops = sreq.StopMatcher.parse(obj),
    };
    defer emit.deinit();

    const stats = m.generate(prompt_ids, max_tokens, sampling, enable_prefix_cache, NcEmitCtx.onToken, &emit) catch |err| {
        if (!stream) shttp.sendError(sock, 500, "internal_error", @errorName(err));
        return;
    };
    emit.finish();

    const finish_reason: []const u8 = if (emit.tool_calls.items.len > 0)
        "tool_calls"
    else if (stats.generated_tokens >= max_tokens)
        "length"
    else
        "stop";

    errPrint("[REQ] prompt={d} cached={d} new={d} gen={d} tok={d:.1}ms prefill={d:.1}ms decode={d:.1}ms tps={d:.1} tools={d}\n", .{
        stats.prompt_tokens,
        stats.cached_tokens,
        stats.prompt_tokens -| stats.cached_tokens,
        stats.generated_tokens,
        tok_ms,
        stats.prefill_ms,
        stats.decode_ms,
        stats.decodeTps(),
        emit.tool_calls.items.len,
    });

    var resp: std.ArrayList(u8) = .empty;
    defer resp.deinit(a);
    if (stream) {
        resp.appendSlice(a, "data: {\"id\":\"vulkan_tf_nc\",\"object\":\"") catch return;
        resp.appendSlice(a, if (is_chat) "chat.completion.chunk" else "text_completion") catch return;
        resp.appendSlice(a, "\",\"model\":\"") catch return;
        sreq.appendJsonEscaped(a, &resp, model_name) catch return;
        var tail_b: [512]u8 = undefined;
        const tail = std.fmt.bufPrint(&tail_b, "\",\"choices\":[{{\"index\":0,{s},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}\n\ndata: [DONE]\n\n", .{
            if (is_chat) "\"delta\":{}" else "\"text\":\"\"",
            finish_reason,
            stats.prompt_tokens,
            stats.generated_tokens,
            stats.prompt_tokens + stats.generated_tokens,
            stats.cached_tokens,
        }) catch return;
        resp.appendSlice(a, tail) catch return;
        _ = net.sendAll(sock, resp.items);
    } else {
        resp.appendSlice(a, "{\"id\":\"vulkan_tf_nc\",\"object\":\"") catch return;
        resp.appendSlice(a, if (is_chat) "chat.completion" else "text_completion") catch return;
        resp.appendSlice(a, "\",\"model\":\"") catch return;
        sreq.appendJsonEscaped(a, &resp, model_name) catch return;
        if (is_chat) {
            resp.appendSlice(a, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"") catch return;
            sreq.appendJsonEscaped(a, &resp, emit.full_text.items) catch return;
            resp.append(a, '"') catch return;
            if (emit.full_reasoning.items.len > 0) {
                resp.appendSlice(a, ",\"reasoning_content\":\"") catch return;
                sreq.appendJsonEscaped(a, &resp, emit.full_reasoning.items) catch return;
                resp.append(a, '"') catch return;
            }
            if (emit.tool_calls.items.len > 0) {
                resp.appendSlice(a, ",\"tool_calls\":[") catch return;
                for (emit.tool_calls.items, 0..) |tc, ti| {
                    if (ti > 0) resp.append(a, ',') catch return;
                    resp.appendSlice(a, "{\"id\":\"") catch return;
                    sreq.appendJsonEscaped(a, &resp, tc.id) catch return;
                    resp.appendSlice(a, "\",\"type\":\"function\",\"function\":{\"name\":\"") catch return;
                    sreq.appendJsonEscaped(a, &resp, tc.name) catch return;
                    resp.appendSlice(a, "\",\"arguments\":\"") catch return;
                    sreq.appendJsonEscaped(a, &resp, tc.args_json) catch return;
                    resp.appendSlice(a, "\"}}") catch return;
                }
                resp.append(a, ']') catch return;
            }
            resp.appendSlice(a, "},\"finish_reason\":\"") catch return;
            resp.appendSlice(a, finish_reason) catch return;
            resp.appendSlice(a, "\"}],") catch return;
        } else {
            resp.appendSlice(a, "\",\"choices\":[{\"index\":0,\"text\":\"") catch return;
            sreq.appendJsonEscaped(a, &resp, emit.full_text.items) catch return;
            resp.appendSlice(a, "\",\"finish_reason\":\"") catch return;
            resp.appendSlice(a, finish_reason) catch return;
            resp.appendSlice(a, "\"}],") catch return;
        }
        var ubuf: [256]u8 = undefined;
        const ustr = std.fmt.bufPrint(&ubuf, "\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}", .{
            stats.prompt_tokens,
            stats.generated_tokens,
            stats.prompt_tokens + stats.generated_tokens,
            stats.cached_tokens,
        }) catch return;
        resp.appendSlice(a, ustr) catch return;
        shttp.sendJson(sock, 200, resp.items);
    }
}

pub fn cmdServe(a: std.mem.Allocator, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    const cf = try parseCommonFlags(rest);
    var host: []const u8 = "127.0.0.1";
    var port: u16 = 8080;
    var custom_name: ?[]const u8 = null;
    var enable_prefix_cache = true;

    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--host") and i + 1 < rest.len) {
            i += 1;
            host = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--port") and i + 1 < rest.len) {
            i += 1;
            port = try std.fmt.parseInt(u16, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--name") and i + 1 < rest.len) {
            i += 1;
            custom_name = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--no-prefix-cache")) {
            enable_prefix_cache = false;
        }
    }

    var ctx = try gpu.Context.init(a, cf.dev_idx);
    defer ctx.deinit();

    var tok = try NemochonkTokenizer.load(a, model_dir);
    defer tok.deinit();

    var m = try NemochonkModel.init(a, &ctx, model_dir, cf.max_ctx, .{
        .load_mtp = cf.use_mtp,
        .load_draft_head = cf.use_mtp or cf.draft_dir != null,
    }, cf.use_mtp, cf.draft_depth);
    defer m.deinit();
    const model_name = custom_name orelse m.w.c.variantName();
    if (cf.draft_dir) |dd| {
        try m.loadDFlash2(dd);
        if (cf.linear_dflash) m.dflash2.?.tree_mode = false;
    }
    m.use_copy_draft = cf.use_copy;
    m.use_tree_mtp = cf.use_tree;
    m.tree_beam = cf.tree_beam;
    m.tree_max_depth = cf.tree_max_depth;
    m.tree_stop_thresh = cf.tree_stop_thresh;

    try net.startup();
    defer net.cleanup();
    const srv = try net.openListen(host, port);
    defer net.closeSock(srv);

    outPrint("TensorFold vulkan_tf HTTP server listening on http://{s}:{d} (model={s}, device={s}, arch=nemochonk_mxfp4, load_ms={d:.1}, vram_gib={d:.2}, wmma={any}, uma={any}, mtp={any}, dflash2={any}, df2_tree={any}, depth={d}, max_context={d})\n", .{
        host,
        port,
        model_name,
        ctx.caps.name[0..ctx.caps.name_len],
        m.load_ms,
        @as(f64, @floatFromInt(m.totalVramBytes())) / (1024.0 * 1024.0 * 1024.0),
        ctx.caps.has_wmma_bf16_f32,
        ctx.caps.is_uma,
        m.use_mtp,
        m.use_dflash2,
        if (m.dflash2) |df| df.tree_mode else false,
        m.draft_depth,
        cf.max_ctx,
    });

    while (true) {
        const client = net.acceptClient(srv) orelse continue;
        defer net.closeSock(client);
        handleRequest(a, client, &m, &tok, model_name, enable_prefix_cache);
    }
    return 0;
}
