//! A completion request (chat or text): parse, generate, and stream or return the reply.
const server = @import("server.zig");
const origin = @import("server_origin.zig");
const samp_mod = @import("sampler.zig");
const loop_guard = @import("loop_guard.zig");
const spec_mod = @import("speculate.zig");
const tool_mistral = @import("tool_mistral.zig");
const std = @import("std");
const ServerEngine = server.ServerEngine;
const StopMatcher = server.StopMatcher;
const Tokenizer = server.Tokenizer;
const appendJsonEscaped = server.appendJsonEscaped;
const getJsonBool = server.getJsonBool;
const getJsonF32 = server.getJsonF32;
const getJsonUsize = server.getJsonUsize;
const nowMs = server.nowMs;
const sendError = server.sendError;
const sendJson = server.sendJson;
const writeAll = server.writeAll;
const qwen4 = @import("server_qwen4.zig");
const SseCtx = @import("server_sse.zig").SseCtx(Tokenizer, writeAll);
const shape = @import("server_request_shape.zig");

pub const handleCompletion = Methods.handleCompletion;

pub fn collectTextParts(a: std.mem.Allocator, strings: *std.ArrayList([]u8), parts: []const std.json.Value) ![]const u8 {
    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(a);
    for (parts) |part| {
        if (part == .object) {
            if (part.object.get("text")) |value| {
                if (value == .string) try text.appendSlice(a, value.string);
            }
        }
    }
    const owned = try text.toOwnedSlice(a);
    errdefer a.free(owned);
    try strings.append(a, owned);
    return owned;
}

/// Rewrite `[TOOL_CALLS]` blocks only for Mistral/Tekken chat models so other chat styles stay verbatim.
pub fn rewriteNonStreamChat(a: std.mem.Allocator, is_chat: bool, style: tool_mistral.ChatStyle, is_nemochonk: bool, text: []const u8) ![]const u8 {
    if (!is_chat) return text;
    if (!is_nemochonk and style != .mistral and style != .mistral5) return text;
    if (std.mem.indexOf(u8, text, "[TOOL_CALLS]") == null) return text;
    return tool_mistral.rewrite(a, text);
}

/// The longest prefix of `text` that does not end inside a UTF-8 sequence (server_sse.zig's rule).
fn wholeUtf8Len(text: []const u8) usize {
    var back: usize = 1;
    while (back <= @min(text.len, 3)) : (back += 1) {
        const b = text[text.len - back];
        if (b & 0xC0 == 0x80) continue;
        const need = std.unicode.utf8ByteSequenceLength(b) catch return text.len;
        return if (need > back) text.len - back else text.len;
    }
    return text.len;
}

pub const Methods = struct {
    pub fn handleCompletion(self: *ServerEngine, fd: c_int, body: []const u8, is_chat: bool) !void {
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
        if (shape.checkCompletion(obj, is_chat)) |msg| {
            sendError(fd, 400, "invalid_request_error", msg);
            return;
        }
        if (self.qwen4) |q| {
            if (qwen4.check(obj, self.model_name, is_chat)) |refusal|
                return sendError(fd, refusal.status, if (refusal.status == 404) "model_not_found" else "invalid_request_error", refusal.message);
            if (!q.available(q.ctx)) return sendError(fd, 503, "engine_unavailable", "Qwen4 inference is unavailable");
        }

        const max_tokens: usize = getJsonUsize(obj, "max_tokens", getJsonUsize(obj, "max_completion_tokens", 256));
        const stream = getJsonBool(obj, "stream", false);
        var include_usage = true;
        if (obj.get("stream_options")) |so| {
            if (so == .object) include_usage = getJsonBool(so.object, "include_usage", true);
        }
        var enable_thinking = self.default_thinking;
        if (obj.get("chat_template_kwargs")) |ctk| {
            if (ctk == .object) enable_thinking = getJsonBool(ctk.object, "enable_thinking", self.default_thinking);
        }
        const rep_pen = getJsonF32(obj, "repetition_penalty", 1.0);
        const freq_pen = getJsonF32(obj, "frequency_penalty", 0.0);
        const pres_pen = getJsonF32(obj, "presence_penalty", 0.0);
        const has_penalties = (rep_pen != 1.0 and rep_pen > 0.0) or freq_pen != 0.0 or pres_pen != 0.0;

        const sampling = samp_mod.SamplingParams{
            .temperature = getJsonF32(obj, "temperature", 0.0),
            .top_p = getJsonF32(obj, "top_p", 1.0),
            .top_k = shape.getJsonU32(obj, "top_k", 0),
            .min_p = @import("config_mistral5.zig").resolveMinP(if (self.model) |m| m.c.arch else null, obj),
            .seed = @intCast(getJsonUsize(obj, "seed", 42)),
            .repetition_penalty = if (rep_pen > 0.0) rep_pen else 1.0,
            .frequency_penalty = freq_pen,
            .presence_penalty = pres_pen,
        };
        const stop_matcher = StopMatcher.parse(obj);

        var all_vis_embs: std.ArrayList(u16) = .empty;
        defer all_vis_embs.deinit(self.a);
        var has_images = false;

        const prompt_ids: []u32 = if (self.qwen4) |q| q.encode(q.ctx, self.a, qwen4.prompt(obj, is_chat, enable_thinking)) catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.MissingChatTemplate => return sendError(fd, 400, "invalid_request_error", "Qwen4 chat requires a chat template"),
            else => return sendError(fd, 400, "invalid_request_error", "unable to encode the Qwen4 text request"),
        } else if (is_chat) blk: {
            const msgs_val = obj.get("messages") orelse return sendJson(fd, 400, "{\"error\":\"missing messages\"}");
            // Check if any message contains multimodal content arrays with image_url/image parts
            for (msgs_val.array.items) |item| {
                if (item.object.get("content")) |cv| {
                    if (cv == .array) {
                        for (cv.array.items) |part| {
                            if (part == .object) {
                                const pt = if (part.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                                if (std.mem.eql(u8, pt, "image_url") or std.mem.eql(u8, pt, "image")) {
                                    has_images = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (!has_images) {
                var msgs = try self.a.alloc(Tokenizer.ChatMessage, msgs_val.array.items.len);
                defer self.a.free(msgs);
                var tmp_strs: std.ArrayList([]u8) = .empty;
                defer {
                    for (tmp_strs.items) |s| self.a.free(s);
                    tmp_strs.deinit(self.a);
                }
                for (msgs_val.array.items, 0..) |item, i| {
                    const mo = item.object;
                    const role = mo.get("role").?.string;
                    var content: []const u8 = "";
                    if (mo.get("content")) |cv| {
                        if (cv == .string) {
                            content = cv.string;
                        } else if (cv == .array) {
                            content = try collectTextParts(self.a, &tmp_strs, cv.array.items);
                        }
                    }
                    var tool_call_id: []const u8 = "";
                    if (mo.get("tool_call_id")) |tcv| {
                        if (tcv == .string) tool_call_id = tcv.string;
                    }
                    if (std.mem.eql(u8, role, "assistant") and (self.tok.chat_style == .mistral5 or self.tok.chat_style == .mistral)) {
                        if (try tool_mistral.formatAssistantMessageWithToolCalls(self.a, &tmp_strs, content, mo.get("tool_calls"))) |with_tc| content = with_tc;
                    }
                    msgs[i] = .{ .role = role, .content = content, .tool_call_id = tool_call_id };
                }
                const rendered = try self.tok.formatChatStyleMessages(self.a, msgs, true, enable_thinking);
                defer self.a.free(rendered);
                break :blk try self.tok.encode(self.a, rendered);
            }

            // Multimodal chat prompt construction (Qwen3.5-VL & Gemma 3-VL)
            const ve = self.vision orelse return sendError(fd, 400, "invalid_request_error", "model does not include a vision encoder");
            var ids_acc: std.ArrayList(u32) = .empty;
            errdefer ids_acc.deinit(self.a);
            const is_gemma = (ve.c.kind == .gemma3_siglip);
            if (is_gemma) {
                const bos = try self.tok.encode(self.a, "<bos>");
                defer self.a.free(bos);
                try ids_acc.appendSlice(self.a, bos);
            }
            for (msgs_val.array.items) |item| {
                const mo = item.object;
                const role = mo.get("role").?.string;
                const hdr = if (is_gemma)
                    try std.fmt.allocPrint(self.a, "<start_of_turn>{s}\n", .{if (std.mem.eql(u8, role, "assistant")) "model" else role})
                else
                    try std.fmt.allocPrint(self.a, "<|im_start|>{s}\n", .{role});
                defer self.a.free(hdr);
                const h_ids = try self.tok.encode(self.a, hdr);
                defer self.a.free(h_ids);
                try ids_acc.appendSlice(self.a, h_ids);

                if (mo.get("content")) |cv| {
                    if (cv == .string) {
                        const t_ids = try self.tok.encode(self.a, cv.string);
                        defer self.a.free(t_ids);
                        try ids_acc.appendSlice(self.a, t_ids);
                    } else if (cv == .array) {
                        for (cv.array.items) |part| {
                            if (part != .object) continue;
                            const po = part.object;
                            const pt = if (po.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                            if (std.mem.eql(u8, pt, "image_url") or std.mem.eql(u8, pt, "image")) {
                                const url_opt = shape.imageSource(po);
                                if (url_opt) |url| {
                                    if (!shape.inlineImage(url)) return error.InvalidImageSource;
                                    const enc_img = try ve.encodeImage(self.a, url);
                                    defer enc_img.deinit(self.a);
                                    try all_vis_embs.appendSlice(self.a, enc_img.embs);
                                    try ids_acc.append(self.a, ve.c.vision_start_token_id);
                                    for (0..enc_img.num_tokens) |_| try ids_acc.append(self.a, ve.c.image_token_id);
                                    try ids_acc.append(self.a, ve.c.vision_end_token_id);
                                }
                            } else if (po.get("text")) |tv| {
                                if (tv == .string and tv.string.len > 0) {
                                    const t_ids = try self.tok.encode(self.a, tv.string);
                                    defer self.a.free(t_ids);
                                    try ids_acc.appendSlice(self.a, t_ids);
                                }
                            }
                        }
                    }
                }
                const ftr = if (is_gemma) "<end_of_turn>\n" else "<|im_end|>\n";
                const f_ids = try self.tok.encode(self.a, ftr);
                defer self.a.free(f_ids);
                try ids_acc.appendSlice(self.a, f_ids);
            }
            const gen_hdr = if (is_gemma)
                "<start_of_turn>model\n"
            else if (enable_thinking)
                "<|im_start|>assistant\n<think>\n"
            else
                "<|im_start|>assistant\n<think>\n\n</think>\n\n";
            const g_ids = try self.tok.encode(self.a, gen_hdr);
            defer self.a.free(g_ids);
            try ids_acc.appendSlice(self.a, g_ids);
            break :blk try ids_acc.toOwnedSlice(self.a);
        } else blk: {
            const p = obj.get("prompt") orelse return sendError(fd, 400, "invalid_request_error", "missing prompt");
            break :blk try self.tok.encode(self.a, p.string);
        };
        defer self.a.free(prompt_ids);

        if (prompt_ids.len == 0) {
            sendError(fd, 400, "invalid_request_error", "empty prompt");
            return;
        }
        if (prompt_ids.len >= self.maxContext()) {
            const msg = try std.fmt.allocPrint(self.a, "prompt length ({d} tokens) exceeds max_context ({d})", .{ prompt_ids.len, self.maxContext() });
            defer self.a.free(msg);
            sendError(fd, 400, "invalid_request_error", msg);
            return;
        }
        const avail_tokens: usize = @as(usize, self.maxContext()) - prompt_ids.len;
        const max_tokens_clamped: usize = @min(max_tokens, avail_tokens);

        var sse_ctx = SseCtx{ .a = self.a, .fd = fd, .tok = self.tok, .model_name = self.model_name, .is_chat = is_chat, .stops = stop_matcher };
        defer sse_ctx.deinit();
        if (stream) {
            var stream_head: [origin.head_max]u8 = undefined;
            _ = writeAll(fd, origin.eventStreamHead(&stream_head));
        }

        var out_ids: std.ArrayList(u32) = .empty;
        defer out_ids.deinit(self.a);
        const cb: ?*const fn (?*anyopaque, u32) void = if (stream) SseCtx.emit else null;

        var stats = spec_mod.SpecStats{};
        var cached_tokens: usize = 0;
        var hit_stop_seq = false;

        // Use direct decoding for opt-in loop guard, images, stops, penalties, or recurrent models.
        const loop_mode = loop_guard.mode();
        const use_direct_loop = self.qwen4 == null and (loop_mode != .off or has_images or (self.model.?.c.arch == .nemotron_h) or (self.model.?.c.arch == .ergo) or has_penalties or (stop_matcher.count > 0) or
            (sampling.temperature > 1e-6 and self.cross_dec == null));

        if (self.qwen4) |q| {
            var at_stop: Qwen4Stop(Tokenizer, SseCtx) = .{ .a = self.a, .tok = self.tok, .stops = stop_matcher, .sse = if (stream) &sse_ctx else null };
            defer at_stop.text.deinit(self.a);
            var sink: qwen4.Sink = .{ .a = self.a, .out = &out_ids, .emit = cb, .ctx = &sse_ctx };
            if (stop_matcher.count > 0) sink.stop = @TypeOf(at_stop).reached;
            sink.stop_ctx = &at_stop;
            stats = try q.generate(q.ctx, prompt_ids, max_tokens_clamped, &sink);
            cached_tokens = stats.cached_tokens;
            hit_stop_seq = at_stop.hit;
            // The backend does not count the id its sink refused, which the direct loop counts as generated.
            if (hit_stop_seq) stats.tokens_generated = out_ids.items.len;
        } else if (!use_direct_loop and sampling.temperature <= 1e-6) {
            if (self.dflash_dec) |dd| {
                if (self.prefix_cache) |*pc| pc.invalidate();
                stats = try dd.generate(prompt_ids, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
            } else if (self.cross_dec) |cd| {
                if (self.prefix_cache) |*pc| pc.invalidate();
                stats = try cd.generate(prompt_ids, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
            } else if (self.prefix_cache) |*pc| {
                const pr = try pc.prefillCached(prompt_ids, 128, false);
                cached_tokens = pr.cached_tokens;
                stats = try self.copy_dec.generateFromPrefilled(self.model.?, prompt_ids, pr.next_tok, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
                try pc.commitGenerated(out_ids.items, 0);
            } else {
                try self.model.?.resetChecked();
                stats = try self.copy_dec.generate(self.model.?, prompt_ids, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
            }
        } else if (!use_direct_loop and self.cross_dec != null) {
            if (self.prefix_cache) |*pc| pc.invalidate();
            stats = try self.cross_dec.?.generateSampled(prompt_ids, max_tokens_clamped, true, sampling, &out_ids, self.a, cb, &sse_ctx);
        } else {
            // Direct prefill + token loop supporting penalties, stop sequences, sampling, Nemotron-H, and prefix cache!
            var rng = samp_mod.Rng.init(sampling.seed);
            const need_logits = (sampling.temperature > 1e-6) or has_penalties;
            var counts = std.AutoHashMap(u32, u32).init(self.a);
            defer counts.deinit();
            if (has_penalties) {
                for (prompt_ids) |pid| {
                    const gop = try counts.getOrPut(pid);
                    gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
                }
            }

            var next_tok: u32 = 0;
            if (has_images) {
                if (self.prefix_cache) |*pc| pc.invalidate();
                try self.model.?.resetChecked();
                next_tok = try self.model.?.prefillWithEmbeddings(prompt_ids, all_vis_embs.items, self.vision.?.c.image_token_id, 128);
            } else if (self.prefix_cache) |*pc| {
                const pr = try pc.prefillCached(prompt_ids, 128, need_logits);
                cached_tokens = pr.cached_tokens;
                next_tok = pr.next_tok;
            } else {
                try self.model.?.resetChecked();
                next_tok = try self.model.?.prefill(prompt_ids, if (self.model.?.c.arch == .nemotron_h or self.model.?.c.arch == .ergo) 64 else 128);
            }
            if (need_logits) {
                next_tok = try self.model.?.sampleRowWithPenalties(0, sampling, &rng, if (has_penalties) &counts else null);
            }

            const think_open_a = self.tok.specialId("<think>");
            const think_close_a = self.tok.specialId("</think>");
            const think_open_b = self.tok.specialId("[THINK]");
            const think_close_b = self.tok.specialId("[/THINK]");
            var in_think = enable_thinking;
            var running_text: std.ArrayList(u8) = .empty;
            defer running_text.deinit(self.a);
            const td0 = nowMs();
            while (stats.tokens_generated < max_tokens_clamped) {
                if (self.model.?.c.isEos(next_tok)) break;
                if ((think_open_a != null and next_tok == think_open_a.?) or (think_open_b != null and next_tok == think_open_b.?)) in_think = true;
                if ((think_close_a != null and next_tok == think_close_a.?) or (think_close_b != null and next_tok == think_close_b.?)) in_think = false;
                if (has_penalties) {
                    const gop = try counts.getOrPut(next_tok);
                    gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
                }
                try out_ids.append(self.a, next_tok);
                if (cb) |f| f(&sse_ctx, next_tok);
                stats.tokens_generated += 1;
                stats.rounds += 1;
                if (sse_ctx.hit_stop) {
                    hit_stop_seq = true;
                    break;
                }
                if (!stream and stop_matcher.count > 0) {
                    const old_len = running_text.items.len;
                    try running_text.appendSlice(self.a, self.tok.decodeToken(next_tok));
                    if (stop_matcher.endsAfter(running_text.items, old_len)) {
                        hit_stop_seq = true;
                        break;
                    }
                }
                if (loop_guard.shouldStop(out_ids.items, in_think, loop_mode)) {
                    hit_stop_seq = true;
                    break;
                }
                if (stats.tokens_generated >= max_tokens_clamped) break;
                if (need_logits) {
                    _ = try self.model.?.stepWithLogits(next_tok);
                    next_tok = try self.model.?.sampleRowWithPenalties(0, sampling, &rng, if (has_penalties) &counts else null);
                } else {
                    next_tok = try self.model.?.step(next_tok);
                }
            }
            stats.decode_ms = nowMs() - td0;
            if (!has_images) {
                if (self.prefix_cache) |*pc| try pc.commitGenerated(out_ids.items, 0);
            }
        }

        const finish_reason: []const u8 = if (hit_stop_seq or stats.tokens_generated < max_tokens_clamped) "stop" else "length";

        if (stream) {
            sse_ctx.flushRemainder();
            const obj_kind = if (is_chat) "chat.completion.chunk" else "text_completion";
            if (include_usage) {
                const done_chunk = try std.fmt.allocPrint(self.a, "data: {{\"id\":\"mlx_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"tok_per_sec\":{d:.1}}}}}\n\ndata: [DONE]\n\n", .{
                    obj_kind,
                    finish_reason,
                    prompt_ids.len,
                    stats.tokens_generated,
                    prompt_ids.len + stats.tokens_generated,
                    cached_tokens,
                    stats.tokPerSec(),
                });
                defer self.a.free(done_chunk);
                _ = writeAll(fd, done_chunk);
            } else {
                const done_chunk = try std.fmt.allocPrint(self.a, "data: {{\"id\":\"mlx_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}]}}\n\ndata: [DONE]\n\n", .{
                    obj_kind, finish_reason,
                });
                defer self.a.free(done_chunk);
                _ = writeAll(fd, done_chunk);
            }
            return;
        }

        // Assemble full response text (and trim at first stop sequence if triggered)
        var text_buf: std.ArrayList(u8) = .empty;
        defer text_buf.deinit(self.a);
        for (out_ids.items) |tid| try text_buf.appendSlice(self.a, self.tok.decodeToken(tid));
        var final_text: []const u8 = text_buf.items;
        if (stop_matcher.count > 0) {
            if (stop_matcher.findEarliest(final_text)) |pos| final_text = final_text[0..pos];
        }
        // A reply cut inside a character ends in U+FFFD, as the streamed reply's final flush does.
        const whole = wholeUtf8Len(final_text);
        if (whole < final_text.len) {
            text_buf.shrinkRetainingCapacity(whole);
            try text_buf.appendSlice(self.a, "\xEF\xBF\xBD");
            final_text = text_buf.items;
        }
        var rewritten_tool_buf: ?[]const u8 = null;
        defer if (rewritten_tool_buf) |rb| self.a.free(rb);
        const is_nc = if (self.model) |m| m.c.arch == .nemochonk else false;
        const rw = try rewriteNonStreamChat(self.a, is_chat, self.tok.chat_style, is_nc, final_text);
        if (rw.ptr != final_text.ptr) {
            rewritten_tool_buf = rw;
            final_text = rw;
        }

        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(self.a);
        if (is_chat) {
            try json_buf.appendSlice(self.a, "{\"id\":\"mlx_tf\",\"object\":\"chat.completion\",\"model\":\"");
            try appendJsonEscaped(self.a, &json_buf, self.model_name);
            try json_buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"");
            try appendJsonEscaped(self.a, &json_buf, final_text);
            try json_buf.appendSlice(self.a, "\"},\"finish_reason\":\"");
            try json_buf.appendSlice(self.a, finish_reason);
            try json_buf.appendSlice(self.a, "\"}]");
        } else {
            try json_buf.appendSlice(self.a, "{\"id\":\"mlx_tf\",\"object\":\"text_completion\",\"model\":\"");
            try appendJsonEscaped(self.a, &json_buf, self.model_name);
            try json_buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"text\":\"");
            try appendJsonEscaped(self.a, &json_buf, final_text);
            try json_buf.appendSlice(self.a, "\",\"finish_reason\":\"");
            try json_buf.appendSlice(self.a, finish_reason);
            try json_buf.appendSlice(self.a, "\"}]");
        }
        const usage = try std.fmt.allocPrint(self.a, ",\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"tok_per_sec\":{d:.1},\"tok_per_round\":{d:.2}}}}}", .{
            prompt_ids.len, stats.tokens_generated, prompt_ids.len + stats.tokens_generated, cached_tokens, stats.tokPerSec(), stats.avgTokensPerRound(),
        });
        defer self.a.free(usage);
        try json_buf.appendSlice(self.a, usage);
        sendJson(fd, 200, json_buf.items);
    }
};

/// A Qwen4 reply's stop check: the stream's match when streaming, else its decoded text's, as in the direct loop.
fn Qwen4Stop(comptime Tok: type, comptime Stream: type) type {
    return struct {
        a: std.mem.Allocator,
        tok: *Tok,
        stops: StopMatcher,
        sse: ?*Stream,
        text: std.ArrayList(u8) = .empty,
        hit: bool = false,

        fn reached(raw: ?*anyopaque, id: u32) anyerror!bool {
            const s: *@This() = @ptrCast(@alignCast(raw.?));
            if (s.sse) |sse| {
                s.hit = sse.hit_stop;
            } else {
                const old_len = s.text.items.len;
                try s.text.appendSlice(s.a, s.tok.decodeToken(id));
                s.hit = s.stops.endsAfter(s.text.items, old_len);
            }
            return s.hit;
        }
    };
}

const CutReply = struct {
    var bytes = [_][]u8{ @constCast("x"), @constCast("ok"), @constCast("\xE2\x82"), @constCast("\xAC") };
    extern "c" fn pipe(fds: *[2]c_int) c_int;
    extern "c" fn read(fd: c_int, buf: [*]u8, n: usize) isize;
    extern "c" fn close(fd: c_int) c_int;

    fn available(_: *anyopaque) bool {
        return true;
    }
    fn encode(_: *anyopaque, a: std.mem.Allocator, _: qwen4.Prompt) anyerror![]u32 {
        return a.dupe(u32, &.{0});
    }
    // Emits "ok", then the euro sign split over two tokens (E2 82 | AC); a refused id ends it uncounted.
    fn generate(_: *anyopaque, _: []const u32, max_tokens: usize, sink: *qwen4.Sink) anyerror!spec_mod.SpecStats {
        var n: usize = 0;
        for ([_]u32{ 1, 2, 3 }) |id| {
            if (n == max_tokens) break;
            if (!try sink.token(id)) break;
            n += 1;
        }
        return .{ .tokens_generated = n, .rounds = n };
    }

    /// The HTTP body a non-streamed text completion of `max_tokens` answers.
    fn reply(a: std.mem.Allocator, out: *std.ArrayList(u8), max_tokens: usize) !void {
        var tok: Tokenizer = .{ .a = a, .vocab_size = bytes.len, .id_to_bytes = &bytes };
        var dummy: u8 = 0;
        var srv = try ServerEngine.initQwen4(a, .{ .ctx = &dummy, .device = "host", .context = 64, .available = available, .encode = encode, .generate = generate }, &tok, "m", false);
        defer srv.deinit();
        var fds: [2]c_int = undefined;
        try std.testing.expectEqual(@as(c_int, 0), pipe(&fds));
        defer _ = close(fds[0]);
        const body = try std.fmt.allocPrint(a, "{{\"prompt\":\"x\",\"max_tokens\":{d}}}", .{max_tokens});
        defer a.free(body);
        srv.handleCompletion(fds[1], body, false) catch |err| {
            _ = close(fds[1]);
            return err;
        };
        _ = close(fds[1]);
        var buf: [4096]u8 = undefined;
        while (true) {
            const n = read(fds[0], &buf, buf.len);
            if (n <= 0) break;
            try out.appendSlice(a, buf[0..@intCast(n)]);
        }
        const sep = std.mem.indexOf(u8, out.items, "\r\n\r\n") orelse return error.NoBody;
        std.mem.copyForwards(u8, out.items, out.items[sep + 4 ..]);
        out.shrinkRetainingCapacity(out.items.len - sep - 4);
    }
};

test "completion: a reply cut inside a character by max_tokens is still valid UTF-8 JSON" {
    if (!@import("builtin").link_libc) return error.SkipZigTest;
    const a = std.testing.allocator;
    for ([_]usize{ 2, 3 }, [_][]const u8{ "ok\xEF\xBF\xBD", "ok\xE2\x82\xAC" }) |max_tokens, want| {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        try CutReply.reply(a, &out, max_tokens);
        try std.testing.expect(std.unicode.utf8ValidateSlice(out.items));
        const parsed = try std.json.parseFromSlice(std.json.Value, a, out.items, .{});
        defer parsed.deinit();
        const choice = parsed.value.object.get("choices").?.array.items[0].object;
        try std.testing.expectEqualStrings(want, choice.get("text").?.string);
        try std.testing.expectEqualStrings("length", choice.get("finish_reason").?.string);
    }
}

test "completion: a Qwen4 stop sequence ends the reply at the id that completes it, streamed or not" {
    const a = std.testing.allocator;
    const Tok = struct {
        fn decodeToken(_: *const @This(), id: u32) []const u8 {
            return CutReply.bytes[id];
        }
    };
    const Stream = struct {
        hit_stop: bool = false,
        fn emit(raw: ?*anyopaque, id: u32) void {
            const sse: *@This() = @ptrCast(@alignCast(raw.?));
            if (id == 2) sse.hit_stop = true;
        }
    };
    const Stop = Qwen4Stop(Tok, Stream);
    var tok: Tok = .{};
    var dummy: u8 = 0;
    for ([_][]const u8{ "ok", "\u{20ac}", "" }, [_]usize{ 0, 2, 3 }) |stop, counted| {
        var stops: StopMatcher = .{};
        stops.stops[0] = stop;
        stops.count = @intFromBool(stop.len > 0);
        stops.max_len = stop.len;
        var at_stop: Stop = .{ .a = a, .tok = &tok, .stops = stops, .sse = null };
        defer at_stop.text.deinit(a);
        var out: std.ArrayList(u32) = .empty;
        defer out.deinit(a);
        var sink: qwen4.Sink = .{ .a = a, .out = &out, .emit = null, .ctx = null, .stop = Stop.reached, .stop_ctx = &at_stop };
        const stats = try CutReply.generate(&dummy, &.{}, 3, &sink);
        try std.testing.expectEqual(counted, stats.tokens_generated);
        try std.testing.expectEqualSlices(u32, (&[_]u32{ 1, 2, 3 })[0..@min(counted + 1, 3)], out.items);
        try std.testing.expectEqual(stop.len > 0, at_stop.hit);
    }
    var sse: Stream = .{};
    var at_stop: Stop = .{ .a = a, .tok = &tok, .stops = .{}, .sse = &sse };
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    var sink: qwen4.Sink = .{ .a = a, .out = &out, .emit = Stream.emit, .ctx = &sse, .stop = Stop.reached, .stop_ctx = &at_stop };
    const stats = try CutReply.generate(&dummy, &.{}, 3, &sink);
    try std.testing.expectEqual(@as(usize, 1), stats.tokens_generated);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, out.items);
    try std.testing.expect(at_stop.hit);
}
