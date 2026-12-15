//! A completion request (chat or text): parse, generate, and stream or return the reply.
const server = @import("server.zig");
const samp_mod = @import("sampler.zig");
const spec_mod = @import("speculate.zig");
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
const shape = @import("server_request_shape.zig");

pub const handleCompletion = Methods.handleCompletion;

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
            .min_p = getJsonF32(obj, "min_p", 0.0),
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
                            var txt_acc: std.ArrayList(u8) = .empty;
                            errdefer txt_acc.deinit(self.a);
                            for (cv.array.items) |part| {
                                if (part == .object) {
                                    if (part.object.get("text")) |tv| {
                                        if (tv == .string) try txt_acc.appendSlice(self.a, tv.string);
                                    }
                                }
                            }
                            const owned = try txt_acc.toOwnedSlice(self.a);
                            try tmp_strs.append(self.a, owned);
                            content = owned;
                        }
                    }
                    msgs[i] = .{ .role = role, .content = content };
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
                                var url_opt: ?[]const u8 = null;
                                if (po.get("image_url")) |iu| {
                                    if (iu == .object) {
                                        if (iu.object.get("url")) |uv| if (uv == .string) {
                                            url_opt = uv.string;
                                        };
                                    } else if (iu == .string) {
                                        url_opt = iu.string;
                                    }
                                } else if (po.get("image")) |iv| {
                                    if (iv == .string) url_opt = iv.string;
                                }
                                if (url_opt) |url| {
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

        const SseCtx = struct {
            a: std.mem.Allocator,
            fd: c_int,
            tok: *Tokenizer,
            model_name: []const u8,
            is_chat: bool,
            stops: StopMatcher,
            pending: std.ArrayList(u8) = .empty,
            hit_stop: bool = false,

            fn deinit(s: *@This()) void {
                s.pending.deinit(s.a);
            }

            fn writeDelta(s: *@This(), text: []const u8) void {
                if (text.len == 0) return;
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(s.a);
                if (s.is_chat) {
                    buf.appendSlice(s.a, "data: {\"id\":\"mlx_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, s.model_name) catch return;
                    buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, text) catch return;
                    buf.appendSlice(s.a, "\"},\"finish_reason\":null}]}\n\n") catch return;
                } else {
                    buf.appendSlice(s.a, "data: {\"id\":\"mlx_tf\",\"object\":\"text_completion\",\"model\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, s.model_name) catch return;
                    buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"text\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, text) catch return;
                    buf.appendSlice(s.a, "\",\"finish_reason\":null}]}\n\n") catch return;
                }
                if (!writeAll(s.fd, buf.items)) s.hit_stop = true;
            }

            fn emit(raw: ?*anyopaque, tok_id: u32) void {
                const s: *@This() = @ptrCast(@alignCast(raw.?));
                if (s.hit_stop) return;
                const piece = s.tok.decodeToken(tok_id);
                if (s.stops.count == 0) {
                    s.writeDelta(piece);
                    return;
                }
                s.pending.appendSlice(s.a, piece) catch return;
                if (s.stops.findEarliest(s.pending.items)) |pos| {
                    s.writeDelta(s.pending.items[0..pos]);
                    s.pending.clearRetainingCapacity();
                    s.hit_stop = true;
                    return;
                }
                const hold = s.stops.max_len - 1;
                if (s.pending.items.len > hold) {
                    const flush_n = s.pending.items.len - hold;
                    s.writeDelta(s.pending.items[0..flush_n]);
                    std.mem.copyForwards(u8, s.pending.items[0..hold], s.pending.items[flush_n..]);
                    s.pending.items.len = hold;
                }
            }

            fn flushRemainder(s: *@This()) void {
                if (!s.hit_stop and s.pending.items.len > 0) {
                    s.writeDelta(s.pending.items);
                    s.pending.clearRetainingCapacity();
                }
            }
        };

        var sse_ctx = SseCtx{ .a = self.a, .fd = fd, .tok = self.tok, .model_name = self.model_name, .is_chat = is_chat, .stops = stop_matcher };
        defer sse_ctx.deinit();
        if (stream) {
            _ = writeAll(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
        }

        var out_ids: std.ArrayList(u32) = .empty;
        defer out_ids.deinit(self.a);
        const cb: ?*const fn (?*anyopaque, u32) void = if (stream) SseCtx.emit else null;

        var stats = spec_mod.SpecStats{};
        var cached_tokens: usize = 0;
        var hit_stop_seq = false;

        // Use token-by-token loop whenever images, stop sequences, penalties, Nemotron-H, or sampling without cross-draft are active
        const use_direct_loop = self.qwen4 == null and (has_images or (self.model.?.c.arch == .nemotron_h) or (self.model.?.c.arch == .ergo) or has_penalties or (stop_matcher.count > 0) or
            (sampling.temperature > 1e-6 and self.cross_dec == null));

        if (self.qwen4) |q| {
            var sink: qwen4.Sink = .{ .a = self.a, .out = &out_ids, .emit = cb, .ctx = &sse_ctx };
            stats = try q.generate(q.ctx, prompt_ids, max_tokens_clamped, &sink);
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

            var running_text: std.ArrayList(u8) = .empty;
            defer running_text.deinit(self.a);
            const td0 = nowMs();
            while (stats.tokens_generated < max_tokens_clamped) {
                if (self.model.?.c.isEos(next_tok)) break;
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
                    try running_text.appendSlice(self.a, self.tok.decodeToken(next_tok));
                    if (stop_matcher.findEarliest(running_text.items) != null) {
                        hit_stop_seq = true;
                        break;
                    }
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
        var final_text = text_buf.items;
        if (stop_matcher.count > 0) {
            if (stop_matcher.findEarliest(final_text)) |pos| final_text = final_text[0..pos];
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
