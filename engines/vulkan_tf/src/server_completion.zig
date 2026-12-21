//! Single-request completion and chat handling for the Vulkan server.
const Inkling2SystemPrefixes = @import("server_inkling.zig").Inkling2SystemPrefixes;
const ServerEngine = @import("server.zig").ServerEngine;
const StopMatcher = @import("server_request.zig").StopMatcher;
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const appendJsonEscaped = @import("server_request.zig").appendJsonEscaped;
const day0_server = @import("day0_server.zig");
const findInkling2SharedPrefixBytes = @import("server_inkling.zig").findInkling2SharedPrefixBytes;
const findInkling2SystemPrefixEnd = @import("server_inkling.zig").findInkling2SystemPrefixEnd;
const formatInkling2ChatRequest = @import("server_request.zig").formatInkling2ChatRequest;
const getJsonBool = @import("server_request.zig").getJsonBool;
const getJsonF32 = @import("server_request.zig").getJsonF32;
const getJsonU32 = @import("server_request.zig").getJsonU32;
const getJsonUsize = @import("server_request.zig").getJsonUsize;
const image_mod = @import("image.zig");
const model_mod = @import("model.zig");
const net = @import("server_net.zig").net;
const origin = @import("server_origin.zig");
const nextAfterFed = @import("prefix_cache.zig").nextAfterFed;
const qwen4 = @import("server_qwen4.zig");
const os = @import("os.zig");
const runInkling2GenerateEx = @import("server_inkling.zig").runInkling2GenerateEx;
const samp_mod = @import("sampler.zig");
const sendError = @import("server_http.zig").sendError;
const sendFailure = @import("server_http.zig").sendFailure;
const sendJson = @import("server_http.zig").sendJson;
const loop_guard = @import("loop_guard.zig");
const std = @import("std");
const tool_mistral = @import("tool_mistral.zig");
const vision_mod = @import("vision.zig");

/// Joins a message's text parts into one string owned by `owned` and queues the parts' image sources.
fn flattenContentParts(
    a: std.mem.Allocator,
    parts: []const std.json.Value,
    image_sources: *std.ArrayList([]const u8),
    owned: *std.ArrayList([]u8),
) ![]const u8 {
    var txt_acc: std.ArrayList(u8) = .empty;
    defer txt_acc.deinit(a);
    for (parts) |part| {
        if (part != .object) continue;
        const po = part.object;
        if (po.get("image_url")) |iu| {
            if (iu == .string and iu.string.len > 0) {
                try image_sources.append(a, iu.string);
            } else if (iu == .object) {
                if (iu.object.get("url")) |uv| {
                    if (uv == .string and uv.string.len > 0) try image_sources.append(a, uv.string);
                }
            }
        } else if (po.get("image")) |imv| {
            if (imv == .string and imv.string.len > 0) try image_sources.append(a, imv.string);
        }
        if (po.get("text")) |tv| {
            if (tv == .string) try txt_acc.appendSlice(a, tv.string);
        }
    }
    try owned.ensureUnusedCapacity(a, 1);
    const text = try txt_acc.toOwnedSlice(a);
    owned.appendAssumeCapacity(text);
    return text;
}

pub const Methods = struct {
    pub fn handleCompletion(self: *ServerEngine, sock: net.Socket, body: []const u8, is_chat: bool) !void {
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
        const ultra = if (self.backend == .qwen4) self.backend.qwen4 else null;
        if (ultra) |backend| {
            if (qwen4.check(obj, self.model_name, is_chat)) |refusal| {
                sendError(sock, refusal.status, if (refusal.status == 404) "model_not_found" else "invalid_request_error", refusal.message);
                return;
            }
            if (!backend.available(backend.ctx)) {
                sendError(sock, 503, "engine_unavailable", "Qwen4 Ultra inference is unavailable");
                return;
            }
        }

        const max_tokens: usize = getJsonUsize(obj, "max_tokens", getJsonUsize(obj, "max_completion_tokens", 8192));
        const stream = getJsonBool(obj, "stream", false);
        var include_usage = true;
        if (obj.get("stream_options")) |so| {
            if (so == .object) include_usage = getJsonBool(so.object, "include_usage", true);
        }
        var enable_thinking = getJsonBool(obj, "enable_thinking", false);
        if (obj.get("chat_template_kwargs")) |ctk| {
            if (ctk == .object) enable_thinking = getJsonBool(ctk.object, "enable_thinking", enable_thinking);
        }

        const rep_pen = getJsonF32(obj, "repetition_penalty", 1.0);
        const def_samp: samp_mod.SamplingParams = if (self.backend == .day0)
            day0_server.defaultSamplingParams(self.backend.day0.cfg.modelTypeSlice())
        else
            .{};
        const sampling = samp_mod.SamplingParams{
            .temperature = getJsonF32(obj, "temperature", def_samp.temperature),
            .top_p = getJsonF32(obj, "top_p", def_samp.top_p),
            .top_k = getJsonU32(obj, "top_k", def_samp.top_k),
            .min_p = getJsonF32(obj, "min_p", 0.0),
            .seed = @intCast(getJsonUsize(obj, "seed", 42)),
            .repetition_penalty = if (rep_pen > 0.0) rep_pen else 1.0,
            .frequency_penalty = getJsonF32(obj, "frequency_penalty", 0.0),
            .presence_penalty = getJsonF32(obj, "presence_penalty", 0.0),
        };
        const stop_matcher = StopMatcher.parse(obj);

        var image_sources: std.ArrayList([]const u8) = .empty;
        defer image_sources.deinit(self.a);
        if (obj.get("images")) |iv| {
            if (iv == .array) {
                for (iv.array.items) |it| {
                    if (it == .string and it.string.len > 0) try image_sources.append(self.a, it.string);
                }
            }
        }

        var user_text_flat: std.ArrayList(u8) = .empty;
        defer user_text_flat.deinit(self.a);

        var plain_prompt_ids: ?[]u32 = null;
        defer if (plain_prompt_ids) |p| self.a.free(p);
        var shared_prefix_end: usize = 0;
        var tok_ms: f64 = 0.0;

        if (ultra) |backend| {
            const prompt: qwen4.Prompt = if (is_chat)
                .{ .chat = .{ .messages = obj.get("messages").?, .thinking = enable_thinking } }
            else blk: {
                const value = obj.get("prompt") orelse .null;
                if (value != .string) {
                    sendError(sock, 400, "invalid_request_error", "prompt must be a string");
                    return;
                }
                break :blk .{ .completion = value.string };
            };
            plain_prompt_ids = backend.encode(backend.ctx, self.a, prompt) catch |err| switch (err) {
                error.OutOfMemory => return err,
                error.MissingChatTemplate => {
                    sendError(sock, 400, "invalid_request_error", "Qwen4 Ultra chat requires a chat template");
                    return;
                },
                else => {
                    sendError(sock, 400, "invalid_request_error", "unable to encode the Qwen4 Ultra text request");
                    return;
                },
            };
        } else if (is_chat) {
            const msgs_val = obj.get("messages") orelse {
                sendError(sock, 400, "invalid_request_error", "missing messages");
                return;
            };
            if (msgs_val != .array) {
                sendError(sock, 400, "invalid_request_error", "messages must be an array");
                return;
            }
            var msgs = try self.a.alloc(Tokenizer.ChatMessage, msgs_val.array.items.len);
            defer self.a.free(msgs);
            var tmp_strs: std.ArrayList([]u8) = .empty;
            defer {
                for (tmp_strs.items) |s| self.a.free(s);
                tmp_strs.deinit(self.a);
            }
            for (msgs_val.array.items, 0..) |item, i| {
                if (item != .object) {
                    sendError(sock, 400, "invalid_request_error", "each message must be an object");
                    return;
                }
                const mo = item.object;
                const role_v = mo.get("role") orelse {
                    sendError(sock, 400, "invalid_request_error", "message missing role");
                    return;
                };
                if (role_v != .string) {
                    sendError(sock, 400, "invalid_request_error", "message role must be a string");
                    return;
                }
                const role = role_v.string;
                var content: []const u8 = "";
                if (mo.get("content")) |cv| {
                    if (cv == .string) {
                        content = cv.string;
                    } else if (cv == .array) {
                        content = try flattenContentParts(self.a, cv.array.items, &image_sources, &tmp_strs);
                    }
                }
                if (content.len > 0) {
                    if (user_text_flat.items.len > 0) try user_text_flat.append(self.a, '\n');
                    try user_text_flat.appendSlice(self.a, content);
                }
                var tool_call_id: []const u8 = "";
                if (mo.get("tool_call_id")) |tcv| {
                    if (tcv == .string) tool_call_id = tcv.string;
                }
                msgs[i] = .{ .role = role, .content = content, .tool_call_id = tool_call_id };
            }
            if (image_sources.items.len == 0) {
                const t_enc0 = os.nowMs();
                const rendered = if (self.tok.chat_style == .inkling2)
                    try formatInkling2ChatRequest(self.a, obj, msgs_val.array.items)
                else
                    try self.tok.formatChatStyleMessages(self.a, msgs, true, enable_thinking);
                defer self.a.free(rendered);
                plain_prompt_ids = try self.tok.encode(self.a, rendered);
                if (self.enable_prefix_cache and self.tok.chat_style == .inkling2) {
                    const shared_bytes = findInkling2SharedPrefixBytes(rendered);
                    if (shared_bytes > 0) {
                        const static_ids = try self.tok.encode(self.a, rendered[0..shared_bytes]);
                        defer self.a.free(static_ids);
                        // A BPE token can straddle the boundary in a coalesced message.
                        shared_prefix_end = std.mem.findDiff(u32, static_ids, plain_prompt_ids.?) orelse static_ids.len;
                    }
                }
                tok_ms = os.nowMs() - t_enc0;
            }
        } else {
            const p = obj.get("prompt") orelse {
                sendError(sock, 400, "invalid_request_error", "missing prompt");
                return;
            };
            if (p != .string) {
                sendError(sock, 400, "invalid_request_error", "prompt must be a string");
                return;
            }
            try user_text_flat.appendSlice(self.a, p.string);
            if (image_sources.items.len == 0) {
                plain_prompt_ids = try self.tok.encode(self.a, p.string);
            }
        }

        // Encode multimodal images when image_url entries are supplied.
        var vis_embs_all: std.ArrayList(f32) = .empty;
        defer vis_embs_all.deinit(self.a);
        var vis_prompt_ids: ?[]u32 = null;
        defer if (vis_prompt_ids) |vp| self.a.free(vp);
        var vis_img_tok_id: u32 = 0;

        if (!image_mod.allInline(image_sources.items)) {
            sendError(sock, 400, "invalid_request_error", "images must be data: URIs");
            return;
        }
        if (image_sources.items.len > 0) {
            const vis = self.vision orelse {
                sendError(sock, 400, "invalid_request_error", "model does not include a vision encoder");
                return;
            };
            var img_counts: std.ArrayList(u32) = .empty;
            defer img_counts.deinit(self.a);
            for (image_sources.items) |src| {
                var enc = vis.encodeImage(self.a, src) catch {
                    sendError(sock, 400, "invalid_request_error", "failed to decode or encode image");
                    return;
                };
                defer enc.deinit(self.a);
                try vis_embs_all.appendSlice(self.a, enc.embs);
                try img_counts.append(self.a, enc.num_tokens);
            }
            vis_prompt_ids = try vision_mod.buildMultimodalPrompt(
                self.a,
                self.tok,
                vis.c,
                user_text_flat.items,
                img_counts.items,
                is_chat,
                enable_thinking,
            );
            vis_img_tok_id = vis.c.image_token_id;
        }

        const prompt_ids: []const u32 = vis_prompt_ids orelse plain_prompt_ids.?;
        if (prompt_ids.len == 0) {
            sendError(sock, 400, "invalid_request_error", "empty prompt");
            return;
        }
        const max_ctx = self.maxContext();
        if (prompt_ids.len >= max_ctx) {
            const msg = try std.fmt.allocPrint(self.a, "prompt length ({d} tokens) exceeds max_context ({d})", .{ prompt_ids.len, max_ctx });
            defer self.a.free(msg);
            sendError(sock, 400, "invalid_request_error", msg);
            return;
        }
        const avail_tokens: usize = @as(usize, max_ctx) - prompt_ids.len;
        const max_tokens_clamped: u32 = @intCast(@min(max_tokens, avail_tokens));
        if (self.ctx) |ctx| ctx.requested_context = @intCast(prompt_ids.len);
        if (self.backend == .inkling2) {
            const ink2 = self.backend.inkling2;
            if (ink2.global_pages == null and prompt_ids.len > ink2.global_ring)
                try ink2.prepareGlobalKvCapacity(@intCast(prompt_ids.len));
        }

        const EmitCtx = @import("server_emit.zig").Emitter.Context();

        var emit_ctx = EmitCtx{
            .a = self.a,
            .sock = sock,
            .tok = self.tok,
            .model_name = self.model_name,
            .is_chat = is_chat,
            .is_inkling2 = is_chat and (self.tok.chat_style == .inkling2),
            .in_think = enable_thinking,
            .loop_mode = loop_guard.mode(),
            .stream = stream,
            .stops = stop_matcher,
        };
        defer emit_ctx.deinit();

        if (stream) {
            self.stream_started = true;
            var stream_head: [origin.head_max]u8 = undefined;
            _ = net.sendAll(sock, origin.eventStreamHead(&stream_head));
        }

        const has_penalties = (sampling.repetition_penalty != 1.0 and sampling.repetition_penalty > 0.0) or
            sampling.frequency_penalty != 0.0 or sampling.presence_penalty != 0.0;
        const is_greedy = (sampling.temperature <= 1e-6) and !has_penalties;

        var think = @import("think_budget.zig").ofRequest(self.a, obj, self.tok, self.backend == .inkling2, self.backend == .inkling2 and self.backend.inkling2.hasDSpark());
        const gen_opts = model_mod.GenOptions{
            .max_tokens = max_tokens_clamped,
            .sampling = sampling,
            .stop_on_eos = true,
            .think = if (think) |*b| b else null,
        };

        var stats: model_mod.GenStats = .{};
        switch (self.backend) {
            .qwen4 => |backend| stats = try backend.generate(backend.ctx, prompt_ids, max_tokens_clamped, EmitCtx.onTok, &emit_ctx),
            .day0 => |m| stats = try day0_server.runCompletion(m, prompt_ids, gen_opts, day0_server.ensurePrefixCache(self), EmitCtx.onTok, &emit_ctx),
            .standard => |m| {
                if (vis_embs_all.items.len > 0) {
                    try m.reset();
                    const tp0 = os.nowMs();
                    const first_tok = try m.prefillWithEmbeddings(prompt_ids, vis_embs_all.items, vis_img_tok_id);
                    const pp_ms = os.nowMs() - tp0;
                    stats = try m.generateFromFirstToken(prompt_ids, first_tok, 0, pp_ms, gen_opts, EmitCtx.onTok, &emit_ctx, null);
                } else if (self.drafter != null and is_greedy) {
                    const runner = (try self.ensureDFlashRunner()).?;
                    stats = try runner.generateModel(prompt_ids, max_tokens_clamped, true, EmitCtx.onTok, &emit_ctx);
                } else if (self.ensurePrefixCache()) |pc| {
                    const pf = try pc.prefillCached(prompt_ids, !is_greedy);
                    var gen_toks: std.ArrayList(u32) = .empty;
                    defer gen_toks.deinit(self.a);
                    stats = try m.generateFromFirstToken(
                        prompt_ids,
                        pf.next_tok,
                        @intCast(pf.cached_tokens),
                        pf.prefill_ms + pf.restore_ms,
                        gen_opts,
                        EmitCtx.onTok,
                        &emit_ctx,
                        &gen_toks,
                    );
                    if (m.pos > prompt_ids.len and gen_toks.items.len > 0) {
                        const fed = @min(gen_toks.items.len, @as(usize, m.pos) - prompt_ids.len);
                        const last_next = nextAfterFed(m.c.eos_ids[0..m.c.eos_count], gen_toks.items, fed, is_greedy);
                        pc.commitGenerated(gen_toks.items[0..fed], last_next) catch {};
                    }
                } else {
                    stats = try m.generate(prompt_ids, gen_opts, EmitCtx.onTok, &emit_ctx);
                }
            },
            .inkling2 => |ink2| {
                var prev_tokens = &self.ink2_prev_tokens;
                if (self.slots != null) {
                    const session_id: ?[]const u8 = blk: {
                        if (obj.get("session_id")) |v| {
                            if (v == .string) break :blk v.string;
                        }
                        break :blk null;
                    };
                    prev_tokens = self.activateSlot(prompt_ids, session_id) catch |err| switch (err) {
                        error.SlotsExhausted => {
                            sendFailure(sock, stream, 503, "engine_unavailable", "all context slots are bound to other sessions");
                            return;
                        },
                        else => return err,
                    };
                }
                const prefixes: Inkling2SystemPrefixes = .{
                    .shared = shared_prefix_end,
                    .full = findInkling2SystemPrefixEnd(self.tok, prompt_ids),
                };
                stats = try runInkling2GenerateEx(
                    self.a,
                    ink2,
                    prompt_ids,
                    gen_opts,
                    self.draft_depth,
                    self.enable_prefix_cache,
                    prev_tokens,
                    &self.ink2_snaps,
                    prefixes,
                    EmitCtx.onTok,
                    &emit_ctx,
                );
                var log_buf: [256]u8 = undefined;
                if (std.fmt.bufPrint(&log_buf, "[REQ] prompt={d} cached={d} new={d} gen={d} tok={d:.1}ms prefill={d:.1}ms decode={d:.1}ms tps={d:.1}\n", .{
                    stats.prompt_tokens,
                    stats.cached_tokens,
                    stats.prompt_tokens -| stats.cached_tokens,
                    stats.completion_tokens,
                    tok_ms,
                    stats.prefill_ms,
                    stats.decode_ms,
                    stats.tok_per_sec,
                })) |ls| {
                    os.writeStderr(ls);
                } else |_| {}
            },
        }

        emit_ctx.flushRemainder();
        const finish_reason: []const u8 = if (emit_ctx.tool_calls.items.len > 0)
            "tool_calls"
        else if (emit_ctx.hit_stop or stats.completion_tokens < max_tokens_clamped)
            "stop"
        else
            "length";

        if (stream) {
            const obj_kind = if (is_chat) "chat.completion.chunk" else "text_completion";
            if (include_usage) {
                const done_chunk = try std.fmt.allocPrint(self.a, "data: {{\"id\":\"vulkan_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"cached_tokens\":{d},\"tok_per_sec\":{d:.1}}}}}\n\ndata: [DONE]\n\n", .{
                    obj_kind, finish_reason, stats.prompt_tokens, stats.completion_tokens, stats.prompt_tokens + stats.completion_tokens, stats.cached_tokens, stats.tok_per_sec,
                });
                defer self.a.free(done_chunk);
                _ = net.sendAll(sock, done_chunk);
            } else {
                const done_chunk = try std.fmt.allocPrint(self.a, "data: {{\"id\":\"vulkan_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}]}}\n\ndata: [DONE]\n\n", .{
                    obj_kind, finish_reason,
                });
                defer self.a.free(done_chunk);
                _ = net.sendAll(sock, done_chunk);
            }
            return;
        }

        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(self.a);
        if (is_chat) {
            try json_buf.appendSlice(self.a, "{\"id\":\"vulkan_tf\",\"object\":\"chat.completion\",\"model\":\"");
            try appendJsonEscaped(self.a, &json_buf, self.model_name);
            try json_buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\"");
            if (emit_ctx.full_text.items.len == 0 and emit_ctx.tool_calls.items.len > 0) {
                try json_buf.appendSlice(self.a, ",\"content\":null");
            } else {
                var out_text: []const u8 = emit_ctx.full_text.items;
                var rw_buf: ?[]const u8 = null;
                defer if (rw_buf) |rb| self.a.free(rb);
                if (std.mem.indexOf(u8, out_text, "[TOOL_CALLS]") != null) {
                    const rw = try tool_mistral.rewrite(self.a, out_text);
                    if (rw.ptr != out_text.ptr) {
                        rw_buf = rw;
                        out_text = rw;
                    }
                }
                try json_buf.appendSlice(self.a, ",\"content\":\"");
                try appendJsonEscaped(self.a, &json_buf, out_text);
                try json_buf.append(self.a, '"');
            }
            if (emit_ctx.full_reasoning.items.len > 0) {
                try json_buf.appendSlice(self.a, ",\"reasoning_content\":\"");
                try appendJsonEscaped(self.a, &json_buf, emit_ctx.full_reasoning.items);
                try json_buf.append(self.a, '"');
            }
            if (emit_ctx.tool_calls.items.len > 0) {
                try json_buf.appendSlice(self.a, ",\"tool_calls\":[");
                for (emit_ctx.tool_calls.items, 0..) |tc, ti| {
                    if (ti > 0) try json_buf.append(self.a, ',');
                    try json_buf.appendSlice(self.a, "{\"id\":\"");
                    try appendJsonEscaped(self.a, &json_buf, tc.id);
                    try json_buf.appendSlice(self.a, "\",\"type\":\"function\",\"function\":{\"name\":\"");
                    try appendJsonEscaped(self.a, &json_buf, tc.name);
                    try json_buf.appendSlice(self.a, "\",\"arguments\":\"");
                    try appendJsonEscaped(self.a, &json_buf, tc.args_json);
                    try json_buf.appendSlice(self.a, "\"}}");
                }
                try json_buf.append(self.a, ']');
            }
            try json_buf.appendSlice(self.a, "},\"finish_reason\":\"");
            try json_buf.appendSlice(self.a, finish_reason);
            try json_buf.appendSlice(self.a, "\"}]");
        } else {
            try json_buf.appendSlice(self.a, "{\"id\":\"vulkan_tf\",\"object\":\"text_completion\",\"model\":\"");
            try appendJsonEscaped(self.a, &json_buf, self.model_name);
            try json_buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"text\":\"");
            try appendJsonEscaped(self.a, &json_buf, emit_ctx.full_text.items);
            try json_buf.appendSlice(self.a, "\",\"finish_reason\":\"");
            try json_buf.appendSlice(self.a, finish_reason);
            try json_buf.appendSlice(self.a, "\"}]");
        }
        const usage = try std.fmt.allocPrint(self.a, ",\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"cached_tokens\":{d},\"rounds\":{d},\"drafts_accepted\":{d},\"drafts_proposed\":{d},\"prefill_ms\":{d:.2},\"decode_ms\":{d:.2},\"tok_per_sec\":{d:.1}}}}}", .{
            stats.prompt_tokens,
            stats.completion_tokens,
            stats.prompt_tokens + stats.completion_tokens,
            stats.cached_tokens,
            stats.rounds,
            stats.drafts_accepted,
            stats.drafts_proposed,
            stats.prefill_ms,
            stats.decode_ms,
            stats.tok_per_sec,
        });
        defer self.a.free(usage);
        try json_buf.appendSlice(self.a, usage);
        sendJson(sock, 200, json_buf.items);
    }
};

fn flattenUnderFailures(a: std.mem.Allocator, parts: []const std.json.Value) !void {
    var images: std.ArrayList([]const u8) = .empty;
    defer images.deinit(a);
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |s| a.free(s);
        owned.deinit(a);
    }
    const text = try flattenContentParts(a, parts, &images, &owned);
    try std.testing.expectEqualStrings("hi there", text);
    try std.testing.expectEqual(@as(usize, 1), owned.items.len);
    try std.testing.expectEqual(@as(usize, 2), images.items.len);
    try std.testing.expectEqualStrings("a.png", images.items[0]);
    try std.testing.expectEqualStrings("b.png", images.items[1]);
}

test "chat content parts hand their joined text to the request at every allocation failure" {
    const body =
        \\[{"type":"text","text":"hi"},{"image_url":{"url":"a.png"}},7,{"image":"b.png","text":" there"}]
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, body, .{});
    defer parsed.deinit();
    try flattenUnderFailures(std.testing.allocator, parsed.value.array.items);
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        flattenUnderFailures(failing.allocator(), parsed.value.array.items) catch |err| switch (err) {
            error.OutOfMemory => continue,
            else => return err,
        };
        if (!failing.has_induced_failure) break;
    }
    try std.testing.expect(fail_index > 3);
}
