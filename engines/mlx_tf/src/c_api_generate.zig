//! The C API generate entries: text, and text with images.
const c_api = @import("c_api.zig");
const samp_mod = @import("sampler.zig");
const spec_mod = @import("speculate.zig");
const std = @import("std");
const vision_mod = @import("vision.zig");
const MlxTfEngine = c_api.MlxTfEngine;
const MlxTfGenOptions = c_api.MlxTfGenOptions;
const MlxTfStats = c_api.MlxTfStats;
const MlxTfTokenCb = c_api.MlxTfTokenCb;
const Tokenizer = c_api.Tokenizer;
const nowMs = c_api.nowMs;

pub export fn mlxtf_generate_with_images(
    eng: ?*MlxTfEngine,
    prompt_ptr: ?[*]const u8,
    prompt_len: usize,
    image_paths: ?[*]const ?[*:0]const u8,
    num_images: u32,
    opts_ptr: ?*const MlxTfGenOptions,
    cb: MlxTfTokenCb,
    user_data: ?*anyopaque,
    out_stats: ?*MlxTfStats,
) callconv(.c) i32 {
    if (num_images == 0 or image_paths == null) {
        return mlxtf_generate(eng, prompt_ptr, prompt_len, opts_ptr, cb, user_data, out_stats);
    }
    const e = eng orelse return -1;
    const ve = if (e.vision) |*v| v else return -10;
    const opts = if (opts_ptr) |p| p.* else MlxTfGenOptions{};
    const raw_prompt: []const u8 = if (prompt_len == 0) "" else (prompt_ptr orelse return -5)[0..prompt_len];
    const t_all0 = nowMs();

    var vis_embs: std.ArrayList(u16) = .empty;
    defer vis_embs.deinit(e.a);
    var img_counts: std.ArrayList(u32) = .empty;
    defer img_counts.deinit(e.a);

    const paths = image_paths.?[0..num_images];
    for (paths) |p_c| {
        const enc = ve.encodeImage(e.a, std.mem.span(p_c orelse return -11)) catch return -11;
        defer enc.deinit(e.a);
        vis_embs.appendSlice(e.a, enc.embs) catch return -12;
        img_counts.append(e.a, enc.num_tokens) catch return -12;
    }

    const prompt_ids = vision_mod.buildMultimodalPrompt(
        e.a,
        &e.tok,
        ve.c,
        raw_prompt,
        img_counts.items,
        opts.use_chat_template != 0,
        opts.enable_thinking != 0,
    ) catch return -3;
    defer e.a.free(prompt_ids);
    if (prompt_ids.len == 0) return -5;
    if (prompt_ids.len >= e.model.max_context) return -6;
    const max_toks: u32 = @intCast(@min(@as(usize, opts.max_tokens), @as(usize, e.model.max_context) - prompt_ids.len));

    const stop_eos = (opts.stop_on_eos != 0);
    const has_penalties = (opts.repetition_penalty != 1.0 and opts.repetition_penalty > 0.0) or
        opts.frequency_penalty != 0.0 or opts.presence_penalty != 0.0;
    const need_logits = (opts.temperature > 1e-6) or has_penalties;

    const sp = samp_mod.SamplingParams{
        .temperature = opts.temperature,
        .top_p = opts.top_p,
        .top_k = opts.top_k,
        .min_p = opts.min_p,
        .seed = opts.seed,
        .repetition_penalty = if (opts.repetition_penalty > 0.0) opts.repetition_penalty else 1.0,
        .frequency_penalty = opts.frequency_penalty,
        .presence_penalty = opts.presence_penalty,
    };
    var rng = samp_mod.Rng.init(opts.seed);
    var counts = std.AutoHashMap(u32, u32).init(e.a);
    defer counts.deinit();
    if (has_penalties) {
        for (prompt_ids) |pid| {
            const gop = counts.getOrPut(pid) catch return -4;
            gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
        }
    }

    if (!e.ctx.canReset()) return -4;
    e.model.reset();
    const tp0 = nowMs();
    var next_tok = e.model.prefillWithEmbeddings(prompt_ids, vis_embs.items, ve.c.image_token_id, 128) catch return -4;
    const prefill_ms = nowMs() - tp0;
    if (need_logits) {
        next_tok = e.model.sampleRowWithPenalties(0, sp, &rng, if (has_penalties) &counts else null) catch return -4;
    }

    var stats = spec_mod.SpecStats{};
    const td0 = nowMs();
    while (stats.tokens_generated < max_toks) {
        if (stop_eos and e.model.c.isEos(next_tok)) break;
        if (has_penalties) {
            const gop = counts.getOrPut(next_tok) catch return -4;
            gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
        }
        if (cb) |f| {
            const piece = e.tok.decodeToken(next_tok);
            if (f(user_data, next_tok, piece.ptr, piece.len) == 0) break;
        }
        stats.tokens_generated += 1;
        stats.rounds += 1;
        if (stats.tokens_generated >= max_toks) break;
        if (need_logits) {
            _ = e.model.stepWithLogits(next_tok) catch return -4;
            next_tok = e.model.sampleRowWithPenalties(0, sp, &rng, if (has_penalties) &counts else null) catch return -4;
        } else {
            next_tok = e.model.step(next_tok) catch return -4;
        }
    }
    stats.decode_ms = nowMs() - td0;

    if (out_stats) |os| {
        os.* = .{
            .prompt_tokens = @intCast(prompt_ids.len),
            .completion_tokens = @intCast(stats.tokens_generated),
            .rounds = @intCast(stats.rounds),
            .drafts_accepted = 0,
            .drafts_proposed = 0,
            .cached_tokens = 0,
            .prefill_ms = prefill_ms,
            .decode_ms = stats.decode_ms,
            .total_ms = nowMs() - t_all0,
            .tok_per_sec = stats.tokPerSec(),
        };
    }
    return 0;
}

pub export fn mlxtf_generate(
    eng: ?*MlxTfEngine,
    prompt_ptr: ?[*]const u8,
    prompt_len: usize,
    opts_ptr: ?*const MlxTfGenOptions,
    cb: MlxTfTokenCb,
    user_data: ?*anyopaque,
    out_stats: ?*MlxTfStats,
) callconv(.c) i32 {
    const e = eng orelse return -1;
    const opts = if (opts_ptr) |p| p.* else MlxTfGenOptions{};
    const raw_prompt: []const u8 = if (prompt_len == 0) "" else (prompt_ptr orelse return -5)[0..prompt_len];
    const t_all0 = nowMs();

    const prompt_text = if (opts.use_chat_template != 0)
        (e.tok.formatChat(e.a, raw_prompt, opts.enable_thinking != 0) catch return -2)
    else
        (e.a.dupe(u8, raw_prompt) catch return -2);
    defer e.a.free(prompt_text);

    const prompt_ids = e.tok.encode(e.a, prompt_text) catch return -3;
    defer e.a.free(prompt_ids);
    if (prompt_ids.len == 0) return -5;
    if (prompt_ids.len >= e.model.max_context) return -6;
    const max_toks: u32 = @intCast(@min(@as(usize, opts.max_tokens), @as(usize, e.model.max_context) - prompt_ids.len));

    const Bridge = struct {
        tok: *Tokenizer,
        cb: MlxTfTokenCb,
        ud: ?*anyopaque,
        fn onTok(raw: ?*anyopaque, tok_id: u32) void {
            const b: *@This() = @ptrCast(@alignCast(raw.?));
            if (b.cb) |f| {
                const piece = b.tok.decodeToken(tok_id);
                _ = f(b.ud, tok_id, piece.ptr, piece.len);
            }
        }
    };
    var bridge = Bridge{ .tok = &e.tok, .cb = cb, .ud = user_data };
    const zig_cb: ?*const fn (?*anyopaque, u32) void = if (cb != null) Bridge.onTok else null;

    var stats = spec_mod.SpecStats{};
    var prefill_ms: f64 = 0;
    const stop_eos = (opts.stop_on_eos != 0);
    const has_penalties = (opts.repetition_penalty != 1.0 and opts.repetition_penalty > 0.0) or
        opts.frequency_penalty != 0.0 or opts.presence_penalty != 0.0;

    if (!e.ctx.canReset()) return -4;
    if (opts.temperature <= 1e-6 and !has_penalties) {
        if (e.ergo_dspark_dec != null and max_toks > 1) {
            const tp0 = nowMs();
            stats = e.ergo_dspark_dec.?.generate(prompt_ids, max_toks, stop_eos, null, e.a, zig_cb, &bridge) catch return -4;
            prefill_ms = @max(0.0, (nowMs() - tp0) - stats.decode_ms);
        } else if (e.dflash_dec != null and max_toks > 1) {
            const tp0 = nowMs();
            stats = e.dflash_dec.?.generate(prompt_ids, max_toks, stop_eos, null, e.a, zig_cb, &bridge) catch return -4;
            prefill_ms = @max(0.0, (nowMs() - tp0) - stats.decode_ms);
        } else if (e.cross_dec != null and max_toks > 1) {
            const tp0 = nowMs();
            stats = e.cross_dec.?.generate(prompt_ids, max_toks, stop_eos, null, e.a, zig_cb, &bridge) catch return -4;
            prefill_ms = @max(0.0, (nowMs() - tp0) - stats.decode_ms);
        } else if (e.model.c.arch == .nemotron_h or e.model.c.arch == .ergo or prompt_ids.len < 96 or max_toks <= 1) {
            if (!e.ctx.canReset()) return -4;
            e.model.reset();
            const tp0 = nowMs();
            var next_tok = e.model.prefill(prompt_ids, 128) catch return -4;
            prefill_ms = nowMs() - tp0;
            const td0 = nowMs();
            while (stats.tokens_generated < max_toks) {
                if (stop_eos and e.model.c.isEos(next_tok)) break;
                if (cb) |f| {
                    const piece = e.tok.decodeToken(next_tok);
                    if (f(user_data, next_tok, piece.ptr, piece.len) == 0) break;
                }
                stats.tokens_generated += 1;
                stats.rounds += 1;
                if (stats.tokens_generated >= max_toks) break;
                next_tok = e.model.step(next_tok) catch return -4;
            }
            stats.decode_ms = nowMs() - td0;
        } else {
            if (!e.ctx.canReset()) return -4;
            e.model.reset();
            const tp0 = nowMs();
            stats = e.copy_dec.generate(&e.model, prompt_ids, max_toks, stop_eos, null, e.a, zig_cb, &bridge) catch return -4;
            prefill_ms = @max(0.0, (nowMs() - tp0) - stats.decode_ms);
        }
    } else {
        const sp = samp_mod.SamplingParams{
            .temperature = opts.temperature,
            .top_p = opts.top_p,
            .top_k = opts.top_k,
            .min_p = opts.min_p,
            .seed = opts.seed,
            .repetition_penalty = if (opts.repetition_penalty > 0.0) opts.repetition_penalty else 1.0,
            .frequency_penalty = opts.frequency_penalty,
            .presence_penalty = opts.presence_penalty,
        };
        if (e.ergo_dspark_dec != null and !has_penalties and opts.temperature > 1e-6 and max_toks > 1) {
            const tp0 = nowMs();
            stats = e.ergo_dspark_dec.?.generateSampled(prompt_ids, max_toks, stop_eos, sp, null, e.a, zig_cb, &bridge) catch return -4;
            prefill_ms = @max(0.0, (nowMs() - tp0) - stats.decode_ms);
        } else if (e.cross_dec != null and !has_penalties and opts.temperature > 1e-6 and max_toks > 1) {
            const tp0 = nowMs();
            stats = e.cross_dec.?.generateSampled(prompt_ids, max_toks, stop_eos, sp, null, e.a, zig_cb, &bridge) catch return -4;
            prefill_ms = @max(0.0, (nowMs() - tp0) - stats.decode_ms);
        } else {
            var rng = samp_mod.Rng.init(opts.seed);
            var counts = std.AutoHashMap(u32, u32).init(e.a);
            defer counts.deinit();
            if (has_penalties) {
                for (prompt_ids) |pid| {
                    const gop = counts.getOrPut(pid) catch return -4;
                    gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
                }
            }
            if (!e.ctx.canReset()) return -4;
            e.model.reset();
            const tp0 = nowMs();
            _ = e.model.prefill(prompt_ids, 128) catch return -4;
            prefill_ms = nowMs() - tp0;
            var tok_id = e.model.sampleRowWithPenalties(0, sp, &rng, if (has_penalties) &counts else null) catch return -4;
            const td0 = nowMs();
            while (stats.tokens_generated < max_toks) {
                if (stop_eos and e.model.c.isEos(tok_id)) break;
                if (has_penalties) {
                    const gop = counts.getOrPut(tok_id) catch return -4;
                    gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
                }
                if (cb) |f| {
                    const piece = e.tok.decodeToken(tok_id);
                    if (f(user_data, tok_id, piece.ptr, piece.len) == 0) break;
                }
                stats.tokens_generated += 1;
                stats.rounds += 1;
                if (stats.tokens_generated >= max_toks) break;
                _ = e.model.stepWithLogits(tok_id) catch return -4;
                tok_id = e.model.sampleRowWithPenalties(0, sp, &rng, if (has_penalties) &counts else null) catch return -4;
            }
            stats.decode_ms = nowMs() - td0;
        }
    }

    if (out_stats) |os| {
        os.* = .{
            .prompt_tokens = @intCast(prompt_ids.len),
            .completion_tokens = @intCast(stats.tokens_generated),
            .rounds = @intCast(stats.rounds),
            .drafts_accepted = @intCast(stats.drafts_accepted),
            .drafts_proposed = @intCast(stats.drafts_proposed),
            .cached_tokens = 0,
            .prefill_ms = prefill_ms,
            .decode_ms = stats.decode_ms,
            .total_ms = nowMs() - t_all0,
            .tok_per_sec = stats.tokPerSec(),
        };
    }
    return 0;
}
