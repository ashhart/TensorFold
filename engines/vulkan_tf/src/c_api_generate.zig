// C ABI implementation exported by libvulkantf / vulkantf.dll matching include/vulkan_tf.h.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
const os = @import("os.zig");
const model_mod = @import("model.zig");
const tok_mod = @import("tokenizer.zig");
const samp_mod = @import("sampler.zig");
const srv_mod = @import("server.zig");
const pcache_mod = @import("prefix_cache.zig");
const drafter_mod = @import("drafter.zig");
const batch_mod = @import("batch.zig");
const vision_mod = @import("vision.zig");
const conv_mod = @import("convert.zig");
const tfq3_conv = @import("tfq3_convert.zig");
const gguf = @import("gguf.zig");
const inkling2 = @import("inkling2.zig");
const cfg_mod = @import("config.zig");

const Model = model_mod.Model;
const Tokenizer = tok_mod.Tokenizer;

const owner = @import("c_api.zig");
const VkTfEngine = owner.VkTfEngine;
const VkTfGenOptions = owner.VkTfGenOptions;
const VkTfStats = owner.VkTfStats;
const VkTfTokenCb = owner.VkTfTokenCb;
const VkTfWaveTokenCb = owner.VkTfWaveTokenCb;
const cSliceOpt = owner.cSliceOpt;
const fillStats = owner.fillStats;

pub fn vktf_generate(
    eng: ?*VkTfEngine,
    prompt_ptr: [*]const u8,
    prompt_len: usize,
    opts_ptr: ?*const VkTfGenOptions,
    cb: VkTfTokenCb,
    user_data: ?*anyopaque,
    out_stats: ?*VkTfStats,
) callconv(.c) i32 {
    const e = eng orelse return -1;
    const opts = if (opts_ptr) |p| p.* else VkTfGenOptions{};
    const raw_prompt = prompt_ptr[0..prompt_len];

    const prompt_text = if (opts.use_chat_template != 0)
        (e.tok.formatChat(e.a, raw_prompt, opts.enable_thinking != 0) catch return -2)
    else
        (e.a.dupe(u8, raw_prompt) catch return -2);
    defer e.a.free(prompt_text);

    const prompt_ids = e.tok.encode(e.a, prompt_text) catch return -3;
    defer e.a.free(prompt_ids);
    if (prompt_ids.len == 0) return -5;
    if (prompt_ids.len >= e.maxContext()) return -6;

    var bridge = Bridge{ .tok = &e.tok, .cb = cb, .ud = user_data };
    const zig_cb: model_mod.TokenCallback = if (cb != null) Bridge.onTok else null;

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
    const has_penalties = (sp.repetition_penalty != 1.0 and sp.repetition_penalty > 0.0) or
        sp.frequency_penalty != 0.0 or sp.presence_penalty != 0.0;
    const is_greedy = (sp.temperature <= 1e-6) and !has_penalties;

    const gen_opts = model_mod.GenOptions{
        .max_tokens = opts.max_tokens,
        .sampling = sp,
        .stop_on_eos = (opts.stop_on_eos != 0),
    };

    const stats: model_mod.GenStats = switch (e.backend) {
        .standard => |m| if (e.dflash_runner != null and is_greedy) blk: {
            break :blk e.dflash_runner.?.generateModel(prompt_ids, opts.max_tokens, opts.stop_on_eos != 0, zig_cb, &bridge) catch return -4;
        } else if (e.prefix_cache != null) blk: {
            const pc = &e.prefix_cache.?;
            const pf = pc.prefillCached(prompt_ids, !is_greedy) catch return -4;
            var gen_toks: std.ArrayList(u32) = .empty;
            defer gen_toks.deinit(e.a);
            // The bridge stops on EOS itself, so the EOS that ends the run is kept as the cached next token.
            var cached_opts = gen_opts;
            cached_opts.stop_on_eos = false;
            if (gen_opts.stop_on_eos) bridge.eos = &m.c;
            const st = m.generateFromFirstToken(
                prompt_ids,
                pf.next_tok,
                @intCast(pf.cached_tokens),
                pf.prefill_ms + pf.restore_ms,
                cached_opts,
                Bridge.onTok,
                &bridge,
                &gen_toks,
            ) catch return -4;
            if (cacheCommit(prompt_ids.len, m.pos, gen_toks.items, is_greedy)) |cc| pc.commitGenerated(cc.fed, cc.next) catch {};
            break :blk st;
        } else blk: {
            break :blk m.generate(prompt_ids, gen_opts, zig_cb, &bridge) catch return -4;
        },
        .inkling2 => |ink2| srv_mod.runInkling2Generate(
            e.a,
            ink2,
            prompt_ids,
            gen_opts,
            e.dspark_draft_depth,
            false,
            null,
            zig_cb,
            &bridge,
        ) catch return -4,
    };

    fillStats(out_stats, stats);
    return 0;
}

const Bridge = struct {
    tok: *Tokenizer,
    cb: VkTfTokenCb,
    ud: ?*anyopaque,
    eos: ?*const cfg_mod.ModelConfig = null,

    fn onTok(raw: ?*anyopaque, tok_id: u32) bool {
        const b: *@This() = @ptrCast(@alignCast(raw.?));
        if (b.eos) |c| if (c.isEos(tok_id)) return false;
        if (b.cb) |f| {
            const piece = b.tok.decodeToken(tok_id);
            return f(b.ud, tok_id, piece.ptr, piece.len) != 0;
        }
        return true;
    }
};

pub const CacheCommit = struct { fed: []const u32, next: ?u32 };

// Fed generated tokens and the greedy token after them (none if sampled); null when every token was fed.
pub fn cacheCommit(prompt_len: usize, pos: u32, gen: []const u32, greedy: bool) ?CacheCommit {
    if (pos <= prompt_len or gen.len == 0) return null;
    const fed = @min(gen.len, @as(usize, pos) - prompt_len);
    if (fed == gen.len) return null;
    return .{ .fed = gen[0..fed], .next = if (greedy) gen[fed] else null };
}

test "c api generate: an EOS-stopped cached run keeps its EOS as the next token, never token 0" {
    var c: cfg_mod.ModelConfig = undefined;
    c.eos_count = 1;
    c.eos_ids[0] = 7;
    var b = Bridge{ .tok = undefined, .cb = null, .ud = null, .eos = &c };
    try std.testing.expect(Bridge.onTok(&b, 5));
    try std.testing.expect(!Bridge.onTok(&b, 7));
    b.eos = null;
    try std.testing.expect(Bridge.onTok(&b, 7));

    const gen = [_]u32{ 11, 12, 13, 7 };
    const cc = cacheCommit(4, 7, &gen, true).?;
    try std.testing.expectEqualSlices(u32, &.{ 11, 12, 13 }, cc.fed);
    try std.testing.expectEqual(@as(?u32, 7), cc.next);
    try std.testing.expectEqual(@as(?u32, 12), cacheCommit(4, 5, gen[0..2], true).?.next);
    try std.testing.expect(cacheCommit(4, 7, gen[0..3], true) == null);
    try std.testing.expect(cacheCommit(4, 4, &gen, true) == null);
    try std.testing.expect(cacheCommit(4, 5, gen[0..0], true) == null);
    const sampled = cacheCommit(4, 7, &gen, false).?;
    try std.testing.expectEqualSlices(u32, &.{ 11, 12, 13 }, sampled.fed);
    try std.testing.expectEqual(@as(?u32, null), sampled.next);
}
