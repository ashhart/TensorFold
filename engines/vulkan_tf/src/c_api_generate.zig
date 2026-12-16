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

    const Bridge = struct {
        tok: *Tokenizer,
        cb: VkTfTokenCb,
        ud: ?*anyopaque,

        fn onTok(raw: ?*anyopaque, tok_id: u32) bool {
            const b: *@This() = @ptrCast(@alignCast(raw.?));
            if (b.cb) |f| {
                const piece = b.tok.decodeToken(tok_id);
                return f(b.ud, tok_id, piece.ptr, piece.len) != 0;
            }
            return true;
        }
    };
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
            const st = m.generateFromFirstToken(
                prompt_ids,
                pf.next_tok,
                @intCast(pf.cached_tokens),
                pf.prefill_ms + pf.restore_ms,
                gen_opts,
                zig_cb,
                &bridge,
                &gen_toks,
            ) catch return -4;
            if (m.pos > prompt_ids.len and gen_toks.items.len > 0) {
                const fed = @min(gen_toks.items.len, @as(usize, m.pos) - prompt_ids.len);
                const last_next = if (fed < gen_toks.items.len) gen_toks.items[fed] else 0;
                pc.commitGenerated(gen_toks.items[0..fed], last_next) catch {};
            }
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
