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

pub fn vktf_generate_with_images(
    eng: ?*VkTfEngine,
    prompt_ptr: [*]const u8,
    prompt_len: usize,
    image_paths: ?[*]const [*:0]const u8,
    num_images: u32,
    opts_ptr: ?*const VkTfGenOptions,
    cb: VkTfTokenCb,
    user_data: ?*anyopaque,
    out_stats: ?*VkTfStats,
) callconv(.c) i32 {
    if (num_images == 0 or image_paths == null) {
        return owner.vktf_generate(eng, prompt_ptr, prompt_len, opts_ptr, cb, user_data, out_stats);
    }
    const e = eng orelse return -1;
    const vis = if (e.vision) |*v| v else return -10;
    const m = switch (e.backend) {
        .standard => |sm| sm,
        .inkling2 => return -10,
    };
    const opts = if (opts_ptr) |p| p.* else VkTfGenOptions{};
    const raw_prompt = prompt_ptr[0..prompt_len];

    var all_embs: std.ArrayList(f32) = .empty;
    defer all_embs.deinit(e.a);
    var img_counts: std.ArrayList(u32) = .empty;
    defer img_counts.deinit(e.a);

    const paths = image_paths.?[0..num_images];
    for (paths) |p_cstr| {
        const src = std.mem.span(p_cstr);
        var enc = vis.encodeImage(e.a, src) catch return -7;
        defer enc.deinit(e.a);
        all_embs.appendSlice(e.a, enc.embs) catch return -2;
        img_counts.append(e.a, enc.num_tokens) catch return -2;
    }

    const prompt_ids = vision_mod.buildMultimodalPrompt(
        e.a,
        &e.tok,
        vis.c,
        raw_prompt,
        img_counts.items,
        opts.use_chat_template != 0,
        opts.enable_thinking != 0,
    ) catch return -3;
    defer e.a.free(prompt_ids);

    if (prompt_ids.len == 0) return -5;
    if (prompt_ids.len >= m.max_context) return -6;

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

    m.reset() catch return -4;
    const tp0 = os.nowMs();
    const first_tok = m.prefillWithEmbeddings(prompt_ids, all_embs.items, vis.c.image_token_id) catch return -4;
    const pp_ms = os.nowMs() - tp0;

    const stats = m.generateFromFirstToken(prompt_ids, first_tok, 0, pp_ms, .{
        .max_tokens = opts.max_tokens,
        .sampling = sp,
        .stop_on_eos = (opts.stop_on_eos != 0),
    }, zig_cb, &bridge, null) catch return -4;

    fillStats(out_stats, stats);
    return 0;
}
