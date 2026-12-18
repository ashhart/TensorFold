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

pub const max_images: u32 = 64;
pub const max_emb_bytes: usize = 512 * 1024 * 1024;

pub const CollectError = error{
    TooManyImages,
    InvalidImagePath,
    EncodeFailed,
    InvalidImageEmbedding,
    ContextLengthExceeded,
    EmbeddingBudgetExceeded,
    OutOfMemory,
};

pub const ImageBatch = struct {
    embs: std.ArrayList(f32) = .empty,
    counts: std.ArrayList(u32) = .empty,
    total_tokens: u64 = 0,
    total_emb_bytes: usize = 0,

    pub fn deinit(self: *ImageBatch, a: std.mem.Allocator) void {
        self.embs.deinit(a);
        self.counts.deinit(a);
    }
};

pub fn collectImages(
    a: std.mem.Allocator,
    encoder: anytype,
    paths: []const ?[*:0]const u8,
    max_context: u32,
    max_imgs: u32,
    max_bytes: usize,
) CollectError!ImageBatch {
    if (paths.len > max_imgs) return error.TooManyImages;
    if (max_context <= 1) return error.ContextLengthExceeded;

    var batch: ImageBatch = .{};
    errdefer batch.deinit(a);
    try batch.counts.ensureTotalCapacityPrecise(a, paths.len);

    for (paths) |p_opt| {
        const p_cstr = p_opt orelse return error.InvalidImagePath;
        const src = std.mem.span(p_cstr);
        if (src.len == 0) return error.InvalidImagePath;

        // An allocation failure inside the encoder is the caller's -2, as in prepareWave, not a bad image's -7.
        var enc = encoder.encodeImage(a, src) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else error.EncodeFailed;
        };
        defer enc.deinit(a);

        if (enc.num_tokens == 0 or enc.hidden_size == 0) return error.InvalidImageEmbedding;
        const expected_elems = std.math.mul(usize, @as(usize, enc.num_tokens), @as(usize, enc.hidden_size)) catch {
            return error.EmbeddingBudgetExceeded;
        };
        if (enc.embs.len != expected_elems) return error.InvalidImageEmbedding;

        const next_tokens = std.math.add(u64, batch.total_tokens, enc.num_tokens) catch {
            return error.ContextLengthExceeded;
        };
        if (next_tokens >= @as(u64, max_context)) return error.ContextLengthExceeded;

        const add_bytes = std.math.mul(usize, enc.embs.len, @sizeOf(f32)) catch {
            return error.EmbeddingBudgetExceeded;
        };
        const next_bytes = std.math.add(usize, batch.total_emb_bytes, add_bytes) catch {
            return error.EmbeddingBudgetExceeded;
        };
        if (next_bytes > max_bytes) return error.EmbeddingBudgetExceeded;

        const next_elems = std.math.add(usize, batch.embs.items.len, enc.embs.len) catch {
            return error.EmbeddingBudgetExceeded;
        };
        try batch.embs.ensureTotalCapacity(a, next_elems);
        batch.embs.appendSliceAssumeCapacity(enc.embs);
        batch.counts.appendAssumeCapacity(enc.num_tokens);
        batch.total_tokens = next_tokens;
        batch.total_emb_bytes = next_bytes;
    }
    return batch;
}

pub fn vktf_generate_with_images(
    eng: ?*VkTfEngine,
    prompt_ptr: ?[*]const u8,
    prompt_len: usize,
    image_paths: ?[*]const [*:0]const u8,
    num_images: u32,
    opts_ptr: ?*const VkTfGenOptions,
    cb: VkTfTokenCb,
    user_data: ?*anyopaque,
    out_stats: ?*VkTfStats,
) callconv(.c) i32 {
    if (num_images == 0) {
        if (prompt_len > 0 and prompt_ptr == null) return -5;
        return owner.vktf_generate(eng, prompt_ptr orelse "".ptr, prompt_len, opts_ptr, cb, user_data, out_stats);
    }
    const e = eng orelse return -1;
    const paths_ptr = image_paths orelse return -7;
    const vis = if (e.vision) |*v| v else return -10;
    const m = switch (e.backend) {
        .standard => |sm| sm,
        .inkling2 => return -10,
    };
    const raw_prompt: []const u8 = if (prompt_len == 0) "" else (prompt_ptr orelse return -5)[0..prompt_len];
    if (num_images > max_images) return -6;
    const opts = if (opts_ptr) |p| p.* else VkTfGenOptions{};
    const opt_paths: [*]const ?[*:0]const u8 = @ptrCast(paths_ptr);

    var batch = collectImages(e.a, vis, opt_paths[0..num_images], m.max_context, max_images, max_emb_bytes) catch |err| {
        return switch (err) {
            error.InvalidImagePath, error.EncodeFailed, error.InvalidImageEmbedding => -7,
            error.TooManyImages, error.ContextLengthExceeded => -6,
            error.EmbeddingBudgetExceeded, error.OutOfMemory => -2,
        };
    };
    defer batch.deinit(e.a);

    const prompt_ids = vision_mod.buildMultimodalPrompt(
        e.a,
        &e.tok,
        vis.c,
        raw_prompt,
        batch.counts.items,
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
        .repetition_penalty = if (std.math.isFinite(opts.repetition_penalty) and opts.repetition_penalty > 0.0)
            opts.repetition_penalty
        else
            1.0,
        .frequency_penalty = opts.frequency_penalty,
        .presence_penalty = opts.presence_penalty,
    };

    m.reset() catch return -4;
    const tp0 = os.nowMs();
    const first_tok = m.prefillWithEmbeddings(prompt_ids, batch.embs.items, vis.c.image_token_id) catch return -4;
    const pp_ms = os.nowMs() - tp0;

    const stats = m.generateFromFirstToken(prompt_ids, first_tok, 0, pp_ms, .{
        .max_tokens = opts.max_tokens,
        .sampling = sp,
        .stop_on_eos = (opts.stop_on_eos != 0),
    }, zig_cb, &bridge, null) catch return -4;

    fillStats(out_stats, stats);
    return 0;
}

test "c_api_images: the public export refuses null prompts and paths for empty and nonempty lengths" {
    const call = owner.vktf_generate_with_images;
    var fake_model: Model = undefined;
    fake_model.max_context = 128;
    var fake_eng: VkTfEngine = undefined;
    fake_eng.a = std.testing.allocator;
    fake_eng.vision = @as(vision_mod.VisionEncoder, undefined);
    fake_eng.backend = .{ .standard = &fake_model };
    const empty_paths = [_][*:0]const u8{""};
    const too_many = max_images + 1;

    try std.testing.expectEqual(@as(i32, -1), call(null, "hi", 2, null, 1, null, null, null, null));
    try std.testing.expectEqual(@as(i32, -1), call(null, null, 0, null, 0, null, null, null, null));
    try std.testing.expectEqual(@as(i32, -5), call(null, null, 4, null, 0, null, null, null, null));
    try std.testing.expectEqual(@as(i32, -7), call(&fake_eng, "hi", 2, null, 1, null, null, null, null));
    try std.testing.expectEqual(@as(i32, -7), call(&fake_eng, null, 0, null, 1, null, null, null, null));

    try std.testing.expectEqual(@as(i32, -5), call(&fake_eng, null, 4, &empty_paths, 1, null, null, null, null));
    try std.testing.expectEqual(@as(i32, -7), call(&fake_eng, null, 0, &empty_paths, 1, null, null, null, null));
    try std.testing.expectEqual(@as(i32, -6), call(&fake_eng, null, 0, &empty_paths, too_many, null, null, null, null));
    try std.testing.expectEqual(@as(i32, -6), call(&fake_eng, "hi", 2, &empty_paths, too_many, null, null, null, null));
    try std.testing.expectEqual(@as(i32, -7), call(&fake_eng, "hi", 2, &empty_paths, 1, null, null, null, null));

    fake_eng.vision = null;
    try std.testing.expectEqual(@as(i32, -10), call(&fake_eng, null, 0, &empty_paths, 1, null, null, null, null));
}

test "c_api_images: collectImages enforces image, context, byte, shape, and OOM bounds" {
    const FakeEnc = struct {
        calls: usize = 0,
        toks_per_img: u32 = 4,
        hidden: u32 = 3,
        corrupt_len: bool = false,
        fail_on_call: ?usize = null,

        fn encodeImage(self: *@This(), a: std.mem.Allocator, _: []const u8) !vision_mod.EncodedImage {
            const idx = self.calls;
            self.calls += 1;
            if (self.fail_on_call) |f| if (idx == f) return error.EncodeBoom;
            const n_elems: usize = @as(usize, self.toks_per_img) * @as(usize, self.hidden);
            const actual_elems = if (self.corrupt_len and n_elems > 0) n_elems - 1 else n_elems;
            const embs = try a.alloc(f32, actual_elems);
            for (embs, 0..) |*v, i| v.* = @floatFromInt(idx * 100 + i);
            return .{ .embs = embs, .num_tokens = self.toks_per_img, .hidden_size = self.hidden, .grid_h = 2, .grid_w = 2 };
        }
    };

    const a = std.testing.allocator;
    const p2 = [_]?[*:0]const u8{ "a.png", "b.png" };

    // Valid multi-image batch preserves exact embedding order and counts.
    var enc_ok = FakeEnc{};
    var batch = try collectImages(a, &enc_ok, &p2, 64, 4, 1024);
    defer batch.deinit(a);
    try std.testing.expectEqual(@as(usize, 2), enc_ok.calls);
    try std.testing.expectEqualSlices(u32, &.{ 4, 4 }, batch.counts.items);
    try std.testing.expectEqual(@as(u64, 8), batch.total_tokens);
    try std.testing.expectEqual(@as(usize, 24 * @sizeOf(f32)), batch.total_emb_bytes);
    try std.testing.expectEqual(@as(f32, 0.0), batch.embs.items[0]);
    try std.testing.expectEqual(@as(f32, 100.0), batch.embs.items[12]);

    // A null or empty path refuses before calling encodeImage.
    var enc_path = FakeEnc{};
    try std.testing.expectError(error.InvalidImagePath, collectImages(a, &enc_path, &.{null}, 64, 4, 1024));
    try std.testing.expectError(error.InvalidImagePath, collectImages(a, &enc_path, &.{""}, 64, 4, 1024));
    try std.testing.expectEqual(@as(usize, 0), enc_path.calls);

    // TooManyImages refuses before calling encodeImage.
    var enc_cap = FakeEnc{};
    try std.testing.expectError(error.TooManyImages, collectImages(a, &enc_cap, &p2, 64, 1, 1024));
    try std.testing.expectEqual(@as(usize, 0), enc_cap.calls);

    // Context budget refusal mid-batch releases prior embeddings cleanly.
    var enc_ctx = FakeEnc{ .toks_per_img = 5, .hidden = 2 };
    try std.testing.expectError(error.ContextLengthExceeded, collectImages(a, &enc_ctx, &p2, 10, 4, 4096));
    try std.testing.expectEqual(@as(usize, 2), enc_ctx.calls);

    // Byte budget refusal mid-batch releases prior embeddings cleanly.
    var enc_bytes = FakeEnc{ .toks_per_img = 4, .hidden = 4 };
    try std.testing.expectError(error.EmbeddingBudgetExceeded, collectImages(a, &enc_bytes, &p2, 64, 4, 20 * @sizeOf(f32)));

    // Malformed embedding length and mid-batch encode failure refuse cleanly.
    var enc_bad = FakeEnc{ .corrupt_len = true };
    try std.testing.expectError(error.InvalidImageEmbedding, collectImages(a, &enc_bad, &p2, 64, 4, 1024));
    var enc_zero = FakeEnc{ .toks_per_img = 0 };
    try std.testing.expectError(error.InvalidImageEmbedding, collectImages(a, &enc_zero, &p2, 64, 4, 1024));
    var enc_fail = FakeEnc{ .fail_on_call = 1 };
    try std.testing.expectError(error.EncodeFailed, collectImages(a, &enc_fail, &p2, 64, 4, 1024));

    // An allocation failure inside encodeImage reports OutOfMemory, not EncodeFailed.
    var enc_oom = FakeEnc{};
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 1 });
    try std.testing.expectError(error.OutOfMemory, collectImages(failing.allocator(), &enc_oom, &p2, 64, 4, 1024));
    try std.testing.expectEqual(@as(usize, 1), enc_oom.calls);

    // Every OOM point during multi-image collection cleans up with zero leaks.
    const oomRun = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var e = FakeEnc{ .toks_per_img = 4, .hidden = 3 };
            const paths = [_]?[*:0]const u8{ "a.png", "b.png", "c.png" };
            var b = try collectImages(alloc, &e, &paths, 64, 4, 4096);
            defer b.deinit(alloc);
        }
    }.run;
    try std.testing.checkAllAllocationFailures(a, oomRun, .{});
}
