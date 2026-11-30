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

pub const VkTfGenOptions = extern struct {
    max_tokens: u32 = 256,
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    min_p: f32 = 0.0,
    seed: u64 = 42,
    enable_thinking: u8 = 0,
    use_chat_template: u8 = 0,
    stop_on_eos: u8 = 1,
    _pad: u8 = 0,
    repetition_penalty: f32 = 1.0,
    frequency_penalty: f32 = 0.0,
    presence_penalty: f32 = 0.0,
    _reserved: u32 = 0,
};

pub const VkTfStats = extern struct {
    prompt_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    rounds: u32 = 0,
    drafts_accepted: u32 = 0,
    drafts_proposed: u32 = 0,
    cached_tokens: u32 = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    total_ms: f64 = 0.0,
    tok_per_sec: f64 = 0.0,
};

pub const VkTfTokenCb = ?*const fn (user_data: ?*anyopaque, token_id: u32, utf8: [*]const u8, utf8_len: usize) callconv(.c) u8;
pub const VkTfWaveTokenCb = ?*const fn (user_data: ?*anyopaque, stream_idx: u32, token_id: u32, utf8: [*]const u8, utf8_len: usize) callconv(.c) u8;

comptime {
    if (@sizeOf(VkTfGenOptions) != 56 or @offsetOf(VkTfGenOptions, "seed") != 24 or @offsetOf(VkTfGenOptions, "repetition_penalty") != 36) {
        @compileError("VkTfGenOptions ABI layout mismatch");
    }
    if (@sizeOf(VkTfStats) != 56 or @offsetOf(VkTfStats, "prefill_ms") != 24 or @offsetOf(VkTfStats, "tok_per_sec") != 48) {
        @compileError("VkTfStats ABI layout mismatch");
    }
}

pub const EngineBackend = union(enum) {
    standard: *Model,
    inkling2: *inkling2.Inkling2Model,
};

pub const VkTfEngine = struct {
    a: std.mem.Allocator,
    ctx: gpu.Context,
    tok: Tokenizer,
    backend: EngineBackend,
    dspark_draft_depth: u32 = 7,
    drafter: ?drafter_mod.DFlashDrafter = null,
    dflash_runner: ?drafter_mod.DFlashRunner = null,
    vision: ?vision_mod.VisionEncoder = null,
    prefix_cache: ?pcache_mod.HybridPrefixCache = null,
    wave_runner: ?batch_mod.WaveRunner = null,
    wave_unsupported: bool = false,
    device_cstr: [256]u8 = @splat(0),
    arch_cstr: [64]u8 = @splat(0),

    fn maxContext(self: *const VkTfEngine) u32 {
        return switch (self.backend) {
            .standard => |m| m.max_context,
            .inkling2 => |m| m.max_context,
        };
    }
};

pub fn resolveDsparkPath(a: std.mem.Allocator, path: []const u8) ![]u8 {
    if (path.len >= 12 and std.ascii.eqlIgnoreCase(path[path.len - 12 ..], ".safetensors")) {
        return a.dupe(u8, path);
    }
    return std.fs.path.join(a, &.{ path, "mtp.safetensors" });
}

fn cSliceOpt(ptr: ?[*:0]const u8) ?[]const u8 {
    const p = ptr orelse return null;
    const s = std.mem.span(p);
    return if (s.len == 0) null else s;
}

fn resolveTurnEndId(a: std.mem.Allocator, tok: *const Tokenizer) u32 {
    const s = tok.turnEndToken();
    if (s.len == 0) return 0;
    const ids = tok.encode(a, s) catch return 0;
    defer a.free(ids);
    return if (ids.len == 1) ids[0] else 0;
}

fn fillStats(out_stats: ?*VkTfStats, s: model_mod.GenStats) void {
    if (out_stats) |os_ptr| {
        os_ptr.* = .{
            .prompt_tokens = s.prompt_tokens,
            .completion_tokens = s.completion_tokens,
            .rounds = s.rounds,
            .drafts_accepted = s.drafts_accepted,
            .drafts_proposed = s.drafts_proposed,
            .cached_tokens = s.cached_tokens,
            .prefill_ms = s.prefill_ms,
            .decode_ms = s.decode_ms,
            .total_ms = s.total_ms,
            .tok_per_sec = s.tok_per_sec,
        };
    }
}

pub export fn vktf_version() callconv(.c) [*:0]const u8 {
    return "0.1.0";
}

pub export fn vktf_load(
    model_dir_c: [*:0]const u8,
    max_context: u32,
) callconv(.c) ?*VkTfEngine {
    return vktf_load_full(model_dir_c, null, max_context, -1, 0, 0, 0);
}

pub export fn vktf_load_ex(
    model_dir_c: [*:0]const u8,
    max_context: u32,
    device_index: i32,
    force_simd: u8,
) callconv(.c) ?*VkTfEngine {
    return vktf_load_full(model_dir_c, null, max_context, device_index, force_simd, 0, 0);
}

fn loadFullInternal(
    model_dir: []const u8,
    draft_opt: ?[]const u8,
    max_context: u32,
    device_index: i32,
    force_simd: u8,
    no_pack: u8,
) !*VkTfEngine {
    const a = std.heap.c_allocator;
    const dev_opt: ?u32 = if (device_index >= 0) @intCast(device_index) else null;

    const eng = try a.create(VkTfEngine);
    errdefer a.destroy(eng);

    const ctx = try gpu.Context.init(a, dev_opt);
    eng.* = .{
        .a = a,
        .ctx = ctx,
        .tok = undefined,
        .backend = undefined,
    };
    errdefer eng.ctx.deinit();

    const dname = eng.ctx.deviceName();
    const dn = @min(dname.len, eng.device_cstr.len - 1);
    @memcpy(eng.device_cstr[0..dn], dname[0..dn]);

    const ctx_len = if (max_context == 0) 8192 else max_context;

    if (gguf.isInkling2File(a, model_dir)) {
        eng.tok = blk: {
            var gf = try gguf.GgufFile.open(a, model_dir);
            defer gf.close();
            break :blk try Tokenizer.loadFromGguf(a, &gf);
        };
        errdefer eng.tok.deinit();

        const ink2 = try a.create(inkling2.Inkling2Model);
        errdefer a.destroy(ink2);
        ink2.* = try inkling2.Inkling2Model.initEx(a, &eng.ctx, model_dir, ctx_len, force_simd == 0, false);
        errdefer ink2.deinit();

        if (draft_opt) |ddir| {
            const mtp_path = try resolveDsparkPath(a, ddir);
            defer a.free(mtp_path);
            try ink2.attachDSpark(mtp_path);
        }

        eng.backend = .{ .inkling2 = ink2 };
        eng.wave_unsupported = true;
        const aname = "inkling2_loop";
        @memcpy(eng.arch_cstr[0..aname.len], aname);
        return eng;
    }

    eng.tok = try Tokenizer.loadAuto(a, model_dir);
    errdefer eng.tok.deinit();

    const m = try a.create(Model);
    errdefer a.destroy(m);
    m.* = try Model.init(a, &eng.ctx, model_dir, .{
        .max_context = ctx_len,
        .force_simd = (force_simd != 0),
        .no_pack = (no_pack != 0),
    });
    errdefer m.deinit();

    eng.backend = .{ .standard = m };
    const aname = @tagName(m.c.arch);
    const an = @min(aname.len, eng.arch_cstr.len - 1);
    @memcpy(eng.arch_cstr[0..an], aname[0..an]);

    errdefer {
        if (eng.dflash_runner) |*dr| dr.deinit();
        if (eng.drafter) |*d| d.deinit();
    }
    if (draft_opt) |ddir| {
        eng.drafter = try drafter_mod.DFlashDrafter.init(a, &eng.ctx, m, ddir);
        eng.dflash_runner = try drafter_mod.DFlashRunner.init(a, &eng.drafter.?);
    }

    if (!gguf.isGgufPath(model_dir)) {
        eng.vision = vision_mod.VisionEncoder.tryInit(a, &eng.ctx, model_dir) catch null;
    }
    errdefer if (eng.vision) |*v| v.deinit();

    if (m.c.numShortConvLayers() == 0) {
        const im_end = resolveTurnEndId(a, &eng.tok);
        eng.prefix_cache = pcache_mod.HybridPrefixCache.init(a, m, 8, im_end) catch null;
    }

    return eng;
}

pub export fn vktf_load_full(
    model_dir_c: [*:0]const u8,
    draft_dir_c: ?[*:0]const u8,
    max_context: u32,
    device_index: i32,
    force_simd: u8,
    no_pack: u8,
) callconv(.c) ?*VkTfEngine {
    return loadFullInternal(
        std.mem.span(model_dir_c),
        cSliceOpt(draft_dir_c),
        max_context,
        device_index,
        force_simd,
        no_pack,
    ) catch null;
}

pub export fn vktf_free(eng: ?*VkTfEngine) callconv(.c) void {
    const e = eng orelse return;
    if (e.wave_runner) |*wr| wr.deinit();
    if (e.prefix_cache) |*pc| pc.deinit();
    if (e.dflash_runner) |*dr| dr.deinit();
    if (e.drafter) |*d| d.deinit();
    if (e.vision) |*v| v.deinit();
    switch (e.backend) {
        .standard => |m| {
            m.deinit();
            e.a.destroy(m);
        },
        .inkling2 => |m| {
            m.deinit();
            e.a.destroy(m);
        },
    }
    e.tok.deinit();
    e.ctx.deinit();
    e.a.destroy(e);
}

pub export fn vktf_device_name(eng: ?*VkTfEngine) callconv(.c) [*:0]const u8 {
    const e = eng orelse return "Vulkan GPU";
    return @ptrCast(&e.device_cstr);
}

pub export fn vktf_arch_name(eng: ?*VkTfEngine) callconv(.c) [*:0]const u8 {
    const e = eng orelse return "unknown";
    return @ptrCast(&e.arch_cstr);
}

pub export fn vktf_has_wmma(eng: ?*VkTfEngine) callconv(.c) u8 {
    const e = eng orelse return 0;
    return switch (e.backend) {
        .standard => |m| if (m.use_wmma) 1 else 0,
        .inkling2 => |m| if (m.use_wmma) 1 else 0,
    };
}

pub export fn vktf_is_uma(eng: ?*VkTfEngine) callconv(.c) u8 {
    const e = eng orelse return 0;
    return if (e.ctx.caps.is_uma) 1 else 0;
}

pub export fn vktf_has_ray_query(eng: ?*VkTfEngine) callconv(.c) u8 {
    const e = eng orelse return 0;
    return if (e.ctx.caps.has_ray_query) 1 else 0;
}

pub export fn vktf_has_vision(eng: ?*VkTfEngine) callconv(.c) u8 {
    const e = eng orelse return 0;
    return if (e.vision != null) 1 else 0;
}

pub export fn vktf_has_dspark(eng: ?*VkTfEngine) callconv(.c) u8 {
    const e = eng orelse return 0;
    return switch (e.backend) {
        .standard => 0,
        .inkling2 => |m| if (m.hasDSpark()) 1 else 0,
    };
}

pub export fn vktf_set_draft_depth(eng: ?*VkTfEngine, draft_depth: u32) callconv(.c) void {
    const e = eng orelse return;
    e.dspark_draft_depth = if (draft_depth == 0) 7 else std.math.clamp(draft_depth, 1, 7);
}

pub export fn vktf_device_info_json(
    device_index: i32,
    out_buf: [*]u8,
    out_cap: usize,
) callconv(.c) i32 {
    if (out_cap < 2) return -2;
    const a = std.heap.c_allocator;
    const dev_opt: ?u32 = if (device_index >= 0) @intCast(device_index) else null;
    var ctx = gpu.Context.init(a, dev_opt) catch return -1;
    defer ctx.deinit();

    const c = ctx.caps;
    const gib: f64 = 1024.0 * 1024.0 * 1024.0;
    const txt = std.fmt.allocPrint(
        a,
        "{{\"name\":\"{s}\",\"vendor_id\":{d},\"device_id\":{d},\"vulkan_api\":\"{d}.{d}.{d}\",\"is_uma\":{},\"has_rebar\":{},\"has_ext_host_mem\":{},\"device_local_gib\":{d:.2},\"subgroup_size\":{d},\"has_bf16\":{},\"has_exec_props\":{},\"has_ray_query\":{},\"has_wmma\":{},\"has_wmma_fp16_f16\":{},\"has_wmma_i8_i32\":{},\"version\":\"{s}\"}}",
        .{
            ctx.deviceName(),
            c.vendor_id,
            c.device_id,
            vk.apiVersionMajor(c.api_version),
            vk.apiVersionMinor(c.api_version),
            vk.apiVersionPatch(c.api_version),
            c.is_uma,
            c.has_rebar,
            c.has_ext_host_mem,
            @as(f64, @floatFromInt(c.device_local_bytes)) / gib,
            c.subgroup_size,
            c.has_bf16,
            c.has_exec_props,
            c.has_ray_query,
            c.has_wmma_fp16_f32,
            c.has_wmma_fp16_f16,
            c.has_wmma_i8_i32,
            "0.1.0",
        },
    ) catch return -3;
    defer a.free(txt);

    if (txt.len + 1 > out_cap) return -2;
    @memcpy(out_buf[0..txt.len], txt);
    out_buf[txt.len] = 0;
    return 0;
}

pub export fn vktf_encode_image(
    eng: ?*VkTfEngine,
    path_or_uri_c: [*:0]const u8,
    out_f32: [*]f32,
    max_elems: usize,
    out_num_tokens: ?*u32,
    out_hidden: ?*u32,
) callconv(.c) i32 {
    const e = eng orelse return -1;
    const vis = if (e.vision) |*v| v else return -10;
    const src = std.mem.span(path_or_uri_c);
    var enc = vis.encodeImage(e.a, src) catch return -3;
    defer enc.deinit(e.a);

    if (out_num_tokens) |p| p.* = enc.num_tokens;
    if (out_hidden) |p| p.* = enc.hidden_size;
    if (enc.embs.len > max_elems) return -2;
    @memcpy(out_f32[0..enc.embs.len], enc.embs);
    return 0;
}

pub export fn vktf_generate(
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

pub export fn vktf_generate_with_images(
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
        return vktf_generate(eng, prompt_ptr, prompt_len, opts_ptr, cb, user_data, out_stats);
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

pub export fn vktf_stream_parallel(
    eng: ?*VkTfEngine,
    shared_ptr: ?[*]const u8,
    shared_len: usize,
    n_streams: u32,
    deltas_ptrs: [*]const [*]const u8,
    delta_lens: [*]const usize,
    max_tokens_arr: ?[*]const u32,
    temps_arr: ?[*]const f32,
    cb: VkTfWaveTokenCb,
    user_data: ?*anyopaque,
    out_stats: ?*VkTfStats,
) callconv(.c) i32 {
    const e = eng orelse return -1;
    if (n_streams == 0 or n_streams > batch_mod.max_streams) return -2;

    var shared_ids: []u32 = &.{};
    defer if (shared_ids.len > 0) e.a.free(shared_ids);
    if (shared_ptr != null and shared_len > 0) {
        shared_ids = e.tok.encode(e.a, shared_ptr.?[0..shared_len]) catch return -3;
    }

    var delta_owned: [batch_mod.max_streams][]u32 = @splat(&.{});
    defer {
        for (0..n_streams) |i| {
            if (delta_owned[i].len > 0) e.a.free(delta_owned[i]);
        }
    }

    const max_ctx = e.maxContext();
    var specs: [batch_mod.max_streams]batch_mod.StreamSpec = undefined;
    for (0..n_streams) |i| {
        const dlen = delta_lens[i];
        if (dlen > 0) {
            delta_owned[i] = e.tok.encode(e.a, deltas_ptrs[i][0..dlen]) catch return -3;
        }
        const total_in = shared_ids.len + delta_owned[i].len;
        if (total_in == 0) return -5;
        if (total_in >= max_ctx) return -6;
        const req_max = if (max_tokens_arr) |arr| arr[i] else 128;
        const req_temp = if (temps_arr) |arr| arr[i] else 0.0;
        const avail: u32 = @intCast(@as(usize, max_ctx) - total_in);
        specs[i] = .{
            .delta_tokens = delta_owned[i],
            .max_tokens = @min(req_max, avail),
            .sampling = .{
                .temperature = req_temp,
                .seed = 42 +% i,
            },
        };
    }

    const WaveBridge = struct {
        tok: *Tokenizer,
        cb: VkTfWaveTokenCb,
        ud: ?*anyopaque,

        fn onTok(raw: ?*anyopaque, sid: usize, tok_id: u32) bool {
            const b: *@This() = @ptrCast(@alignCast(raw.?));
            if (b.cb) |f| {
                const piece = b.tok.decodeToken(tok_id);
                return f(b.ud, @intCast(sid), tok_id, piece.ptr, piece.len) != 0;
            }
            return true;
        }
    };
    var wb = WaveBridge{ .tok = &e.tok, .cb = cb, .ud = user_data };
    const zig_wcb: ?batch_mod.StreamTokenCallback = if (cb != null) WaveBridge.onTok else null;

    if (!e.wave_unsupported and e.wave_runner == null) {
        switch (e.backend) {
            .standard => |m| {
                const ms: u32 = @min(m.max_context, 2048);
                e.wave_runner = batch_mod.WaveRunner.init(e.a, m, batch_mod.max_streams, ms) catch blk: {
                    e.wave_unsupported = true;
                    break :blk null;
                };
            },
            .inkling2 => {
                e.wave_unsupported = true;
            },
        }
    }

    var wstats = batch_mod.WaveStats{
        .num_streams = n_streams,
        .prefix_tokens = shared_ids.len,
    };

    if (e.wave_runner) |*wr| {
        wstats = wr.streamParallel(shared_ids, specs[0..n_streams], zig_wcb, &wb) catch return -4;
    } else {
        var full_ids: std.ArrayList(u32) = .empty;
        defer full_ids.deinit(e.a);
        for (0..n_streams) |sid| {
            full_ids.clearRetainingCapacity();
            full_ids.appendSlice(e.a, shared_ids) catch return -2;
            full_ids.appendSlice(e.a, specs[sid].delta_tokens) catch return -2;
            const SeqBridge = struct {
                wb: *WaveBridge,
                sid: usize,
                fn onTok(raw: ?*anyopaque, tid: u32) bool {
                    const sb: *@This() = @ptrCast(@alignCast(raw.?));
                    return WaveBridge.onTok(sb.wb, sb.sid, tid);
                }
            };
            var sb = SeqBridge{ .wb = &wb, .sid = sid };
            const scb: model_mod.TokenCallback = if (cb != null) SeqBridge.onTok else null;
            const st = switch (e.backend) {
                .standard => |m| m.generate(full_ids.items, .{
                    .max_tokens = specs[sid].max_tokens,
                    .sampling = specs[sid].sampling,
                    .stop_on_eos = true,
                }, scb, &sb) catch return -4,
                .inkling2 => |ink2| srv_mod.runInkling2Generate(
                    e.a,
                    ink2,
                    full_ids.items,
                    .{
                        .max_tokens = specs[sid].max_tokens,
                        .sampling = specs[sid].sampling,
                        .stop_on_eos = true,
                    },
                    e.dspark_draft_depth,
                    false,
                    null,
                    scb,
                    &sb,
                ) catch return -4,
            };
            wstats.per_stream_tokens[sid] = st.completion_tokens;
            wstats.total_generated += st.completion_tokens;
            wstats.prefill_ms += st.prefill_ms;
            wstats.decode_ms += st.decode_ms;
        }
    }

    if (out_stats) |os_ptr| {
        const total_ms = wstats.prefill_ms + wstats.fork_ms + wstats.delta_prefill_ms + wstats.decode_ms;
        os_ptr.* = .{
            .prompt_tokens = @intCast(wstats.prefix_tokens),
            .completion_tokens = @intCast(wstats.total_generated),
            .rounds = @intCast(wstats.decode_steps),
            .drafts_accepted = 0,
            .drafts_proposed = 0,
            .cached_tokens = @intCast(wstats.cached_tokens),
            .prefill_ms = wstats.prefill_ms,
            .decode_ms = wstats.decode_ms,
            .total_ms = total_ms,
            .tok_per_sec = wstats.decodeTokPerSec(),
        };
    }
    return 0;
}

pub export fn vktf_convert(
    src_dir_c: [*:0]const u8,
    dst_dir_c: [*:0]const u8,
    bits: u32,
    group_size: u32,
) callconv(.c) i32 {
    const a = std.heap.c_allocator;
    const src_dir = std.mem.span(src_dir_c);
    const dst_dir = std.mem.span(dst_dir_c);
    const b: usize = if (bits == 0) 4 else bits;
    const gs: usize = if (group_size == 0) 64 else group_size;
    conv_mod.convertToAffine(a, src_dir, dst_dir, b, gs) catch return -1;
    return 0;
}

pub export fn vktf_convert_tfq3(
    src_dir_c: [*:0]const u8,
    dst_dir_c: [*:0]const u8,
    bits: u32,
    profile_c: ?[*:0]const u8,
    head_bits: u32,
    quantize_head: u8,
) callconv(.c) i32 {
    const a = std.heap.c_allocator;
    const src_dir = std.mem.span(src_dir_c);
    const dst_dir = std.mem.span(dst_dir_c);
    var ctx = gpu.Context.init(a, null) catch return -2;
    defer ctx.deinit();

    tfq3_conv.convertToTfq3(a, &ctx, src_dir, dst_dir, .{
        .bits = if (bits == 0) 3 else bits,
        .profile = cSliceOpt(profile_c) orelse "",
        .head_bits = head_bits,
        .quantize_head = (quantize_head != 0),
    }) catch return -1;
    return 0;
}

pub export fn vktf_serve(eng: ?*VkTfEngine, port: u16, model_name_c: ?[*:0]const u8) callconv(.c) i32 {
    return vktf_serve_host(eng, "127.0.0.1", port, model_name_c);
}

pub export fn vktf_serve_host(eng: ?*VkTfEngine, host_c: ?[*:0]const u8, port: u16, model_name_c: ?[*:0]const u8) callconv(.c) i32 {
    const e = eng orelse return -1;
    const host = cSliceOpt(host_c) orelse "127.0.0.1";
    const mname = cSliceOpt(model_name_c) orelse "tensorfold-vulkan";
    var srv = switch (e.backend) {
        .standard => |m| srv_mod.ServerEngine.initEx(e.a, &e.ctx, m, &e.tok, mname, .{
            .drafter = if (e.drafter) |*d| d else null,
            .vision = if (e.vision) |*v| v else null,
            .enable_prefix_cache = true,
        }),
        .inkling2 => |ink2| srv_mod.ServerEngine.initInkling2(e.a, &e.ctx, ink2, &e.tok, mname, e.dspark_draft_depth),
    };
    defer srv.deinit();
    srv.serveHost(host, port) catch return -3;
    return 0;
}

test "c abi struct layout and null safety" {
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(VkTfGenOptions));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(VkTfGenOptions, "seed"));
    try std.testing.expectEqual(@as(usize, 36), @offsetOf(VkTfGenOptions, "repetition_penalty"));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(VkTfStats));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(VkTfStats, "prefill_ms"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(VkTfStats, "tok_per_sec"));

    try std.testing.expectEqual(@as(u8, 0), vktf_has_wmma(null));
    try std.testing.expectEqual(@as(u8, 0), vktf_has_vision(null));
    try std.testing.expectEqual(@as(u8, 0), vktf_has_dspark(null));
    vktf_set_draft_depth(null, 5);
    var dummy_out: [1]f32 = .{0.0};
    try std.testing.expectEqual(@as(i32, -1), vktf_encode_image(null, "img.png", &dummy_out, 1, null, null));
}

test "dspark mtp.safetensors path resolution and gguf detection" {
    const a = std.testing.allocator;

    const direct = try resolveDsparkPath(a, "/models/dspark/mtp.safetensors");
    defer a.free(direct);
    try std.testing.expectEqualStrings("/models/dspark/mtp.safetensors", direct);

    const upper = try resolveDsparkPath(a, "/models/DSPARK.SAFETENSORS");
    defer a.free(upper);
    try std.testing.expectEqualStrings("/models/DSPARK.SAFETENSORS", upper);

    const dir_no_slash = try resolveDsparkPath(a, "/models/dspark");
    defer a.free(dir_no_slash);
    const want_joined = try std.fs.path.join(a, &.{ "/models/dspark", "mtp.safetensors" });
    defer a.free(want_joined);
    try std.testing.expectEqualStrings(want_joined, dir_no_slash);

    const dir_slash = try resolveDsparkPath(a, "/models/dspark/");
    defer a.free(dir_slash);
    try std.testing.expectEqualStrings(want_joined, dir_slash);

    try std.testing.expect(gguf.isGgufPath("/models/Inkling-2-Mini.gguf"));
    try std.testing.expect(gguf.isGgufPath("Inkling-2-Mini-Prime.GGUF"));
    try std.testing.expect(!gguf.isGgufPath("/models/qwen3"));
    try std.testing.expect(!gguf.isGgufPath("/models/mtp.safetensors"));
}

test "c api gguf routing distinguishes inkling2_loop from qwen2" {
    const Helper = struct {
        fn appendInt(a: std.mem.Allocator, buf: *std.ArrayList(u8), comptime T: type, val: T) !void {
            var tmp: [@sizeOf(T)]u8 = undefined;
            std.mem.writeInt(T, &tmp, val, .little);
            try buf.appendSlice(a, &tmp);
        }

        fn appendStr(a: std.mem.Allocator, buf: *std.ArrayList(u8), s: []const u8) !void {
            try appendInt(a, buf, u64, s.len);
            try buf.appendSlice(a, s);
        }

        fn writeArchGguf(a: std.mem.Allocator, path: []const u8, arch: []const u8) !void {
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(a);
            try buf.appendSlice(a, "GGUF");
            try appendInt(a, &buf, u32, 3);
            try appendInt(a, &buf, u64, 0);
            try appendInt(a, &buf, u64, 1);
            try appendStr(a, &buf, "general.architecture");
            try appendInt(a, &buf, u32, 8);
            try appendStr(a, &buf, arch);
            while (buf.items.len % 32 != 0) try buf.append(a, 0);
            try os.writeFile(a, path, buf.items);
        }

        fn deleteFile(a: std.mem.Allocator, path: []const u8) void {
            const z = a.dupeSentinel(u8, path, 0) catch return;
            defer a.free(z);
            if (comptime @import("builtin").os.tag == .windows) {
                const win = struct {
                    extern "kernel32" fn DeleteFileA([*:0]const u8) callconv(.winapi) i32;
                };
                _ = win.DeleteFileA(z.ptr);
            } else {
                const posix = struct {
                    extern "c" fn unlink([*:0]const u8) c_int;
                };
                _ = posix.unlink(z.ptr);
            }
        }
    };

    const a = std.testing.allocator;
    const cache_dir = try os.getCacheDir(a);
    defer a.free(cache_dir);
    os.ensureDir(a, cache_dir);

    const ink2_path = try std.fs.path.join(a, &.{ cache_dir, "vktf_capi_test_inkling2.gguf" });
    defer a.free(ink2_path);
    defer Helper.deleteFile(a, ink2_path);

    const qwen2_path = try std.fs.path.join(a, &.{ cache_dir, "vktf_capi_test_qwen2.gguf" });
    defer a.free(qwen2_path);
    defer Helper.deleteFile(a, qwen2_path);

    try Helper.writeArchGguf(a, ink2_path, "inkling2_loop");
    try Helper.writeArchGguf(a, qwen2_path, "qwen2");

    try std.testing.expect(gguf.isGgufPath(ink2_path));
    try std.testing.expect(gguf.isInkling2File(a, ink2_path));

    try std.testing.expect(gguf.isGgufPath(qwen2_path));
    try std.testing.expect(!gguf.isInkling2File(a, qwen2_path));
}
