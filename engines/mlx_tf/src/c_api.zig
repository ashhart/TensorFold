const std = @import("std");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const tok_mod = @import("tokenizer.zig");
const spec_mod = @import("speculate.zig");
const draft_mod = @import("drafter.zig");
const ergo_dspark_mod = @import("ergo_dspark.zig");
const cross_mod = @import("cross_draft.zig");
const samp_mod = @import("sampler.zig");
const batch_mod = @import("batch.zig");
const srv_mod = @import("server.zig");
const conv_mod = @import("convert.zig");
const tfq3_conv = @import("tfq3_convert.zig");
const vision_mod = @import("vision.zig");
const pcache_mod = @import("prefix_cache.zig");
const safety = @import("c_api_safety.zig");
comptime {
    _ = @import("c_api_generate.zig"); // its exports are part of the C API
    _ = @import("c_api_tensorfold.zig"); // include/tensorfold.h, exported by this library too
}

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

pub export fn mlxtf_version() callconv(.c) [*:0]const u8 {
    return "0.4.0";
}

const Model = model_mod.Model;
pub const Tokenizer = tok_mod.Tokenizer;
pub const nowMs = model_mod.nowMs;

pub const MlxTfGenOptions = extern struct {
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

pub const MlxTfStats = extern struct {
    prompt_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    rounds: u32 = 0,
    drafts_accepted: u32 = 0,
    drafts_proposed: u32 = 0,
    cached_tokens: u32 = 0,
    prefill_ms: f64 = 0,
    decode_ms: f64 = 0,
    total_ms: f64 = 0,
    tok_per_sec: f64 = 0,
};

pub const MlxTfTokenCb = ?*const fn (user_data: ?*anyopaque, token_id: u32, utf8: [*]const u8, utf8_len: usize) callconv(.c) u8;
pub const MlxTfWaveTokenCb = ?*const fn (user_data: ?*anyopaque, stream_idx: u32, token_id: u32, utf8: [*]const u8, utf8_len: usize) callconv(.c) u8;

pub const MlxTfEngine = struct {
    a: std.mem.Allocator,
    ctx: mtl.Context,
    tok: Tokenizer,
    model: Model,
    dflash: ?draft_mod.Drafter = null,
    dflash_dec: ?draft_mod.HybridDFlashDecoder = null,
    ergo_dspark: ?ergo_dspark_mod.ErgoDspark = null,
    ergo_dspark_dec: ?ergo_dspark_mod.ErgoDsparkDecoder = null,
    cross_model: ?Model = null,
    cross_dec: ?cross_mod.CrossModelDecoder = null,
    copy_dec: spec_mod.AdaptiveSpecDecoder,
    fork_engine: ?batch_mod.ForkBatchEngine = null,
    prefix_cache: ?pcache_mod.HybridPrefixCache = null,
    vision: ?vision_mod.VisionEncoder = null,
    max_streams: usize,
    device_cstr: [128]u8 = @splat(0),
    arch_cstr: [64]u8 = @splat(0),
};

pub fn cSliceOpt(ptr: ?[*:0]const u8) ?[]const u8 {
    const p = ptr orelse return null;
    const s = std.mem.span(p);
    return if (s.len == 0) null else s;
}

pub export fn mlxtf_load(
    model_dir_c: ?[*:0]const u8,
    dflash_dir_c: ?[*:0]const u8,
    cross_draft_dir_c: ?[*:0]const u8,
    max_context: u32,
    max_streams: u32,
) callconv(.c) ?*MlxTfEngine {
    return mlxtf_load_ex(model_dir_c, dflash_dir_c, cross_draft_dir_c, max_context, max_streams, 0, 0);
}

pub const LiveLoadHooks = struct {
    pub fn initContext(_: @This(), n: usize) !mtl.Context {
        return mtl.Context.init(n);
    }
    pub fn loadTokenizer(_: @This(), a: std.mem.Allocator, dir: []const u8) !Tokenizer {
        return Tokenizer.load(a, dir);
    }
    pub fn initModel(_: @This(), a: std.mem.Allocator, ctx: *mtl.Context, dir: []const u8, ctx_len: u32, capture: bool) !Model {
        return Model.init(a, ctx, dir, .{ .max_context = ctx_len, .capture_taps = capture });
    }
    pub fn archName(_: @This(), m: *const Model) []const u8 {
        return @tagName(m.c.arch);
    }
    pub fn isErgo(_: @This(), m: *const Model) bool {
        return m.c.arch == .ergo;
    }
    pub fn initCopyDec(_: @This(), a: std.mem.Allocator, cap: usize) !spec_mod.AdaptiveSpecDecoder {
        return spec_mod.AdaptiveSpecDecoder.init(a, cap);
    }
    pub fn initErgoDspark(_: @This(), a: std.mem.Allocator, ctx: *mtl.Context, m: *Model, dir: []const u8) !ergo_dspark_mod.ErgoDspark {
        return ergo_dspark_mod.ErgoDspark.init(a, ctx, m, dir, .{});
    }
    pub fn initErgoDsparkDec(_: @This(), a: std.mem.Allocator, ed: *ergo_dspark_mod.ErgoDspark) ergo_dspark_mod.ErgoDsparkDecoder {
        return ergo_dspark_mod.ErgoDsparkDecoder.init(a, ed);
    }
    pub fn initDflash(_: @This(), a: std.mem.Allocator, ctx: *mtl.Context, m: *Model, dir: []const u8) !draft_mod.Drafter {
        return draft_mod.Drafter.init(a, ctx, m, dir);
    }
    pub fn initDflashDec(_: @This(), a: std.mem.Allocator, d: *draft_mod.Drafter, k: u32) !draft_mod.HybridDFlashDecoder {
        return draft_mod.HybridDFlashDecoder.init(a, d, k);
    }
    pub fn initCrossModel(_: @This(), a: std.mem.Allocator, ctx: *mtl.Context, dir: []const u8, ctx_len: u32) !Model {
        return Model.init(a, ctx, dir, .{ .max_context = ctx_len });
    }
    pub fn initCrossDec(_: @This(), a: std.mem.Allocator, m: *Model, cm: *Model, k: u32) !cross_mod.CrossModelDecoder {
        return cross_mod.CrossModelDecoder.init(a, m, cm, k);
    }
    pub fn tryInitVision(_: @This(), a: std.mem.Allocator, ctx: *mtl.Context, dir: []const u8) ?vision_mod.VisionEncoder {
        return vision_mod.VisionEncoder.tryInit(a, ctx, dir) catch null;
    }
    pub fn tryInitPrefixCache(_: @This(), a: std.mem.Allocator, m: *Model, tok: *Tokenizer) ?pcache_mod.HybridPrefixCache {
        const raw: ?[]const u8 = if (getenv("MLX_TF_PREFIX_CACHE")) |p| std.mem.span(p) else null;
        if (!safety.prefixCacheEnvEnabled(raw)) return null;
        if (m.c.arch == .nemotron_h or m.c.arch == .ergo or m.c.is_lfm) return null;
        var im_end_id: u32 = 0;
        if (tok.encode(a, tok.turnEndToken())) |ids| {
            defer a.free(ids);
            if (ids.len == 1) im_end_id = ids[0];
        } else |_| {}
        const cache_slots: usize = if (m.w.total_bytes > 8 * 1024 * 1024 * 1024) 4 else 8;
        return pcache_mod.HybridPrefixCache.init(a, m, cache_slots, im_end_id) catch null;
    }
};

pub export fn mlxtf_load_ex(
    model_dir_c: ?[*:0]const u8,
    dflash_dir_c: ?[*:0]const u8,
    cross_draft_dir_c: ?[*:0]const u8,
    max_context: u32,
    max_streams: u32,
    force_simd: u8,
    keep_bf16: u8,
) callconv(.c) ?*MlxTfEngine {
    const a = std.heap.smp_allocator;
    const model_dir = std.mem.span(model_dir_c orelse return null);
    const dflash_dir = cSliceOpt(dflash_dir_c);
    const cross_dir = cSliceOpt(cross_draft_dir_c);

    // Scoped MLX_TF_BF16 toggle when caller explicitly requests lossless BF16
    var restore_bf16 = false;
    var prev_bf16_copy: ?[:0]u8 = null;
    if (keep_bf16 != 0) {
        if (getenv("MLX_TF_BF16")) |prev| {
            prev_bf16_copy = a.dupeSentinel(u8, std.mem.span(prev), 0) catch null;
        }
        _ = setenv("MLX_TF_BF16", "1", 1);
        restore_bf16 = true;
    }
    defer if (restore_bf16) {
        if (prev_bf16_copy) |pc| {
            _ = setenv("MLX_TF_BF16", pc.ptr, 1);
            a.free(pc);
        } else {
            _ = unsetenv("MLX_TF_BF16");
        }
    };

    return safety.loadEngineWith(
        MlxTfEngine,
        LiveLoadHooks{},
        a,
        model_dir,
        dflash_dir,
        cross_dir,
        max_context,
        max_streams,
        force_simd != 0,
    ) catch null;
}

pub export fn mlxtf_free(eng: ?*MlxTfEngine) callconv(.c) void {
    const e = eng orelse return;
    _ = @import("owner_lifecycle.zig").deinitEngine(e, 30_000);
}

pub export fn mlxtf_device_name(eng: ?*MlxTfEngine) callconv(.c) [*:0]const u8 {
    const e = eng orelse return "Apple GPU";
    return @ptrCast(&e.device_cstr);
}

pub export fn mlxtf_arch_name(eng: ?*MlxTfEngine) callconv(.c) [*:0]const u8 {
    const e = eng orelse return "unknown";
    return @ptrCast(&e.arch_cstr);
}

pub export fn mlxtf_uses_m5_tensor_ops(eng: ?*MlxTfEngine) callconv(.c) u8 {
    const e = eng orelse return 0;
    return if (e.ctx.has_tensor_ops) 1 else 0;
}

pub export fn mlxtf_has_vision(eng: ?*MlxTfEngine) callconv(.c) u8 {
    const e = eng orelse return 0;
    return if (e.vision != null) 1 else 0;
}

pub export fn mlxtf_encode_image(
    eng: ?*MlxTfEngine,
    path_c: ?[*:0]const u8,
    out_f32: ?[*]f32,
    max_elems: usize,
    out_num_tokens: ?*u32,
    out_hidden: ?*u32,
) callconv(.c) i32 {
    const e = eng orelse return -1;
    const ve = if (e.vision) |*v| v else return -2;
    const enc = ve.encodeImage(e.a, std.mem.span(path_c orelse return -3)) catch return -3;
    defer enc.deinit(e.a);
    if (out_num_tokens) |p| p.* = enc.num_tokens;
    if (out_hidden) |p| p.* = enc.hidden_size;
    if (out_f32) |dst| {
        if (max_elems < enc.embs.len) return -4;
        for (enc.embs, 0..) |b, i| dst[i] = @bitCast(@as(u32, b) << 16);
    }
    return 0;
}

pub export fn mlxtf_encode_patches(
    eng: ?*MlxTfEngine,
    patches_bf16: ?[*]const u16,
    num_elems: usize,
    grid_h: u32,
    grid_w: u32,
    out_f32: ?[*]f32,
    max_elems: usize,
    out_num_tokens: ?*u32,
    out_hidden: ?*u32,
) callconv(.c) i32 {
    const e = eng orelse return -1;
    const ve = if (e.vision) |*v| v else return -2;
    if (num_elems == 0) return -5;
    const patches: []const u16 = (patches_bf16 orelse return -3)[0..num_elems];
    const enc = ve.encodePatches(e.a, patches, grid_h, grid_w) catch |err| {
        return if (err == error.InvalidVisionGeometry) -5 else -3;
    };
    defer enc.deinit(e.a);
    if (out_num_tokens) |p| p.* = enc.num_tokens;
    if (out_hidden) |p| p.* = enc.hidden_size;
    if (out_f32) |dst| {
        if (max_elems < enc.embs.len) return -4;
        for (enc.embs, 0..) |b, i| dst[i] = @bitCast(@as(u32, b) << 16);
    }
    return 0;
}

pub export fn mlxtf_stream_parallel(
    eng: ?*MlxTfEngine,
    shared_ptr: [*]const u8,
    shared_len: usize,
    n_streams: u32,
    deltas_ptrs: [*]const [*]const u8,
    delta_lens: [*]const usize,
    max_tokens_arr: [*]const u32,
    temps_arr: [*]const f32,
    cb: MlxTfWaveTokenCb,
    user_data: ?*anyopaque,
    out_stats: ?*MlxTfStats,
) callconv(.c) i32 {
    const e = eng orelse return -1;
    batch_mod.host.admit(e.max_streams, n_streams) catch return -2;
    const t_all0 = nowMs();

    const n: usize = n_streams;
    const shared_ids = e.tok.encode(e.a, shared_ptr[0..shared_len]) catch return -4;
    defer e.a.free(shared_ids);
    if (out_stats != null) {
        batch_mod.host.checkCStatsBudget(shared_ids.len, n, max_tokens_arr[0..n]) catch return -7;
    }

    if (e.fork_engine == null) {
        e.fork_engine = batch_mod.ForkBatchEngine.init(e.a, &e.model, n_streams, 2048) catch return -3;
    }

    e.fork_engine.?.ensureCapacity(n_streams) catch return -3;

    const specs = e.a.alloc(batch_mod.StreamSpec, n) catch return -5;
    defer e.a.free(specs);
    const delta_bufs = e.a.alloc([]u32, n) catch return -5;
    for (delta_bufs) |*d| d.* = &.{};
    defer {
        for (delta_bufs) |d| if (d.len > 0) e.a.free(d);
        e.a.free(delta_bufs);
    }

    for (0..n) |i| {
        const d_txt = deltas_ptrs[i][0..delta_lens[i]];
        delta_bufs[i] = e.tok.encode(e.a, d_txt) catch return -4;
        specs[i] = .{
            .delta_tokens = delta_bufs[i],
            .max_tokens = max_tokens_arr[i],
            .sampling = .{ .temperature = temps_arr[i], .seed = 42 + i },
        };
    }

    const WaveBridge = struct {
        tok: *Tokenizer,
        cb: MlxTfWaveTokenCb,
        ud: ?*anyopaque,
        fn onTok(raw: ?*anyopaque, sidx: usize, tok_id: u32) void {
            const b: *@This() = @ptrCast(@alignCast(raw.?));
            if (b.cb) |f| {
                const piece = b.tok.decodeToken(tok_id);
                _ = f(b.ud, @intCast(sidx), tok_id, piece.ptr, piece.len);
            }
        }
    };
    var wb = WaveBridge{ .tok = &e.tok, .cb = cb, .ud = user_data };
    const zig_cb: ?batch_mod.StreamTokenCallback = if (cb != null) WaveBridge.onTok else null;

    if (e.prefix_cache) |*pc| pc.invalidate();
    var ws = e.fork_engine.?.runWave(shared_ids, specs, null, e.a, zig_cb, &wb) catch return -6;
    defer ws.deinit(e.a);

    if (out_stats) |os| {
        const counts = batch_mod.host.checkedCStatsCounts(ws) catch return -7;
        os.* = .{
            .prompt_tokens = counts.prompt_tokens,
            .completion_tokens = counts.completion_tokens,
            .rounds = counts.rounds,
            .drafts_accepted = 0,
            .drafts_proposed = 0,
            .cached_tokens = counts.cached_tokens,
            .decode_ms = ws.decode_ms,
            .total_ms = nowMs() - t_all0,
            .tok_per_sec = ws.decodeTokPerSec(),
        };
    }
    return 0;
}

pub export fn mlxtf_serve(eng: ?*MlxTfEngine, port: u16, model_name_c: ?[*:0]const u8) callconv(.c) i32 {
    return mlxtf_serve_host(eng, "127.0.0.1", port, model_name_c);
}

pub export fn mlxtf_serve_host(eng: ?*MlxTfEngine, host_c: ?[*:0]const u8, port: u16, model_name_c: ?[*:0]const u8) callconv(.c) i32 {
    const e = eng orelse return -1;
    const host = cSliceOpt(host_c) orelse "127.0.0.1";
    const mname = cSliceOpt(model_name_c) orelse "tensorfold-model";
    const dd_ptr: ?*draft_mod.HybridDFlashDecoder = if (e.dflash_dec) |*dd| dd else null;
    const cd_ptr: ?*cross_mod.CrossModelDecoder = if (e.cross_dec) |*cd| cd else null;
    const ve_ptr: ?*vision_mod.VisionEncoder = if (e.vision) |*v| v else null;

    if (e.prefix_cache) |*pc| pc.invalidate();
    const raw_pc: ?[]const u8 = if (getenv("MLX_TF_PREFIX_CACHE")) |p| std.mem.span(p) else null;
    var srv = srv_mod.ServerEngine.initWithPrefixCache(
        e.a,
        &e.ctx,
        &e.model,
        &e.tok,
        mname,
        dd_ptr,
        cd_ptr,
        ve_ptr,
        e.max_streams,
        safety.prefixCacheEnvEnabled(raw_pc),
    ) catch return -2;
    defer srv.deinit();
    srv.serveHost(host, port) catch return -3;
    return 0;
}

pub export fn mlxtf_convert(
    src_dir_c: ?[*:0]const u8,
    dst_dir_c: ?[*:0]const u8,
    bits: u32,
    group_size: u32,
) callconv(.c) i32 {
    const a = std.heap.smp_allocator;
    const src_dir = std.mem.span(src_dir_c orelse return -1);
    const dst_dir = std.mem.span(dst_dir_c orelse return -1);
    const stats = conv_mod.convertModel(a, src_dir, dst_dir, .{
        .bits = if (bits == 0) 4 else bits,
        .group_size = if (group_size == 0) 64 else group_size,
    }) catch return -1;
    std.debug.print("TensorFold mlx_tf convert: {d} tensors ({d} quantized) -> {d} tensors | {d:.1} MiB -> {d:.1} MiB in {d:.0} ms\n", .{
        stats.tensors_in,
        stats.tensors_quantized,
        stats.tensors_out,
        @as(f64, @floatFromInt(stats.bytes_in)) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(stats.bytes_out)) / (1024.0 * 1024.0),
        stats.elapsed_ms,
    });
    return 0;
}

pub export fn mlxtf_convert_tfq3(
    src_dir_c: ?[*:0]const u8,
    dst_dir_c: ?[*:0]const u8,
    bits: u32,
    profile_c: ?[*:0]const u8,
    head_bits: u32,
    quantize_head: u8,
) callconv(.c) i32 {
    const a = std.heap.smp_allocator;
    const src_dir = std.mem.span(src_dir_c orelse return -1);
    const dst_dir = std.mem.span(dst_dir_c orelse return -1);
    const profile = cSliceOpt(profile_c) orelse "";
    const stats = tfq3_conv.convertModelTfq3(a, src_dir, dst_dir, .{
        .bits = if (bits == 0) 4 else bits,
        .profile = profile,
        .head_bits = head_bits,
        .quantize_head = (quantize_head != 0),
    }) catch return -1;
    std.debug.print("TensorFold mlx_tf convert (TFQ3 v3): {d} TFQ3 ({d:.2} dB) + {d} BF16 across {d} shard(s) | {d:.1} MiB -> {d:.1} MiB in {d:.0} ms\n", .{
        stats.tensors_tfq3,
        stats.mean_snr_db,
        stats.tensors_residual,
        stats.shards_written,
        @as(f64, @floatFromInt(stats.bytes_in)) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(stats.bytes_out)) / (1024.0 * 1024.0),
        stats.elapsed_ms,
    });
    return 0;
}
