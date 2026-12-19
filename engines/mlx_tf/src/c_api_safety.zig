//! Bounded C-API lifecycle and multimodal image collection helpers shared by c_api and host tests.
const std = @import("std");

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
    embs: std.ArrayList(u16) = .empty,
    counts: std.ArrayList(u32) = .empty,
    total_tokens: u64 = 0,
    total_emb_bytes: usize = 0,

    pub fn deinit(self: *ImageBatch, a: std.mem.Allocator) void {
        self.embs.deinit(a);
        self.counts.deinit(a);
    }
};

/// Finite positive repetition penalties pass through; NaN, +/-Inf, or non-positive values normalize to 1.0.
pub fn sanitizeRepetitionPenalty(val: f32) f32 {
    return if (std.math.isFinite(val) and val > 0.0) val else 1.0;
}

/// True when any sampling penalty is finite and active after sanitizing repetition_penalty.
pub fn hasActivePenalties(repetition_penalty: f32, frequency_penalty: f32, presence_penalty: f32) bool {
    const rp = sanitizeRepetitionPenalty(repetition_penalty);
    return rp != 1.0 or
        (std.math.isFinite(frequency_penalty) and frequency_penalty != 0.0) or
        (std.math.isFinite(presence_penalty) and presence_penalty != 0.0);
}

/// Encodes and concatenates image embeddings under strict count, shape, context, and byte budgets.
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

        const enc = encoder.encodeImage(a, src) catch |err| {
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

        const add_bytes = std.math.mul(usize, enc.embs.len, @sizeOf(u16)) catch {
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

/// Initializes an engine via `hooks` with active error-path teardown for every acquired resource.
pub fn loadEngineWith(
    comptime Engine: type,
    hooks: anytype,
    a: std.mem.Allocator,
    model_dir: []const u8,
    dflash_dir: ?[]const u8,
    cross_dir: ?[]const u8,
    max_context: u32,
    max_streams: u32,
    force_simd: bool,
) !*Engine {
    const eng = try a.create(Engine);
    errdefer a.destroy(eng);

    var ctx = try hooks.initContext(1024);
    if (force_simd) ctx.force_simd = true;
    eng.* = .{
        .a = a,
        .ctx = ctx,
        .tok = undefined,
        .model = undefined,
        .copy_dec = undefined,
        .max_streams = max_streams,
    };
    errdefer eng.ctx.deinit();

    const dname = eng.ctx.deviceName();
    const dn = @min(dname.len, eng.device_cstr.len - 1);
    @memcpy(eng.device_cstr[0..dn], dname[0..dn]);

    eng.tok = try hooks.loadTokenizer(a, model_dir);
    errdefer eng.tok.deinit();

    const ctx_len = if (max_context == 0) 8192 else max_context;
    eng.model = try hooks.initModel(a, &eng.ctx, model_dir, ctx_len, dflash_dir != null);
    errdefer eng.model.deinit();

    const aname = hooks.archName(&eng.model);
    const an = @min(aname.len, eng.arch_cstr.len - 1);
    @memcpy(eng.arch_cstr[0..an], aname[0..an]);

    eng.copy_dec = try hooks.initCopyDec(a, 127);
    errdefer eng.copy_dec.deinit();

    errdefer if (eng.ergo_dspark) |*ed| ed.deinit();
    errdefer if (eng.dflash) |*d| d.deinit();
    errdefer if (eng.dflash_dec) |*dd| dd.deinit();
    errdefer if (eng.cross_model) |*cm| cm.deinit();
    errdefer if (eng.cross_dec) |*cd| cd.deinit();

    if (dflash_dir) |dd| {
        if (hooks.isErgo(&eng.model)) {
            eng.ergo_dspark = try hooks.initErgoDspark(a, &eng.ctx, &eng.model, dd);
            eng.ergo_dspark_dec = hooks.initErgoDsparkDec(a, &eng.ergo_dspark.?);
        } else {
            eng.dflash = try hooks.initDflash(a, &eng.ctx, &eng.model, dd);
            eng.dflash_dec = try hooks.initDflashDec(a, &eng.dflash.?, 15);
        }
    } else if (cross_dir) |cd| {
        eng.cross_model = try hooks.initCrossModel(a, &eng.ctx, cd, ctx_len);
        eng.cross_dec = try hooks.initCrossDec(a, &eng.model, &eng.cross_model.?, 5);
    }

    eng.vision = hooks.tryInitVision(a, &eng.ctx, model_dir);
    return eng;
}
