//! A GGUF file's weights onto the device.
const weights = @import("weights.zig");
const gguf = @import("gguf.zig");
const gpu = @import("gpu.zig");
const kpack = @import("kernels_pack.zig");
const pcache = @import("pack_cache.zig");
const std = @import("std");
const EmbedWeight = weights.EmbedWeight;
const LayerWeights = weights.LayerWeights;
const LoadOptions = weights.LoadOptions;
const ModelConfig = weights.ModelConfig;
const ModelWeights = weights.ModelWeights;
const PackContext = weights.PackContext;
const WeightArena = weights.WeightArena;
const buildRopeInvFreqsWithScale = weights.buildRopeInvFreqsWithScale;
const isQuantizedGgmlType = weights.isQuantizedGgmlType;
const loadGgufFullAttnLayer = weights.loadGgufFullAttnLayer;
const loadGgufLinear = weights.loadGgufLinear;
const loadGgufMoeLayer = weights.loadGgufMoeLayer;
const loadGgufNorm = weights.loadGgufNorm;
const tiedLmHeadFromEmbed = weights.tiedLmHeadFromEmbed;

pub fn loadFromGguf(
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    c: ModelConfig,
    gf: *gguf.GgufFile,
    gguf_path: []const u8,
    opts: LoadOptions,
) !ModelWeights {
    try requireGgufNormLens(gf, c);
    const allow_pack = !opts.no_pack and !pcache.isDisabled();
    var cache_opt: ?pcache.PackCache = if (allow_pack)
        try pcache.PackCache.tryLoadGguf(a, ctx, gguf_path, gf.fileSize(), c, opts.force_zero_copy)
    else
        null;
    errdefer if (cache_opt) |*pc| pc.deinit();

    const file_hint: usize = @intCast(@min(gf.fileSize(), @as(u64, std.math.maxInt(usize))));
    var arena = WeightArena.init(a, ctx, file_hint);
    errdefer arena.deinit();

    var pctx = PackContext{
        .a = a,
        .ctx = ctx,
        .allow_pack = allow_pack,
        .cache = if (cache_opt) |*pc| pc else null,
        .tfq3_store = null,
        .writer = pcache.Writer.init(a),
        .writer_ok = allow_pack and (cache_opt == null),
    };
    defer pctx.deinit();

    const layers = try a.alloc(LayerWeights, c.num_layers);
    errdefer a.free(layers);
    for (layers) |*lw| lw.* = .{};

    const tok_t = gf.getTensor("token_embd.weight") orelse return error.MissingTensor;
    if (tok_t.dims[0] != c.hidden_size or tok_t.rowCount() != c.vocab_size) return error.ShapeMismatch;
    const embed_f16 = try gf.readTensorAsF16(arena.a, tok_t);
    defer arena.a.free(embed_f16);
    const embed = EmbedWeight{
        .codes = try arena.uploadBytes(std.mem.sliceAsBytes(embed_f16)),
        .mode = .f16,
    };

    const lm_head = if (gf.getTensor("output.weight") != null)
        try loadGgufLinear(&arena, &pctx, gf, "lm_head", "output.weight", c.vocab_size, c.hidden_size)
    else if (allow_pack and isQuantizedGgmlType(tok_t.ggml_type) and (c.hidden_size % kpack.QK4_TILE_ELEMS) == 0)
        try loadGgufLinear(&arena, &pctx, gf, "lm_head", "token_embd.weight", c.vocab_size, c.hidden_size)
    else
        try tiedLmHeadFromEmbed(embed, c.vocab_size, c.hidden_size);

    const final_norm = try loadGgufNorm(&arena, gf, "output_norm.weight");

    var nb: [160]u8 = undefined;
    var kb: [160]u8 = undefined;
    for (0..c.num_layers) |li| {
        const kind = c.layer_kinds[li];
        layers[li].kind = kind;
        layers[li].is_moe = c.layer_is_moe[li];
        if (kind != .full) return error.UnsupportedLayerKind;

        layers[li].input_norm = try loadGgufNorm(
            &arena,
            gf,
            std.fmt.bufPrint(&nb, "blk.{d}.attn_norm.weight", .{li}) catch return error.NameTooLong,
        );

        if (c.has_post_norms) {
            layers[li].post_attn_norm = try loadGgufNorm(
                &arena,
                gf,
                std.fmt.bufPrint(&nb, "blk.{d}.post_attention_norm.weight", .{li}) catch return error.NameTooLong,
            );
            layers[li].pre_ff_norm = try loadGgufNorm(
                &arena,
                gf,
                std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.weight", .{li}) catch return error.NameTooLong,
            );
            layers[li].post_ff_norm = try loadGgufNorm(
                &arena,
                gf,
                std.fmt.bufPrint(&nb, "blk.{d}.post_ffw_norm.weight", .{li}) catch return error.NameTooLong,
            );
        } else {
            layers[li].post_attn_norm = try loadGgufNorm(
                &arena,
                gf,
                std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.weight", .{li}) catch return error.NameTooLong,
            );
        }

        layers[li].full = try loadGgufFullAttnLayer(&arena, &pctx, gf, li, c);

        if (layers[li].is_moe) {
            layers[li].moe = try loadGgufMoeLayer(&arena, &pctx, gf, li, c);
        } else {
            layers[li].gate_proj = try loadGgufLinear(
                &arena,
                &pctx,
                gf,
                std.fmt.bufPrint(&kb, "layers.{d}.mlp.gate_proj", .{li}) catch return error.NameTooLong,
                std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate.weight", .{li}) catch return error.NameTooLong,
                c.intermediate_size,
                c.hidden_size,
            );
            layers[li].up_proj = try loadGgufLinear(
                &arena,
                &pctx,
                gf,
                std.fmt.bufPrint(&kb, "layers.{d}.mlp.up_proj", .{li}) catch return error.NameTooLong,
                std.fmt.bufPrint(&nb, "blk.{d}.ffn_up.weight", .{li}) catch return error.NameTooLong,
                c.intermediate_size,
                c.hidden_size,
            );
            layers[li].down_proj = try loadGgufLinear(
                &arena,
                &pctx,
                gf,
                std.fmt.bufPrint(&kb, "layers.{d}.mlp.down_proj", .{li}) catch return error.NameTooLong,
                std.fmt.bufPrint(&nb, "blk.{d}.ffn_down.weight", .{li}) catch return error.NameTooLong,
                c.hidden_size,
                c.intermediate_size,
            );
        }
    }

    var rope_freqs_opt: ?[]f32 = null;
    defer if (rope_freqs_opt) |rf| a.free(rf);
    if (gf.getTensor("rope_freqs.weight")) |rft| {
        rope_freqs_opt = try gf.readTensorAsF32(a, rft);
    }
    const rope_refs = try buildRopeInvFreqsWithScale(a, &arena, c, rope_freqs_opt);

    if (pctx.writer_ok and pctx.writer.items.items.len > 0) {
        pctx.writer.saveGguf(gguf_path, gf.fileSize(), c) catch {};
    }

    const bufs = arena.buffers;
    var total_bytes = arena.total_bytes;
    var zero_copy_bytes = arena.zero_copy_bytes;
    if (cache_opt) |pc| {
        total_bytes += pc.total_bytes;
        zero_copy_bytes += pc.zero_copy_bytes;
    }
    arena.ext_shards.deinit(a);

    return .{
        .a = a,
        .ctx = ctx,
        .buffers = bufs,
        .keep_maps = .empty,
        .pack_cache = cache_opt,
        .tfq3_store = null,
        .embed = embed,
        .final_norm = final_norm,
        .lm_head = lm_head,
        .layers = layers,
        .inv_freq = rope_refs.global,
        .inv_freq_local = rope_refs.local,
        .norm_plus_one = false,
        .total_bytes = total_bytes,
        .zero_copy_bytes = zero_copy_bytes,
        .qk4_packed_tensors = pctx.packed_count,
        .qk4_cache_hits = pctx.cache_hits,
        .tfq3_tensors = 0,
    };
}

/// The RMSNorm kernels read hidden_size weights from every norm: a shorter one would read past its upload.
fn requireGgufNormLens(gf: *const gguf.GgufFile, c: ModelConfig) !void {
    const per_layer: []const []const u8 = if (c.has_post_norms)
        &.{ "attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm" }
    else
        &.{ "attn_norm", "ffn_norm" };
    var nb: [160]u8 = undefined;
    if (gf.getTensor("output_norm.weight")) |t| if ((t.elemCountChecked() orelse 0) != c.hidden_size) return error.ShapeMismatch;
    for (0..c.num_layers) |li| for (per_layer) |n| {
        const name = std.fmt.bufPrint(&nb, "blk.{d}.{s}.weight", .{ li, n }) catch return error.NameTooLong;
        const t = gf.getTensor(name) orelse continue;
        if ((t.elemCountChecked() orelse 0) != c.hidden_size) return error.ShapeMismatch;
    };
}

test "loadFromGguf refuses a norm whose length is not hidden_size before touching the device" {
    const a = std.testing.allocator;
    var c: ModelConfig = .{ .hidden_size = 8, .intermediate_size = 16, .num_layers = 1, .vocab_size = 4, .num_heads = 1, .num_kv_heads = 1, .head_dim = 8, .rms_eps = 1e-6, .rope_dims = 8, .rope_theta = 1e4 };
    c.layer_kinds[0] = .full;
    var ctx: gpu.Context = undefined;
    ctx.caps = .{};
    const names = [_][]const u8{ "output_norm.weight", "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight" };
    // There is no token_embd: a refused norm gives ShapeMismatch, a load that reaches the embedding MissingTensor.
    for (0..names.len + 1) |bad| for ([_]u64{ 7, 9, 16 }) |bad_len| {
        var gf = gguf.GgufFile{ .a = a, .file = .{} };
        defer gf.tensors.deinit(a);
        for (names, 0..) |n, i| {
            const len: u64 = if (i == bad) bad_len else c.hidden_size;
            try gf.tensors.put(a, n, .{ .name = n, .n_dims = 1, .dims = .{ len, 1, 1, 1 }, .ggml_type = .f32, .data_offset = 0, .byte_len = len * 4 });
        }
        const want: anyerror = if (bad < names.len) error.ShapeMismatch else error.MissingTensor;
        try std.testing.expectError(want, loadFromGguf(a, &ctx, c, &gf, "m.gguf", .{ .no_pack = true }));
    };
}
