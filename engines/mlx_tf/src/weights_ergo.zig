//! Ergo weights: its linear layers, transposed BF16 tensors, and the model with TFQ matrices.
const weights = @import("weights.zig");
const copyRawAsBf16 = weights.copyRawAsBf16;
const ergo_mod = @import("ergo.zig");
const mtl = @import("metal4.zig");
const st = @import("safetensors.zig");
const std = @import("std");
const tfq5_mod = @import("tfq5.zig");
const Buffer = weights.Buffer;
const BufferRef = weights.BufferRef;
const LinearWeight = weights.LinearWeight;
const ModelConfig = weights.ModelConfig;
const ModelWeights = weights.ModelWeights;
const SbDType = weights.SbDType;
const align64 = weights.align64;
const allocTracked = weights.allocTracked;
const copyAsF32 = weights.copyAsF32;
const copyInto = weights.copyInto;
const copyTensorAsBf16Into = weights.copyTensorAsBf16Into;
const getLayer = weights.getLayer;
const getLayerOpt = weights.getLayerOpt;
const getPrefixed = weights.getPrefixed;
const getPrefixedOpt = weights.getPrefixedOpt;

pub fn loadErgoLinear(
    w: *ModelWeights,
    ctx: *mtl.Context,
    ckpt: *const st.Checkpoint,
    t5_ptr: ?*const tfq5_mod.Store,
    tfq5_mod_name: []const u8,
    ckpt_names: []const []const u8,
    expected_n: usize,
    expected_k: usize,
) !LinearWeight {
    if (t5_ptr) |t5| {
        if (t5.find(tfq5_mod_name, expected_n, expected_k)) |m| {
            return .{ .tfq5 = m };
        }
    }
    var found_t: ?st.Tensor = null;
    for (ckpt_names) |name| {
        if (ckpt.getOptional(name)) |t| {
            found_t = t;
            break;
        }
    }
    const t = found_t orelse {
        std.debug.print("Missing Ergo linear tensor: {s}\n", .{ckpt_names[0]});
        return error.MissingTensor;
    };
    // The buffer holds [expected_n, expected_k] and copyRawAsBf16 copies the whole tensor: the shapes must match.
    if (t.rank != 2 or t.shape[0] != expected_n or t.shape[1] != expected_k) return error.InvalidShape;
    const byte_len = align64(expected_n * expected_k * 2);
    const buf = try allocTracked(w, ctx, byte_len);
    try copyRawAsBf16(buf.ptr, t);
    return .{ .bf16 = .{ .ref = buf.view(0), .n = @intCast(expected_n), .k = @intCast(expected_k) } };
}

pub fn loadErgoTransposedBf16(
    buf: Buffer,
    off: *usize,
    t: st.Tensor,
    in_rows: usize,
    in_cols: usize,
) BufferRef {
    const start = off.*;
    const dst: [*]u16 = @ptrCast(@alignCast(buf.ptr + start));
    ergo_mod.transposeTensorToBf16(t, dst[0 .. in_rows * in_cols], in_rows, in_cols);
    off.* = start + align64(in_rows * in_cols * 2);
    return buf.view(start);
}

pub fn loadErgoTransposedLinear(
    w: *ModelWeights,
    ctx: *mtl.Context,
    ckpt: *const st.Checkpoint,
    t5_ptr: ?*const tfq5_mod.Store,
    tfq5_mod_name: []const u8,
    ckpt_names: []const []const u8,
    expected_n: usize,
    expected_k: usize,
) !LinearWeight {
    if (t5_ptr) |t5| {
        if (t5.find(tfq5_mod_name, expected_n, expected_k)) |m| {
            return .{ .tfq5 = m };
        }
    }
    var found_t: ?st.Tensor = null;
    for (ckpt_names) |name| {
        if (ckpt.getOptional(name)) |t| {
            found_t = t;
            break;
        }
    }
    const t = found_t orelse {
        std.debug.print("Missing Ergo transposed linear tensor: {s}\n", .{ckpt_names[0]});
        return error.MissingTensor;
    };
    const elem_bytes: usize = switch (t.dtype) {
        .bf16, .f16 => 2,
        .f32 => 4,
        else => return error.UnsupportedDType,
    };
    if (t.rank != 2 or t.shape[0] != expected_k or t.shape[1] != expected_n or t.bytes.len < expected_k * expected_n * elem_bytes) {
        return error.InvalidShape;
    }
    const buf = try allocTracked(w, ctx, align64(expected_n * expected_k * 2));
    var off: usize = 0;
    const ref = loadErgoTransposedBf16(buf, &off, t, expected_k, expected_n);
    return .{ .bf16 = .{ .ref = ref, .n = @intCast(expected_n), .k = @intCast(expected_k) } };
}

pub fn loadErgo(
    w: *ModelWeights,
    ctx: *mtl.Context,
    c: ModelConfig,
    ckpt: *const st.Checkpoint,
    t5_ptr: ?*const tfq5_mod.Store,
) !void {
    const prefix: []const u8 = if (ckpt.getOptional("model.layers.0.attention_norm.weight") != null)
        "model."
    else
        "";

    // 1. Token embeddings (F32 -> kept F32 so residual stream stays FP32!)
    {
        const ew = getPrefixedOpt(ckpt, prefix, "tok_embeddings.weight") orelse
            try getPrefixed(ckpt, prefix, "embed_tokens.weight");
        const buf = try allocTracked(w, ctx, align64(ew.bytes.len));
        var off: usize = 0;
        const ref = copyInto(buf, &off, ew.bytes);
        w.embed = .{
            .codes = ref,
            .scales = ref,
            .biases = ref,
            .bits = 0,
            .gs = 64,
            .sb_dtype = SbDType.fromSt(ew.dtype),
        };
    }

    // 2. Final RMSNorm (F32) & LM Head (`output.weight` BF16 or TFQ5)
    {
        const fn_t = getPrefixedOpt(ckpt, prefix, "norm.weight") orelse try ckpt.get("norm.weight");
        const fnbuf = try allocTracked(w, ctx, align64(c.hidden_size * 4));
        var off: usize = 0;
        w.final_norm = try copyAsF32(fnbuf, &off, fn_t);

        const head_names = [_][]const u8{ "output.weight", "lm_head.weight" };
        w.lm_head = try loadErgoLinear(w, ctx, ckpt, t5_ptr, "output", &head_names, c.vocab_size, c.hidden_size);
    }

    // 3. Per-layer weights (`L00` dense ReLU^2, `L01..L63` MoE + shared expert)
    const H = c.hidden_size;
    const hd = c.head_dim;
    const qkv_out = c.num_heads * hd + 2 * c.num_kv_heads * hd;
    const attn_o_in = c.num_heads * hd;
    const E = c.n_routed_experts;
    const S = c.moe_shared_intermediate_size;
    const D0 = c.first_dense_intermediate_size;

    var kbuf0: [160]u8 = undefined;
    var kbuf1: [160]u8 = undefined;
    var kbuf2: [160]u8 = undefined;

    for (0..c.num_layers) |li| {
        const is_local = c.isErgoLocalLayer(li);
        const is_moe = c.isErgoMoeLayer(li);
        w.layers[li] = .{
            .kind = .full,
            .is_moe = is_moe,
            .input_norm = undefined,
            .post_attn_norm = undefined,
            .ergo = .{
                .is_local = is_local,
                .is_moe = is_moe,
            },
        };
        const el = &w.layers[li].ergo;

        // Layer norms & residual scales in F32 (exact rms_norm_eps = 1e-12)
        var small_bytes: usize = align64(H * 4) * 6 + align64(hd * 4) * 2;
        if (is_moe) {
            small_bytes += align64(E * 4); // router_bias F32
            small_bytes += align64(H * 4); // shared_expert_output_norm.scale F32
            small_bytes += align64(E * H * 2); // gate_kernel_t BF16 [E, H]
            small_bytes += align64(E * H * 2); // expert_output_norm.scale BF16 [E, H]
        }
        const sbuf = try allocTracked(w, ctx, small_bytes);
        var soff: usize = 0;

        el.attention_norm = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "attention_norm.weight"));
        el.q_norm = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "attention.q_norm.weight"));
        el.k_norm = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "attention.k_norm.weight"));
        el.post_attention_norm = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "post_attention_norm.weight"));
        el.post_attention_residual_scale = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "post_attention_residual.scale"));
        el.ffn_norm = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "ffn_norm.weight"));
        el.post_ffn_norm = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "post_ffn_norm.weight"));
        el.post_ffn_residual_scale = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "post_ffn_residual.scale"));

        // Attention projections (`wqkv`, `wo` — standard [out, in])
        const wqkv_mod = std.fmt.bufPrint(&kbuf0, "layers.{d}.attention.wqkv", .{li}) catch return error.NameTooLong;
        const wqkv_ck = std.fmt.bufPrint(&kbuf1, "{s}layers.{d}.attention.wqkv.weight", .{ prefix, li }) catch return error.NameTooLong;
        el.wqkv = try loadErgoLinear(w, ctx, ckpt, t5_ptr, wqkv_mod, &.{wqkv_ck}, qkv_out, H);

        const wo_mod = std.fmt.bufPrint(&kbuf0, "layers.{d}.attention.wo", .{li}) catch return error.NameTooLong;
        const wo_ck = std.fmt.bufPrint(&kbuf1, "{s}layers.{d}.attention.wo.weight", .{ prefix, li }) catch return error.NameTooLong;
        el.wo = try loadErgoLinear(w, ctx, ckpt, t5_ptr, wo_mod, &.{wo_ck}, H, attn_o_in);

        if (!is_moe) {
            // Layer 0 Dense non-gated ReLU^2 FFN (`up [32768, 8192]`, `down [8192, 32768]`)
            const up_mod = std.fmt.bufPrint(&kbuf0, "layers.{d}.feed_forward.up_proj", .{li}) catch return error.NameTooLong;
            var kbuf3: [160]u8 = undefined;
            const up_ck0 = std.fmt.bufPrint(&kbuf1, "{s}layers.{d}.feed_forward.up_proj.weight", .{ prefix, li }) catch return error.NameTooLong;
            const up_ck1 = std.fmt.bufPrint(&kbuf2, "{s}layers.{d}.feed_forward.up.weight", .{ prefix, li }) catch return error.NameTooLong;
            const up_ck2 = std.fmt.bufPrint(&kbuf3, "{s}layers.{d}.feed_forward.w_up.weight", .{ prefix, li }) catch return error.NameTooLong;
            el.dense_up = try loadErgoLinear(w, ctx, ckpt, t5_ptr, up_mod, &.{ up_ck0, up_ck1, up_ck2 }, D0, H);

            const dn_mod = std.fmt.bufPrint(&kbuf0, "layers.{d}.feed_forward.down_proj", .{li}) catch return error.NameTooLong;
            const dn_ck0 = std.fmt.bufPrint(&kbuf1, "{s}layers.{d}.feed_forward.down_proj.weight", .{ prefix, li }) catch return error.NameTooLong;
            const dn_ck1 = std.fmt.bufPrint(&kbuf2, "{s}layers.{d}.feed_forward.down.weight", .{ prefix, li }) catch return error.NameTooLong;
            const dn_ck2 = std.fmt.bufPrint(&kbuf3, "{s}layers.{d}.feed_forward.w_down.weight", .{ prefix, li }) catch return error.NameTooLong;
            el.dense_down = try loadErgoLinear(w, ctx, ckpt, t5_ptr, dn_mod, &.{ dn_ck0, dn_ck1, dn_ck2 }, H, D0);
        } else {
            // Router (`gate_kernel [H, E]` -> TRANSPOSE to `[E, H]` BF16, `router_bias` -> F32)
            const gk_t = getLayerOpt(ckpt, &kbuf0, prefix, li, "feed_forward.gate_kernel") orelse
                try getLayer(ckpt, &kbuf0, prefix, li, "feed_forward.gate_kernel.weight");
            if (gk_t.rank == 2 and gk_t.shape[0] == H and gk_t.shape[1] == E) {
                el.gate_kernel_t = loadErgoTransposedBf16(sbuf, &soff, gk_t, H, E);
            } else {
                el.gate_kernel_t = try copyTensorAsBf16Into(sbuf, &soff, gk_t);
            }
            el.router_bias = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "feed_forward.router_bias"));
            el.expert_output_norm = try copyTensorAsBf16Into(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "feed_forward.expert_output_norm.scale"));
            el.shared_output_norm = try copyAsF32(sbuf, &soff, try getLayer(ckpt, &kbuf0, prefix, li, "feed_forward.shared_expert_output_norm.scale"));

            // Shared expert: TFQ5 [out, in] when present, else BF16 [in, out] transposed on load
            const sup_mod = std.fmt.bufPrint(&kbuf0, "layers.{d}.feed_forward.shared_up_proj", .{li}) catch return error.NameTooLong;
            const sup_ck0 = std.fmt.bufPrint(&kbuf1, "{s}layers.{d}.feed_forward.shared_up_proj", .{ prefix, li }) catch return error.NameTooLong;
            const sup_ck1 = std.fmt.bufPrint(&kbuf2, "{s}layers.{d}.feed_forward.shared_up_proj.weight", .{ prefix, li }) catch return error.NameTooLong;
            el.shared_up = try loadErgoTransposedLinear(w, ctx, ckpt, t5_ptr, sup_mod, &.{ sup_ck0, sup_ck1 }, S, H);

            const sdn_mod = std.fmt.bufPrint(&kbuf0, "layers.{d}.feed_forward.shared_down_proj", .{li}) catch return error.NameTooLong;
            const sdn_ck0 = std.fmt.bufPrint(&kbuf1, "{s}layers.{d}.feed_forward.shared_down_proj", .{ prefix, li }) catch return error.NameTooLong;
            const sdn_ck1 = std.fmt.bufPrint(&kbuf2, "{s}layers.{d}.feed_forward.shared_down_proj.weight", .{ prefix, li }) catch return error.NameTooLong;
            el.shared_down = try loadErgoTransposedLinear(w, ctx, ckpt, t5_ptr, sdn_mod, &.{ sdn_ck0, sdn_ck1 }, H, S);

            // Zero-copy TFQ5 2-projection routed experts (`moe_L{ll}.tffp5`)
            if (t5_ptr) |t5| {
                if (t5.findMoeLayer(li)) |ml| {
                    if (ml.has_gate or ml.num_experts != E or ml.hidden_size != H or ml.moe_inter != c.moe_intermediate_size) {
                        return error.Tfq5BadMoeShard;
                    }
                    el.tfq5_moe = ml;
                }
            }
        }
    }
}

test "loadErgoLinear refuses a BF16 tensor whose shape is not [n, k] before it allocates" {
    const a = std.testing.allocator;
    var raw: [5 * 8 * 4]u8 = @splat(0);
    var ck: st.Checkpoint = .{ .a = a };
    defer ck.tensors.deinit(a);
    const names = [_][]const u8{ "output.weight", "lm_head.weight" };
    // n = 4, k = 8: extra rows, extra columns, transposed, flattened, and an F32 tensor with extra rows.
    const cases = [_]st.Tensor{
        .{ .bytes = raw[0 .. 5 * 8 * 2], .dtype = .bf16, .shape = .{ 5, 8, 0, 0, 0, 0 }, .rank = 2 },
        .{ .bytes = raw[0 .. 4 * 9 * 2], .dtype = .bf16, .shape = .{ 4, 9, 0, 0, 0, 0 }, .rank = 2 },
        .{ .bytes = raw[0 .. 8 * 4 * 2], .dtype = .bf16, .shape = .{ 8, 4, 0, 0, 0, 0 }, .rank = 2 },
        .{ .bytes = raw[0 .. 32 * 2], .dtype = .bf16, .shape = .{ 32, 0, 0, 0, 0, 0 }, .rank = 1 },
        .{ .bytes = raw[0 .. 5 * 8 * 4], .dtype = .f32, .shape = .{ 5, 8, 0, 0, 0, 0 }, .rank = 2 },
    };
    for (cases, 0..) |t, i| {
        try ck.tensors.put(a, names[i % 2], t);
        defer _ = ck.tensors.remove(names[i % 2]);
        try std.testing.expectError(error.InvalidShape, loadErgoLinear(undefined, undefined, &ck, null, "output", &names, 4, 8));
    }
}
