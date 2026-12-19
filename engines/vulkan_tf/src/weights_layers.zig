//! Dense layer loaders: embeddings, linear layers, full and linear attention, short conv.
const weights = @import("weights.zig");
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const st = @import("safetensors.zig");
const std = @import("std");
const EmbedWeight = weights.EmbedWeight;
const FullAttnWeights = weights.FullAttnWeights;
const LinearAttnWeights = weights.LinearAttnWeights;
const LinearWeight = weights.LinearWeight;
const ModelConfig = weights.ModelConfig;
const NormWeight = weights.NormWeight;
const PackContext = weights.PackContext;
const ShortConvLayerWeights = weights.ShortConvLayerWeights;
const WeightArena = weights.WeightArena;
const dequantAffineElem = weights.dequantAffineElem;
const f32ToBf16 = weights.f32ToBf16;
const f32ToF16Bits = weights.f32ToF16Bits;
const gatherRowSubset = weights.gatherRowSubset;
const getLayer = weights.getLayer;
const getLayerOpt = weights.getLayerOpt;
const loadAsF32 = weights.loadAsF32;
const loadNorm = weights.loadNorm;
const loadScaleOrBiasU16 = weights.loadScaleOrBiasU16;
const readScalarF32 = weights.readScalarF32;
const tensorAsScaleU16Bytes = weights.tensorAsScaleU16Bytes;

pub const AffineQuantLayout = struct {
    groups: usize,
    gs: u16,
    words_per_row: usize,
    bits: usize,
    need_sb: usize,
};

pub fn validateAffineQuantGeometry(
    total_n: usize,
    k: usize,
    w_bytes_len: usize,
    s: st.Tensor,
    b: st.Tensor,
) error{ShapeMismatch}!AffineQuantLayout {
    if (total_n == 0 or k == 0) return error.ShapeMismatch;
    if (s.rank == 0 or b.rank == 0) return error.ShapeMismatch;
    const groups = s.shape[s.rank - 1];
    if (groups == 0 or groups > k or (k % groups) != 0) return error.ShapeMismatch;
    const gs_usize = k / groups;
    if (gs_usize > std.math.maxInt(u16)) return error.ShapeMismatch;
    const row_word_bytes = std.math.mul(usize, total_n, 4) catch return error.ShapeMismatch;
    if ((w_bytes_len % row_word_bytes) != 0) return error.ShapeMismatch;
    const words_per_row = w_bytes_len / row_word_bytes;
    const row_bits = std.math.mul(usize, words_per_row, 32) catch return error.ShapeMismatch;
    if ((row_bits % k) != 0) return error.ShapeMismatch;
    const bits = row_bits / k;
    if (bits == 0 or bits >= 32) return error.ShapeMismatch;
    const need_sb = std.math.mul(usize, total_n, groups) catch return error.ShapeMismatch;
    const s_elems = s.checkedElemCount() catch return error.ShapeMismatch;
    const b_elems = b.checkedElemCount() catch return error.ShapeMismatch;
    if (s_elems < need_sb or b_elems < need_sb) return error.ShapeMismatch;
    return .{
        .groups = groups,
        .gs = @intCast(gs_usize),
        .words_per_row = words_per_row,
        .bits = bits,
        .need_sb = need_sb,
    };
}

pub fn dequantAffineToU16(
    a: std.mem.Allocator,
    w_t: st.Tensor,
    s: st.Tensor,
    b: st.Tensor,
    total_n: usize,
    k: usize,
    geom: AffineQuantLayout,
    as_f16: bool,
) ![]u16 {
    const out_elems = std.math.mul(usize, total_n, k) catch return error.ShapeMismatch;
    const need_words = std.math.mul(usize, total_n, geom.words_per_row) catch return error.ShapeMismatch;
    if ((w_t.bytes.len % 4) != 0) return error.ShapeMismatch;
    const words = w_t.asSlice(u32);
    if (words.len < need_words) return error.ShapeMismatch;
    const out = try a.alloc(u16, out_elems);
    for (0..total_n) |r| {
        for (0..k) |col| {
            const val = dequantAffineElem(words, s, b, r, col, k, geom.bits, geom.gs);
            out[r * k + col] = if (as_f16) f32ToF16Bits(val) else f32ToBf16(val);
        }
    }
    return out;
}

pub fn loadEmbed(arena: *WeightArena, ew: st.Tensor, es_opt: ?st.Tensor, eb_opt: ?st.Tensor, vocab: usize, hidden: usize) !EmbedWeight {
    if (ew.rank != 0 and ew.shape[0] != vocab) return error.ShapeMismatch;
    if (es_opt != null and eb_opt != null) {
        const es = es_opt.?;
        const eb = eb_opt.?;
        const geom = try validateAffineQuantGeometry(vocab, hidden, ew.bytes.len, es, eb);

        if ((geom.bits == 4 or geom.bits == 8) and geom.gs == 64 and (es.dtype == .bf16 or es.dtype == .f16) and es.dtype == eb.dtype) {
            const is_bf16 = (es.dtype == .bf16);
            const mode: kops.EmbedMode = if (geom.bits == 4)
                (if (is_bf16) .q4_g64_bf16 else .q4_g64_f16)
            else
                (if (is_bf16) .q8_g64_bf16 else .q8_g64_f16);
            return .{
                .codes = try arena.uploadRaw(ew.bytes),
                .scales = try arena.uploadRaw(es.bytes),
                .biases = try arena.uploadRaw(eb.bytes),
                .mode = mode,
            };
        }

        const out = try dequantAffineToU16(arena.a, ew, es, eb, vocab, hidden, geom, false);
        defer arena.a.free(out);
        return .{
            .codes = try arena.uploadBytes(std.mem.sliceAsBytes(out)),
            .mode = .bf16,
        };
    }

    const want_elems = std.math.mul(usize, vocab, hidden) catch return error.ShapeMismatch;
    if (ew.elemCount() != want_elems) return error.ShapeMismatch;
    if (ew.dtype == .bf16) return .{ .codes = try arena.uploadRaw(ew.bytes), .mode = .bf16 };
    if (ew.dtype == .f16) return .{ .codes = try arena.uploadRaw(ew.bytes), .mode = .f16 };
    if (ew.dtype == .f32) {
        const n = ew.elemCount();
        const tmp = try arena.a.alloc(u16, n);
        defer arena.a.free(tmp);
        const src = ew.asSlice(f32);
        for (0..n) |i| tmp[i] = f32ToBf16(src[i]);
        return .{ .codes = try arena.uploadBytes(std.mem.sliceAsBytes(tmp)), .mode = .bf16 };
    }
    return error.UnsupportedDType;
}

pub fn loadLinearFromTensors(
    arena: *WeightArena,
    pctx: *PackContext,
    canon_key: []const u8,
    w_t: st.Tensor,
    s_opt: ?st.Tensor,
    b_opt: ?st.Tensor,
    expected_n: usize,
    expected_k: usize,
) !LinearWeight {
    if (w_t.rank != 0 and w_t.shape[0] != expected_n) return error.ShapeMismatch;
    const n: u32 = @intCast(expected_n);
    const k: u32 = @intCast(expected_k);

    if (pctx.allow_pack and canon_key.len > 0) {
        if (pctx.findCachedQk4(canon_key, expected_n, expected_k)) |ref| {
            return .{
                .kind = .qk4,
                .w = ref,
                .n = n,
                .k = k,
                .group_size = 64,
                .scale_is_bf16 = false,
                .bits = 4,
            };
        }
    }

    if (s_opt != null and b_opt != null) {
        const s = s_opt.?;
        const b = b_opt.?;
        const geom = try validateAffineQuantGeometry(expected_n, expected_k, w_t.bytes.len, s, b);

        // Auto-pack 4-bit g64/g128 weights with K % 256 == 0 into 144-byte qk4_256 tiles on GPU.
        if (pctx.allow_pack and geom.bits == 4 and (geom.gs == 64 or geom.gs == 128) and (expected_k % kpack.QK4_TILE_ELEMS) == 0) {
            const sc = try tensorAsScaleU16Bytes(arena.a, s);
            defer if (sc.owned) |ow| arena.a.free(ow);
            const bi = try tensorAsScaleU16Bytes(arena.a, b);
            defer if (bi.owned) |ow| arena.a.free(ow);
            if (sc.is_bf16 == bi.is_bf16) {
                const ref = try pctx.packQ4BytesToQk4(arena, canon_key, w_t.bytes, sc.bytes, bi.bytes, expected_n, expected_k, geom.gs, sc.is_bf16);
                return .{
                    .kind = .qk4,
                    .w = ref,
                    .n = n,
                    .k = k,
                    .group_size = 64,
                    .scale_is_bf16 = false,
                    .bits = 4,
                };
            }
        }

        const sb_same_fmt = (s.dtype != .f16) == (b.dtype != .f16);
        if ((geom.bits == 4 or geom.bits == 8) and (geom.gs == 32 or geom.gs == 64 or geom.gs == 128) and sb_same_fmt) {
            const s_up = try loadScaleOrBiasU16(arena, s);
            const b_up = try loadScaleOrBiasU16(arena, b);
            return .{
                .kind = if (geom.bits == 4) .q4 else .q8,
                .w = try arena.uploadRaw(w_t.bytes),
                .scales = s_up.ref,
                .biases = b_up.ref,
                .n = n,
                .k = k,
                .group_size = geom.gs,
                .scale_is_bf16 = s_up.is_bf16,
                .bits = @intCast(geom.bits),
            };
        }

        const out = try dequantAffineToU16(arena.a, w_t, s, b, expected_n, expected_k, geom, true);
        defer arena.a.free(out);
        return .{
            .kind = .f16,
            .w = try arena.uploadBytes(std.mem.sliceAsBytes(out)),
            .n = n,
            .k = k,
        };
    }

    const want_elems = std.math.mul(usize, expected_n, expected_k) catch return error.ShapeMismatch;
    if (w_t.elemCount() != want_elems) return error.ShapeMismatch;
    if (w_t.dtype == .f16) return .{ .kind = .f16, .w = try arena.uploadRaw(w_t.bytes), .n = n, .k = k };
    if (w_t.dtype == .bf16) return .{ .kind = .bf16, .w = try arena.uploadRaw(w_t.bytes), .n = n, .k = k };
    if (w_t.dtype == .f32) {
        const elems = w_t.elemCount();
        const tmp = try arena.a.alloc(u16, elems);
        defer arena.a.free(tmp);
        const src = w_t.asSlice(f32);
        for (0..elems) |i| tmp[i] = f32ToF16Bits(src[i]);
        return .{ .kind = .f16, .w = try arena.uploadBytes(std.mem.sliceAsBytes(tmp)), .n = n, .k = k };
    }
    return error.UnsupportedDType;
}

pub fn loadLinearLayer(
    arena: *WeightArena,
    pctx: *PackContext,
    ckpt: *const st.Checkpoint,
    prefix: []const u8,
    li: usize,
    mod: []const u8,
    expected_n: usize,
    expected_k: usize,
) !LinearWeight {
    var kb: [160]u8 = undefined;
    const canon = std.fmt.bufPrint(&kb, "layers.{d}.{s}", .{ li, mod }) catch return error.NameTooLong;
    if (pctx.findTfq5(canon, expected_n, expected_k)) |tl| return tl;
    if (pctx.findTfq3(canon, expected_n, expected_k)) |tl| return tl;
    if (pctx.allow_pack) {
        if (pctx.findCachedQk4(canon, expected_n, expected_k)) |ref| {
            return .{
                .kind = .qk4,
                .w = ref,
                .n = @intCast(expected_n),
                .k = @intCast(expected_k),
                .group_size = 64,
                .scale_is_bf16 = false,
                .bits = 4,
            };
        }
    }

    var b0: [160]u8 = undefined;
    var b1: [160]u8 = undefined;
    var b2: [160]u8 = undefined;
    const w_t = try ckpt.get(std.fmt.bufPrint(&b0, "{s}layers.{d}.{s}.weight", .{ prefix, li, mod }) catch return error.NameTooLong);
    const s_opt = ckpt.getOptional(std.fmt.bufPrint(&b1, "{s}layers.{d}.{s}.scales", .{ prefix, li, mod }) catch return error.NameTooLong);
    const b_opt = ckpt.getOptional(std.fmt.bufPrint(&b2, "{s}layers.{d}.{s}.biases", .{ prefix, li, mod }) catch return error.NameTooLong);
    return loadLinearFromTensors(arena, pctx, canon, w_t, s_opt, b_opt, expected_n, expected_k);
}

/// A present bias is added across its linear's output rows on the device: it must hold exactly that many values.
fn requireBiasRows(ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, names: []const []const u8, rows: []const usize) !void {
    var nb: [160]u8 = undefined;
    for (names, rows) |name, n| {
        const t = getLayerOpt(ckpt, &nb, prefix, li, name) orelse continue;
        if ((t.checkedElemCount() catch return error.ShapeMismatch) != n) return error.ShapeMismatch;
    }
}

pub fn loadFullAttnLayer(arena: *WeightArena, pctx: *PackContext, ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig) !FullAttnWeights {
    var nb: [160]u8 = undefined;
    const l_q_out = c.layerQProjOut(li);
    const l_kv_out = c.layerKvProjOut(li);
    const l_o_k = c.num_heads * c.layerHeadDim(li);
    try requireBiasRows(ckpt, prefix, li, &.{ "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias" }, &.{ l_q_out, l_kv_out, l_kv_out });

    const q_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.q_proj", l_q_out, c.hidden_size);
    const k_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.k_proj", l_kv_out, c.hidden_size);
    const v_proj: ?LinearWeight = if (c.layer_k_eq_v[li])
        null
    else
        try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.v_proj", l_kv_out, c.hidden_size);

    const o_sub: []const u8 = if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.out_proj.weight") != null or pctx.hasTfq3Layer(li, "self_attn.out_proj", c.hidden_size, l_o_k))
        "self_attn.out_proj"
    else
        "self_attn.o_proj";
    const o_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, o_sub, c.hidden_size, l_o_k);

    var q_bias: ?NormWeight = null;
    var k_bias: ?NormWeight = null;
    var v_bias: ?NormWeight = null;
    if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.q_proj.bias")) |qb| q_bias = try loadNorm(arena, qb);
    if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.k_proj.bias")) |kb| k_bias = try loadNorm(arena, kb);
    if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.v_proj.bias")) |vb| v_bias = try loadNorm(arena, vb);

    var q_norm: ?NormWeight = null;
    var k_norm: ?NormWeight = null;
    if (c.has_qk_norm) {
        if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.q_norm.weight") orelse getLayerOpt(ckpt, &nb, prefix, li, "self_attn.q_layernorm.weight")) |qn| {
            q_norm = try loadNorm(arena, qn);
        }
        if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.k_norm.weight") orelse getLayerOpt(ckpt, &nb, prefix, li, "self_attn.k_layernorm.weight")) |kn| {
            k_norm = try loadNorm(arena, kn);
        }
    }

    return .{
        .q_proj = q_proj,
        .k_proj = k_proj,
        .v_proj = v_proj,
        .o_proj = o_proj,
        .q_bias = q_bias,
        .k_bias = k_bias,
        .v_bias = v_bias,
        .q_norm = q_norm,
        .k_norm = k_norm,
    };
}

pub fn splitLinearByRows(
    arena: *WeightArena,
    pctx: *PackContext,
    canon_key: []const u8,
    w_t: st.Tensor,
    s_opt: ?st.Tensor,
    b_opt: ?st.Tensor,
    total_n: usize,
    k: usize,
    rows: []const usize,
) !LinearWeight {
    const w_row_bytes = w_t.bytes.len / total_n;
    const w_sub = try gatherRowSubset(arena.a, w_t.bytes, w_row_bytes, rows);
    defer arena.a.free(w_sub);
    var sub_w_t = w_t;
    sub_w_t.bytes = w_sub;
    sub_w_t.shape[0] = rows.len;

    if (s_opt != null and b_opt != null) {
        const s = s_opt.?;
        const b = b_opt.?;
        const s_row_bytes = s.bytes.len / total_n;
        const b_row_bytes = b.bytes.len / total_n;
        const s_sub = try gatherRowSubset(arena.a, s.bytes, s_row_bytes, rows);
        defer arena.a.free(s_sub);
        const b_sub = try gatherRowSubset(arena.a, b.bytes, b_row_bytes, rows);
        defer arena.a.free(b_sub);
        var sub_s = s;
        sub_s.bytes = s_sub;
        sub_s.shape[0] = rows.len;
        var sub_b = b;
        sub_b.bytes = b_sub;
        sub_b.shape[0] = rows.len;
        return loadLinearFromTensors(arena, pctx, canon_key, sub_w_t, sub_s, sub_b, rows.len, k);
    }
    return loadLinearFromTensors(arena, pctx, canon_key, sub_w_t, null, null, rows.len, k);
}

pub fn loadLinearAttnLayer(arena: *WeightArena, pctx: *PackContext, ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig) !LinearAttnWeights {
    var nb: [160]u8 = undefined;
    const qkv_dim = c.gdnQkvDim();
    const val_dim = c.gdnValDim();
    const nv = c.gdn_v_heads;
    const nk = c.gdn_k_heads;
    const dk = c.gdn_k_dim;
    const dv = c.gdn_v_dim;
    // The conv kernel reads four taps per qkv channel; A_log and dt_bias one per value head; the norm dv values.
    try requireBiasRows(ckpt, prefix, li, &.{ "linear_attn.conv1d.weight", "linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.norm.weight" }, &.{ qkv_dim * 4, nv, nv, dv });

    var in_proj_qkv: LinearWeight = undefined;
    var in_proj_z: LinearWeight = undefined;
    var in_proj_a: LinearWeight = undefined;
    var in_proj_b: LinearWeight = undefined;

    const has_split_qkv = (getLayerOpt(ckpt, &nb, prefix, li, "linear_attn.in_proj_qkv.weight") != null) or
        pctx.hasTfq3Layer(li, "linear_attn.in_proj_qkv", qkv_dim, c.hidden_size);

    if (has_split_qkv) {
        in_proj_qkv = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "linear_attn.in_proj_qkv", qkv_dim, c.hidden_size);
        in_proj_z = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "linear_attn.in_proj_z", val_dim, c.hidden_size);
        in_proj_a = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "linear_attn.in_proj_a", nv, c.hidden_size);
        in_proj_b = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "linear_attn.in_proj_b", nv, c.hidden_size);
    } else {
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        var b2: [160]u8 = undefined;
        var kb: [160]u8 = undefined;
        const qkvz_w = try ckpt.get(std.fmt.bufPrint(&b0, "{s}layers.{d}.linear_attn.in_proj_qkvz.weight", .{ prefix, li }) catch return error.NameTooLong);
        const qkvz_s = ckpt.getOptional(std.fmt.bufPrint(&b1, "{s}layers.{d}.linear_attn.in_proj_qkvz.scales", .{ prefix, li }) catch return error.NameTooLong);
        const qkvz_b = ckpt.getOptional(std.fmt.bufPrint(&b2, "{s}layers.{d}.linear_attn.in_proj_qkvz.biases", .{ prefix, li }) catch return error.NameTooLong);

        const v_per_k = nv / nk;
        const grp_w = 2 * dk + 2 * v_per_k * dv;
        const total_qkvz = qkv_dim + val_dim;

        const qkv_rows = try arena.a.alloc(usize, qkv_dim);
        defer arena.a.free(qkv_rows);
        const z_rows = try arena.a.alloc(usize, val_dim);
        defer arena.a.free(z_rows);

        const k_base_out = nk * dk;
        const v_base_out = 2 * nk * dk;
        for (0..nk) |kh| {
            const g0 = kh * grp_w;
            for (0..dk) |d| {
                qkv_rows[kh * dk + d] = g0 + d;
                qkv_rows[k_base_out + kh * dk + d] = g0 + dk + d;
            }
            for (0..(v_per_k * dv)) |d| {
                qkv_rows[v_base_out + kh * v_per_k * dv + d] = g0 + 2 * dk + d;
                z_rows[kh * v_per_k * dv + d] = g0 + 2 * dk + v_per_k * dv + d;
            }
        }
        in_proj_qkv = try splitLinearByRows(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.linear_attn.in_proj_qkv", .{li}) catch "", qkvz_w, qkvz_s, qkvz_b, total_qkvz, c.hidden_size, qkv_rows);
        in_proj_z = try splitLinearByRows(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.linear_attn.in_proj_z", .{li}) catch "", qkvz_w, qkvz_s, qkvz_b, total_qkvz, c.hidden_size, z_rows);

        const ba_w = try ckpt.get(std.fmt.bufPrint(&b0, "{s}layers.{d}.linear_attn.in_proj_ba.weight", .{ prefix, li }) catch return error.NameTooLong);
        const ba_s = ckpt.getOptional(std.fmt.bufPrint(&b1, "{s}layers.{d}.linear_attn.in_proj_ba.scales", .{ prefix, li }) catch return error.NameTooLong);
        const ba_b = ckpt.getOptional(std.fmt.bufPrint(&b2, "{s}layers.{d}.linear_attn.in_proj_ba.biases", .{ prefix, li }) catch return error.NameTooLong);
        const b_rows = try arena.a.alloc(usize, nv);
        defer arena.a.free(b_rows);
        const a_rows = try arena.a.alloc(usize, nv);
        defer arena.a.free(a_rows);
        for (0..nk) |kh| {
            const g0 = kh * 2 * v_per_k;
            for (0..v_per_k) |vi| {
                b_rows[kh * v_per_k + vi] = g0 + vi;
                a_rows[kh * v_per_k + vi] = g0 + v_per_k + vi;
            }
        }
        in_proj_b = try splitLinearByRows(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.linear_attn.in_proj_b", .{li}) catch "", ba_w, ba_s, ba_b, 2 * nv, c.hidden_size, b_rows);
        in_proj_a = try splitLinearByRows(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.linear_attn.in_proj_a", .{li}) catch "", ba_w, ba_s, ba_b, 2 * nv, c.hidden_size, a_rows);
    }

    const out_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "linear_attn.out_proj", c.hidden_size, val_dim);
    const cw = try getLayer(ckpt, &nb, prefix, li, "linear_attn.conv1d.weight");
    const al = try getLayer(ckpt, &nb, prefix, li, "linear_attn.A_log");
    const dtb = try getLayer(ckpt, &nb, prefix, li, "linear_attn.dt_bias");
    const gn = try getLayer(ckpt, &nb, prefix, li, "linear_attn.norm.weight");

    return .{
        .in_proj_qkv = in_proj_qkv,
        .in_proj_z = in_proj_z,
        .in_proj_a = in_proj_a,
        .in_proj_b = in_proj_b,
        .out_proj = out_proj,
        .conv_weight = try loadNorm(arena, cw),
        .a_log = try loadAsF32(arena, al),
        .dt_bias = try loadNorm(arena, dtb),
        .gdn_norm = try loadNorm(arena, gn),
    };
}

pub fn loadShortConvLayer(arena: *WeightArena, pctx: *PackContext, ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig) !ShortConvLayerWeights {
    var nb: [160]u8 = undefined;
    try requireBiasRows(ckpt, prefix, li, &.{ "conv.in_proj.bias", "conv.conv.bias", "conv.out_proj.bias" }, &.{ 3 * c.hidden_size, c.hidden_size, c.hidden_size });
    const cw = try getLayer(ckpt, &nb, prefix, li, "conv.conv.weight");
    const need_cw = std.math.mul(usize, c.hidden_size, c.conv_l_cache) catch return error.ShapeMismatch;
    if ((cw.checkedElemCount() catch return error.ShapeMismatch) != need_cw) return error.ShapeMismatch;
    if (cw.dtype != .bf16 and cw.dtype != .f16 and cw.dtype != .f32) return error.UnsupportedDType;
    const need_cw_bytes = std.math.mul(usize, need_cw, cw.dtype.byteSize()) catch return error.ShapeMismatch;
    if (cw.bytes.len != need_cw_bytes) return error.ShapeMismatch;

    var out = ShortConvLayerWeights{};
    out.in_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "conv.in_proj", 3 * c.hidden_size, c.hidden_size);
    out.out_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "conv.out_proj", c.hidden_size, c.hidden_size);

    if (cw.rank >= 2 and cw.shape[0] == c.conv_l_cache and cw.shape[cw.rank - 1] == c.hidden_size and c.conv_l_cache != c.hidden_size) {
        const tmp = try arena.a.alloc(u16, c.hidden_size * c.conv_l_cache);
        defer arena.a.free(tmp);
        for (0..c.hidden_size) |ch| {
            for (0..c.conv_l_cache) |k| {
                tmp[ch * c.conv_l_cache + k] = f32ToBf16(readScalarF32(cw, k * c.hidden_size + ch));
            }
        }
        out.conv_weight = .{ .ref = try arena.uploadBytes(std.mem.sliceAsBytes(tmp)), .dtype = .bf16 };
    } else {
        out.conv_weight = try loadNorm(arena, cw);
    }

    if (getLayerOpt(ckpt, &nb, prefix, li, "conv.in_proj.bias")) |ib| out.in_bias = try loadNorm(arena, ib);
    if (getLayerOpt(ckpt, &nb, prefix, li, "conv.conv.bias")) |cb| out.conv_bias = try loadNorm(arena, cb);
    if (getLayerOpt(ckpt, &nb, prefix, li, "conv.out_proj.bias")) |ob| out.out_bias = try loadNorm(arena, ob);
    return out;
}

const test_raw: [512]u8 = @splat(0);

fn putTestBias(ck: *st.Checkpoint, key: []const u8, dt: st.DType, len: usize) !void {
    try ck.tensors.put(ck.a, key, .{ .bytes = test_raw[0 .. len * dt.byteSize()], .dtype = dt, .shape = .{ len, 0, 0, 0, 0, 0 }, .rank = 1 });
}

test "attention and short-conv loaders refuse a bias that does not match its linear's output rows before loading" {
    var ck: st.Checkpoint = .{ .a = std.testing.allocator };
    defer ck.tensors.deinit(ck.a);
    // hidden 16, 4 query heads and 2 KV heads of 8: q_proj is 32 rows (64 with the output gate) and k/v_proj 16.
    var c: ModelConfig = .{ .hidden_size = 16, .intermediate_size = 32, .num_layers = 1, .vocab_size = 8, .num_heads = 4, .num_kv_heads = 2, .head_dim = 8, .rms_eps = 1e-6, .rope_dims = 8, .rope_theta = 1e4, .attn_output_gate = false };
    const Bad = struct { key: []const u8, dt: st.DType = .bf16, len: usize, gate: bool = false };
    const attn = [_]Bad{
        .{ .key = "m.layers.0.self_attn.q_proj.bias", .len = 16 },
        .{ .key = "m.layers.0.self_attn.q_proj.bias", .dt = .f32, .len = 64 },
        .{ .key = "m.layers.0.self_attn.q_proj.bias", .len = 32, .gate = true },
        .{ .key = "m.layers.0.self_attn.k_proj.bias", .len = 8 },
        .{ .key = "m.layers.0.self_attn.v_proj.bias", .dt = .f16, .len = 32 },
    };
    for (attn) |b| {
        c.attn_output_gate = b.gate;
        ck.tensors.clearRetainingCapacity();
        try putTestBias(&ck, b.key, b.dt, b.len);
        try std.testing.expectError(error.ShapeMismatch, loadFullAttnLayer(undefined, undefined, &ck, "m.", 0, c));
    }
    const conv = [_]Bad{
        .{ .key = "m.layers.0.conv.in_proj.bias", .len = 16 },
        .{ .key = "m.layers.0.conv.conv.bias", .len = 8 },
        .{ .key = "m.layers.0.conv.out_proj.bias", .dt = .f32, .len = 48 },
    };
    for (conv) |b| {
        ck.tensors.clearRetainingCapacity();
        try putTestBias(&ck, b.key, b.dt, b.len);
        try std.testing.expectError(error.ShapeMismatch, loadShortConvLayer(undefined, undefined, &ck, "m.", 0, c));
    }
}

test "requireBiasRows accepts absent biases and biases of exactly their rows" {
    var ck: st.Checkpoint = .{ .a = std.testing.allocator };
    defer ck.tensors.deinit(ck.a);
    const names = [_][]const u8{ "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias" };
    try requireBiasRows(&ck, "m.", 0, &names, &.{ 32, 16, 16 });
    try putTestBias(&ck, "m.layers.0.self_attn.q_proj.bias", .bf16, 32);
    try putTestBias(&ck, "m.layers.0.self_attn.v_proj.bias", .f32, 16);
    try requireBiasRows(&ck, "m.", 0, &names, &.{ 32, 16, 16 });
}

test "linear attention loader refuses conv, A_log, dt_bias and norm vectors that miss their kernel widths" {
    var ck: st.Checkpoint = .{ .a = std.testing.allocator };
    defer ck.tensors.deinit(ck.a);
    var pctx: PackContext = .{ .a = std.testing.allocator, .ctx = undefined, .allow_pack = false, .writer = undefined };
    // One key head and two value heads of 4: qkv is 16 channels of 4 taps, A_log and dt_bias 2 and the norm 4.
    const c: ModelConfig = .{ .hidden_size = 16, .intermediate_size = 32, .num_layers = 1, .vocab_size = 8, .num_heads = 4, .num_kv_heads = 2, .head_dim = 8, .rms_eps = 1e-6, .rope_dims = 8, .rope_theta = 1e4, .gdn_k_heads = 1, .gdn_v_heads = 2, .gdn_k_dim = 4, .gdn_v_dim = 4 };
    const Vec = struct { key: []const u8, dt: st.DType = .bf16, len: usize };
    const good = [_]Vec{
        .{ .key = "m.layers.0.linear_attn.conv1d.weight", .len = 64 },
        .{ .key = "m.layers.0.linear_attn.A_log", .dt = .f32, .len = 2 },
        .{ .key = "m.layers.0.linear_attn.dt_bias", .len = 2 },
        .{ .key = "m.layers.0.linear_attn.norm.weight", .dt = .f16, .len = 4 },
    };
    const bad = [_]Vec{
        .{ .key = "m.layers.0.linear_attn.conv1d.weight", .len = 48 },
        .{ .key = "m.layers.0.linear_attn.conv1d.weight", .dt = .f32, .len = 16 },
        .{ .key = "m.layers.0.linear_attn.A_log", .dt = .f32, .len = 1 },
        .{ .key = "m.layers.0.linear_attn.dt_bias", .len = 4 },
        .{ .key = "m.layers.0.linear_attn.norm.weight", .dt = .f16, .len = 8 },
    };
    for (bad) |b| {
        ck.tensors.clearRetainingCapacity();
        for (good) |g| try putTestBias(&ck, g.key, g.dt, g.len);
        try putTestBias(&ck, b.key, b.dt, b.len);
        try std.testing.expectError(error.ShapeMismatch, loadLinearAttnLayer(undefined, &pctx, &ck, "m.", 0, c));
    }
    ck.tensors.clearRetainingCapacity();
    for (good) |g| try putTestBias(&ck, g.key, g.dt, g.len);
    try std.testing.expectError(error.MissingTensor, loadLinearAttnLayer(undefined, &pctx, &ck, "m.", 0, c));
}
