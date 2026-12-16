//! GGUF layer loaders: linear, full attention, stacked experts and MoE layers.
const weights = @import("weights.zig");
const gguf = @import("gguf.zig");
const kpack = @import("kernels_pack.zig");
const std = @import("std");
const FullAttnWeights = weights.FullAttnWeights;
const LinearWeight = weights.LinearWeight;
const ModelConfig = weights.ModelConfig;
const MoeWeights = weights.MoeWeights;
const NormWeight = weights.NormWeight;
const PackContext = weights.PackContext;
const StackedExpertWeight = weights.StackedExpertWeight;
const WeightArena = weights.WeightArena;
const f32ToBf16 = weights.f32ToBf16;
const isQuantizedGgmlType = weights.isQuantizedGgmlType;
const loadGgufNorm = weights.loadGgufNorm;

pub fn loadGgufLinear(
    arena: *WeightArena,
    pctx: *PackContext,
    gf: *gguf.GgufFile,
    canon_key: []const u8,
    gguf_name: []const u8,
    expected_n: usize,
    expected_k: usize,
) !LinearWeight {
    const t = gf.getTensor(gguf_name) orelse return error.MissingTensor;
    if (t.dims[0] != expected_k or t.rowCount() != expected_n) return error.ShapeMismatch;

    const n: u32 = @intCast(expected_n);
    const k: u32 = @intCast(expected_k);
    if (pctx.allow_pack and isQuantizedGgmlType(t.ggml_type) and (expected_k % kpack.QK4_TILE_ELEMS) == 0) {
        if (canon_key.len > 0) {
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
        const buf = try arena.a.alloc(u8, gguf.qk4_256ByteSize(expected_n, expected_k));
        defer arena.a.free(buf);
        try gf.packTensorToQk4_256(arena.a, t, buf);
        const ref = try arena.uploadBytes(buf);
        pctx.packed_count += 1;
        pctx.recordCacheBytes(canon_key, expected_n, expected_k, buf);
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

    const f16_vals = try gf.readTensorAsF16(arena.a, t);
    defer arena.a.free(f16_vals);
    const ref = try arena.uploadBytes(std.mem.sliceAsBytes(f16_vals));
    return .{
        .kind = .f16,
        .w = ref,
        .n = n,
        .k = k,
    };
}

/// A present bias is added across its linear's output rows on the device: it must hold exactly that many values.
fn requireGgufBiasRows(gf: *const gguf.GgufFile, li: usize, names: []const []const u8, rows: []const usize) !void {
    var nb: [160]u8 = undefined;
    for (names, rows) |name, n| {
        const t = gf.getTensor(std.fmt.bufPrint(&nb, "blk.{d}.{s}", .{ li, name }) catch return error.NameTooLong) orelse continue;
        if ((t.elemCountChecked() orelse return error.ShapeMismatch) != n) return error.ShapeMismatch;
    }
}

pub fn loadGgufFullAttnLayer(
    arena: *WeightArena,
    pctx: *PackContext,
    gf: *gguf.GgufFile,
    li: usize,
    c: ModelConfig,
) !FullAttnWeights {
    var nb: [160]u8 = undefined;
    var kb: [160]u8 = undefined;
    const l_q_out = c.layerQProjOut(li);
    const l_kv_out = c.layerKvProjOut(li);
    const l_o_k = c.num_heads * c.layerHeadDim(li);
    try requireGgufBiasRows(gf, li, &.{ "attn_q.bias", "attn_k.bias", "attn_v.bias" }, &.{ l_q_out, l_kv_out, l_kv_out });

    const q_proj = try loadGgufLinear(
        arena,
        pctx,
        gf,
        std.fmt.bufPrint(&kb, "layers.{d}.self_attn.q_proj", .{li}) catch return error.NameTooLong,
        std.fmt.bufPrint(&nb, "blk.{d}.attn_q.weight", .{li}) catch return error.NameTooLong,
        l_q_out,
        c.hidden_size,
    );
    const k_proj = try loadGgufLinear(
        arena,
        pctx,
        gf,
        std.fmt.bufPrint(&kb, "layers.{d}.self_attn.k_proj", .{li}) catch return error.NameTooLong,
        std.fmt.bufPrint(&nb, "blk.{d}.attn_k.weight", .{li}) catch return error.NameTooLong,
        l_kv_out,
        c.hidden_size,
    );
    const v_proj: ?LinearWeight = if (c.layer_k_eq_v[li])
        null
    else
        try loadGgufLinear(
            arena,
            pctx,
            gf,
            std.fmt.bufPrint(&kb, "layers.{d}.self_attn.v_proj", .{li}) catch return error.NameTooLong,
            std.fmt.bufPrint(&nb, "blk.{d}.attn_v.weight", .{li}) catch return error.NameTooLong,
            l_kv_out,
            c.hidden_size,
        );
    const o_proj = try loadGgufLinear(
        arena,
        pctx,
        gf,
        std.fmt.bufPrint(&kb, "layers.{d}.self_attn.o_proj", .{li}) catch return error.NameTooLong,
        std.fmt.bufPrint(&nb, "blk.{d}.attn_output.weight", .{li}) catch return error.NameTooLong,
        c.hidden_size,
        l_o_k,
    );

    var q_bias: ?NormWeight = null;
    var k_bias: ?NormWeight = null;
    var v_bias: ?NormWeight = null;
    const qb_name = std.fmt.bufPrint(&nb, "blk.{d}.attn_q.bias", .{li}) catch return error.NameTooLong;
    if (gf.getTensor(qb_name) != null) q_bias = try loadGgufNorm(arena, gf, qb_name);
    const kb_name = std.fmt.bufPrint(&nb, "blk.{d}.attn_k.bias", .{li}) catch return error.NameTooLong;
    if (gf.getTensor(kb_name) != null) k_bias = try loadGgufNorm(arena, gf, kb_name);
    const vb_name = std.fmt.bufPrint(&nb, "blk.{d}.attn_v.bias", .{li}) catch return error.NameTooLong;
    if (gf.getTensor(vb_name) != null) v_bias = try loadGgufNorm(arena, gf, vb_name);

    var q_norm: ?NormWeight = null;
    var k_norm: ?NormWeight = null;
    const qn_name = std.fmt.bufPrint(&nb, "blk.{d}.attn_q_norm.weight", .{li}) catch return error.NameTooLong;
    if (gf.getTensor(qn_name) != null) q_norm = try loadGgufNorm(arena, gf, qn_name);
    const kn_name = std.fmt.bufPrint(&nb, "blk.{d}.attn_k_norm.weight", .{li}) catch return error.NameTooLong;
    if (gf.getTensor(kn_name) != null) k_norm = try loadGgufNorm(arena, gf, kn_name);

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

pub fn loadGgufStackedExpert(
    arena: *WeightArena,
    pctx: *PackContext,
    gf: *gguf.GgufFile,
    canon_key: []const u8,
    li: usize,
    exp_kind: []const u8,
    n_experts: usize,
    expected_n: usize,
    expected_k: usize,
) !StackedExpertWeight {
    if (n_experts == 0) return error.ShapeMismatch;
    const total_n = n_experts * expected_n;
    var nb: [160]u8 = undefined;
    const stacked_name = std.fmt.bufPrint(&nb, "blk.{d}.ffn_{s}_exps.weight", .{ li, exp_kind }) catch return error.NameTooLong;

    if (gf.getTensor(stacked_name)) |t| {
        if (t.dims[0] != expected_k or t.rowCount() != total_n) return error.ShapeMismatch;
        if (pctx.allow_pack and isQuantizedGgmlType(t.ggml_type) and (expected_k % kpack.QK4_TILE_ELEMS) == 0) {
            if (canon_key.len > 0) {
                if (pctx.findCachedQk4(canon_key, total_n, expected_k)) |ref| {
                    return .{
                        .storage = .qk4,
                        .w = ref,
                        .n_experts = @intCast(n_experts),
                        .n = @intCast(expected_n),
                        .k = @intCast(expected_k),
                        .group_size = 64,
                        .scale_is_bf16 = false,
                    };
                }
            }
            const buf = try arena.a.alloc(u8, gguf.qk4_256ByteSize(total_n, expected_k));
            defer arena.a.free(buf);
            try gf.packTensorToQk4_256(arena.a, t, buf);
            const ref = try arena.uploadBytes(buf);
            pctx.packed_count += 1;
            pctx.recordCacheBytes(canon_key, total_n, expected_k, buf);
            return .{
                .storage = .qk4,
                .w = ref,
                .n_experts = @intCast(n_experts),
                .n = @intCast(expected_n),
                .k = @intCast(expected_k),
                .group_size = 64,
                .scale_is_bf16 = false,
            };
        }

        const f32_vals = try gf.readTensorAsF32(arena.a, t);
        defer arena.a.free(f32_vals);
        const bf16_vals = try arena.a.alloc(u16, f32_vals.len);
        defer arena.a.free(bf16_vals);
        for (f32_vals, 0..) |v, i| bf16_vals[i] = f32ToBf16(v);
        return .{
            .storage = .bf16,
            .w = try arena.uploadBytes(std.mem.sliceAsBytes(bf16_vals)),
            .n_experts = @intCast(n_experts),
            .n = @intCast(expected_n),
            .k = @intCast(expected_k),
        };
    }

    var all_quant = true;
    for (0..n_experts) |e| {
        const ename = std.fmt.bufPrint(&nb, "blk.{d}.ffn_{s}.{d}.weight", .{ li, exp_kind, e }) catch return error.NameTooLong;
        const te = gf.getTensor(ename) orelse return error.MissingTensor;
        if (te.dims[0] != expected_k or te.rowCount() != expected_n) return error.ShapeMismatch;
        if (!isQuantizedGgmlType(te.ggml_type)) all_quant = false;
    }

    if (pctx.allow_pack and all_quant and (expected_k % kpack.QK4_TILE_ELEMS) == 0) {
        if (canon_key.len > 0) {
            if (pctx.findCachedQk4(canon_key, total_n, expected_k)) |ref| {
                return .{
                    .storage = .qk4,
                    .w = ref,
                    .n_experts = @intCast(n_experts),
                    .n = @intCast(expected_n),
                    .k = @intCast(expected_k),
                    .group_size = 64,
                    .scale_is_bf16 = false,
                };
            }
        }
        const exp_bytes = gguf.qk4_256ByteSize(expected_n, expected_k);
        const buf = try arena.a.alloc(u8, n_experts * exp_bytes);
        defer arena.a.free(buf);
        for (0..n_experts) |e| {
            const ename = std.fmt.bufPrint(&nb, "blk.{d}.ffn_{s}.{d}.weight", .{ li, exp_kind, e }) catch return error.NameTooLong;
            const te = gf.getTensor(ename) orelse return error.MissingTensor;
            try gf.packTensorToQk4_256(arena.a, te, buf[e * exp_bytes ..][0..exp_bytes]);
        }
        const ref = try arena.uploadBytes(buf);
        pctx.packed_count += 1;
        pctx.recordCacheBytes(canon_key, total_n, expected_k, buf);
        return .{
            .storage = .qk4,
            .w = ref,
            .n_experts = @intCast(n_experts),
            .n = @intCast(expected_n),
            .k = @intCast(expected_k),
            .group_size = 64,
            .scale_is_bf16 = false,
        };
    }

    const exp_elems = expected_n * expected_k;
    const bf16_vals = try arena.a.alloc(u16, n_experts * exp_elems);
    defer arena.a.free(bf16_vals);
    for (0..n_experts) |e| {
        const ename = std.fmt.bufPrint(&nb, "blk.{d}.ffn_{s}.{d}.weight", .{ li, exp_kind, e }) catch return error.NameTooLong;
        const te = gf.getTensor(ename) orelse return error.MissingTensor;
        const f32_vals = try gf.readTensorAsF32(arena.a, te);
        defer arena.a.free(f32_vals);
        if (f32_vals.len != exp_elems) return error.ShapeMismatch;
        const dst = bf16_vals[e * exp_elems ..][0..exp_elems];
        for (f32_vals, 0..) |v, i| dst[i] = f32ToBf16(v);
    }
    return .{
        .storage = .bf16,
        .w = try arena.uploadBytes(std.mem.sliceAsBytes(bf16_vals)),
        .n_experts = @intCast(n_experts),
        .n = @intCast(expected_n),
        .k = @intCast(expected_k),
    };
}

pub fn loadGgufMoeLayer(
    arena: *WeightArena,
    pctx: *PackContext,
    gf: *gguf.GgufFile,
    li: usize,
    c: ModelConfig,
) !MoeWeights {
    var nb: [160]u8 = undefined;
    var kb: [160]u8 = undefined;
    const n_exp = c.n_routed_experts;
    const h = c.hidden_size;
    const inter = c.moe_intermediate_size;

    const gate_proj = try loadGgufLinear(
        arena,
        pctx,
        gf,
        std.fmt.bufPrint(&kb, "layers.{d}.mlp.gate", .{li}) catch return error.NameTooLong,
        std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp.weight", .{li}) catch return error.NameTooLong,
        n_exp,
        h,
    );
    const fc1_or_gate = try loadGgufStackedExpert(
        arena,
        pctx,
        gf,
        std.fmt.bufPrint(&kb, "layers.{d}.mlp.experts.gate_proj", .{li}) catch return error.NameTooLong,
        li,
        "gate",
        n_exp,
        inter,
        h,
    );
    const up = try loadGgufStackedExpert(
        arena,
        pctx,
        gf,
        std.fmt.bufPrint(&kb, "layers.{d}.mlp.experts.up_proj", .{li}) catch return error.NameTooLong,
        li,
        "up",
        n_exp,
        inter,
        h,
    );
    const down = try loadGgufStackedExpert(
        arena,
        pctx,
        gf,
        std.fmt.bufPrint(&kb, "layers.{d}.mlp.experts.down_proj", .{li}) catch return error.NameTooLong,
        li,
        "down",
        n_exp,
        h,
        inter,
    );

    return .{
        .gate_proj = gate_proj,
        .is_relu2 = false,
        .fc1_or_gate = fc1_or_gate,
        .up = up,
        .down = down,
    };
}

fn putTestGgufBias(gf: *gguf.GgufFile, name: []const u8, len: u64) !void {
    const dims: [4]u64 = .{ len, 1, 1, 1 };
    try gf.tensors.put(gf.a, name, .{ .name = name, .n_dims = 1, .dims = dims, .ggml_type = .f32, .data_offset = 0, .byte_len = len * 4 });
}

test "GGUF attention loader refuses a q/k/v bias that does not match its linear's output rows before loading" {
    var gf: gguf.GgufFile = .{ .a = std.testing.allocator, .file = undefined };
    defer gf.tensors.deinit(gf.a);
    // hidden 16, 4 query heads and 2 KV heads of 8: q_proj is 32 rows (64 with the output gate) and k/v_proj 16.
    var c: ModelConfig = .{ .hidden_size = 16, .intermediate_size = 32, .num_layers = 1, .vocab_size = 8, .num_heads = 4, .num_kv_heads = 2, .head_dim = 8, .rms_eps = 1e-6, .rope_dims = 8, .rope_theta = 1e4, .attn_output_gate = false };
    const Bad = struct { name: []const u8, len: u64, gate: bool = false };
    const bad = [_]Bad{
        .{ .name = "blk.0.attn_q.bias", .len = 16 },
        .{ .name = "blk.0.attn_q.bias", .len = 64 },
        .{ .name = "blk.0.attn_q.bias", .len = 32, .gate = true },
        .{ .name = "blk.0.attn_k.bias", .len = 8 },
        .{ .name = "blk.0.attn_v.bias", .len = 32 },
    };
    for (bad) |b| {
        c.attn_output_gate = b.gate;
        gf.tensors.clearRetainingCapacity();
        try putTestGgufBias(&gf, b.name, b.len);
        try std.testing.expectError(error.ShapeMismatch, loadGgufFullAttnLayer(undefined, undefined, &gf, 0, c));
    }
}

test "requireGgufBiasRows accepts absent biases and biases of exactly their rows" {
    var gf: gguf.GgufFile = .{ .a = std.testing.allocator, .file = undefined };
    defer gf.tensors.deinit(gf.a);
    const names = [_][]const u8{ "attn_q.bias", "attn_k.bias", "attn_v.bias" };
    try requireGgufBiasRows(&gf, 0, &names, &.{ 32, 16, 16 });
    try putTestGgufBias(&gf, "blk.0.attn_q.bias", 32);
    try putTestGgufBias(&gf, "blk.0.attn_v.bias", 16);
    try requireGgufBiasRows(&gf, 0, &names, &.{ 32, 16, 16 });
}
