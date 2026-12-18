//! Nemotron-H weights: Mamba-2 mixers, NoPE attention and sparse MoE layers.
const weights = @import("weights.zig");
const mtl = @import("metal4.zig");
const st = @import("safetensors.zig");
const std = @import("std");
const tfq3_mod = @import("tfq3.zig");
const Buffer = weights.Buffer;
const ModelConfig = weights.ModelConfig;
const ModelWeights = weights.ModelWeights;
const QkMatrix = weights.QkMatrix;
const RawQuant = weights.RawQuant;
const SbDType = weights.SbDType;
const align64 = weights.align64;
const allocTracked = weights.allocTracked;
const allocTrackedPrivateStage = weights.allocTrackedPrivateStage;
const copyAsF32 = weights.copyAsF32;
const copyInto = weights.copyInto;
const getLayer = weights.getLayer;
const getQuantLayer = weights.getQuantLayer;
const measureLinear = weights.measureLinear;
const packLinearInto = weights.packLinearInto;
const packQkExperts = weights.packQkExperts;
const qk_gs = weights.qk_gs;
const quantizeEmbedBf16 = weights.quantizeEmbedBf16;

pub fn loadNemotronH(w: *ModelWeights, ctx: *mtl.Context, c: ModelConfig, ckpt: *const st.Checkpoint, ts_ptr: ?*const tfq3_mod.Store, keep_bf16: bool) !void {
    const prefix = "backbone.";
    try checkNemotronSources(c, ckpt, keep_bf16);
    const tied_head = c.tie_word_embeddings or (ckpt.getOptional("lm_head.weight") == null);

    // 1. Embeddings + LM Head
    {
        const ew = try ckpt.get("backbone.embeddings.weight");
        const es_opt = ckpt.getOptional("backbone.embeddings.scales");
        const eb_opt = ckpt.getOptional("backbone.embeddings.biases");

        if (es_opt != null and eb_opt != null) {
            const es = es_opt.?;
            const eb = eb_opt.?;
            const e_p = try st.checkPackedEmbed(ew, es, eb, c.vocab_size, c.hidden_size);
            const e_bits = e_p.bits;
            const e_gs = e_p.group_size;
            const e_sbd = SbDType.fromSt(es.dtype);
            const total = align64(ew.bytes.len) + align64(es.bytes.len) + align64(eb.bytes.len);
            const buf = try allocTracked(w, ctx, total);
            var off: usize = 0;
            w.embed = .{
                .codes = copyInto(buf, &off, ew.bytes),
                .scales = copyInto(buf, &off, es.bytes),
                .biases = copyInto(buf, &off, eb.bytes),
                .bits = e_bits,
                .gs = e_gs,
                .sb_dtype = e_sbd,
            };
        } else if (keep_bf16) {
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
        } else {
            const codes_len = c.vocab_size * (c.hidden_size / 2);
            const sb_len = c.vocab_size * (c.hidden_size / qk_gs) * 2;
            const total = align64(codes_len) + align64(sb_len) * 2;
            const buf = try allocTracked(w, ctx, total);
            const codes_off: usize = 0;
            const scales_off: usize = align64(codes_len);
            const biases_off: usize = scales_off + align64(sb_len);
            quantizeEmbedBf16(
                ew,
                c.vocab_size,
                c.hidden_size,
                buf.ptr + codes_off,
                @ptrCast(@alignCast(buf.ptr + scales_off)),
                @ptrCast(@alignCast(buf.ptr + biases_off)),
            );
            w.embed = .{
                .codes = buf.view(codes_off),
                .scales = buf.view(scales_off),
                .biases = buf.view(biases_off),
                .bits = 4,
                .gs = 64,
                .sb_dtype = .bf16,
            };
        }

        const hw = if (tied_head) ew else try ckpt.get("lm_head.weight");
        const hs_opt = if (tied_head) es_opt else ckpt.getOptional("lm_head.scales");
        const hb_opt = if (tied_head) eb_opt else ckpt.getOptional("lm_head.biases");
        const h_srcs = [1]RawQuant{.{ .w = hw, .s = hs_opt, .b = hb_opt, .n = c.vocab_size }};
        const head_bytes = try measureLinear(&h_srcs, c.vocab_size, c.hidden_size, keep_bf16);
        const head_buf = try allocTracked(w, ctx, head_bytes);
        var h_off: usize = 0;
        w.lm_head = try packLinearInto(head_buf, &h_off, &h_srcs, c.vocab_size, c.hidden_size, keep_bf16);
    }

    // 2. Small non-quantized weights (norms, Mamba-2 params, MoE routers)
    {
        const fn_t = try ckpt.get("backbone.norm_f.weight");
        var small_bytes: usize = align64(fn_t.bytes.len);
        for (0..c.num_layers) |li| {
            small_bytes += align64(c.hidden_size * 2); // norm.weight
            switch (c.layer_kinds[li]) {
                .mamba => {
                    small_bytes += align64(c.mambaConvDim() * c.conv_kernel * 2); // conv1d.weight
                    small_bytes += align64(c.mambaConvDim() * 2); // conv1d.bias
                    small_bytes += align64(c.mamba_num_heads * 4); // A_log f32
                    small_bytes += align64(c.mamba_num_heads * 2); // dt_bias bf16
                    small_bytes += align64(c.mamba_num_heads * 2); // D bf16
                    small_bytes += align64(c.mambaInterDim() * 2); // norm.weight bf16
                },
                .moe => {
                    small_bytes += align64(c.n_routed_experts * c.hidden_size * 2); // gate.weight bf16
                    small_bytes += align64(c.n_routed_experts * 4); // e_score_correction_bias f32
                },
                else => {},
            }
        }
        var small_stage = try allocTrackedPrivateStage(w, ctx, small_bytes);
        defer small_stage.commitAndFreeStaging(ctx);
        const small_buf = small_stage.work;
        var off: usize = 0;
        w.final_norm = copyInto(small_buf, &off, fn_t.bytes);

        var nb: [160]u8 = undefined;
        for (0..c.num_layers) |li| {
            w.layers[li].kind = c.layer_kinds[li];
            const nw = try getLayer(ckpt, &nb, prefix, li, "norm.weight");
            w.layers[li].input_norm = copyInto(small_buf, &off, nw.bytes);
            w.layers[li].post_attn_norm = w.layers[li].input_norm;

            switch (c.layer_kinds[li]) {
                .mamba => {
                    const cw = try getLayer(ckpt, &nb, prefix, li, "mixer.conv1d.weight");
                    const cb = try getLayer(ckpt, &nb, prefix, li, "mixer.conv1d.bias");
                    const al = try getLayer(ckpt, &nb, prefix, li, "mixer.A_log");
                    const dtb = try getLayer(ckpt, &nb, prefix, li, "mixer.dt_bias");
                    const dsk = try getLayer(ckpt, &nb, prefix, li, "mixer.D");
                    const mn = try getLayer(ckpt, &nb, prefix, li, "mixer.norm.weight");
                    w.layers[li].mamba.conv_weight = copyInto(small_buf, &off, cw.bytes);
                    w.layers[li].mamba.conv_bias = copyInto(small_buf, &off, cb.bytes);
                    w.layers[li].mamba.a_log = try copyAsF32(small_buf, &off, al);
                    w.layers[li].mamba.dt_bias = copyInto(small_buf, &off, dtb.bytes);
                    w.layers[li].mamba.d_skip = copyInto(small_buf, &off, dsk.bytes);
                    w.layers[li].mamba.mamba_norm = copyInto(small_buf, &off, mn.bytes);
                },
                .moe => {
                    const gw = try getLayer(ckpt, &nb, prefix, li, "mixer.gate.weight");
                    const gb = try getLayer(ckpt, &nb, prefix, li, "mixer.gate.e_score_correction_bias");
                    w.layers[li].moe.gate_weight = copyInto(small_buf, &off, gw.bytes);
                    w.layers[li].moe.gate_bias = try copyAsF32(small_buf, &off, gb);
                },
                else => {
                    w.layers[li].full.q_norm = small_buf.view(0);
                    w.layers[li].full.k_norm = small_buf.view(0);
                    w.layers[li].full.qkv_bias = null;
                },
            }
        }
    }

    // 3. Per-layer packed qk weights (Mamba-2 / Sparse MoE / NoPE GQA Attention)
    const mamba_in_n = c.mambaInProjOut();
    const mamba_inter = c.mambaInterDim();
    const attn_qkv_n = c.qProjOut() + 2 * c.kvProjOut();
    const attn_o_k = c.num_heads * c.head_dim;
    const qk4_moe = weights.qk4MoeDimsOk(c.moe_intermediate_size, c.hidden_size);
    const fc1_stride = if (qk4_moe) align64(QkMatrix.byteSize(c.moe_intermediate_size, c.hidden_size)) else 0;
    const fc2_stride = if (qk4_moe) align64(QkMatrix.byteSize(c.hidden_size, c.moe_intermediate_size)) else 0;

    var nb: [160]u8 = undefined;
    var b1: [160]u8 = undefined;
    var b2: [160]u8 = undefined;
    for (0..c.num_layers) |li| {
        switch (c.layer_kinds[li]) {
            .mamba => {
                const in_q = try getQuantLayer(ckpt, ts_ptr, &nb, prefix, li, "mixer.in_proj", mamba_in_n, c.hidden_size);
                const out_q = try getQuantLayer(ckpt, ts_ptr, &nb, prefix, li, "mixer.out_proj", c.hidden_size, mamba_inter);
                const in_srcs = [1]RawQuant{in_q};
                const out_srcs = [1]RawQuant{out_q};
                const in_bytes = try measureLinear(&in_srcs, mamba_in_n, c.hidden_size, keep_bf16);
                const out_bytes = try measureLinear(&out_srcs, c.hidden_size, mamba_inter, keep_bf16);
                var lstage: ?mtl.Context.StagedPrivate = if (in_bytes + out_bytes > 0) try allocTrackedPrivateStage(w, ctx, in_bytes + out_bytes) else null;
                defer if (lstage) |*stg| stg.commitAndFreeStaging(ctx);
                const lbuf: ?Buffer = if (lstage) |stg| stg.work else null;
                var off: usize = 0;

                w.layers[li].mamba.in_proj = try packLinearInto(lbuf, &off, &in_srcs, mamba_in_n, c.hidden_size, keep_bf16);
                w.layers[li].mamba.out_proj = try packLinearInto(lbuf, &off, &out_srcs, c.hidden_size, mamba_inter, keep_bf16);
            },
            .moe => {
                if (!qk4_moe) return error.InvalidConfig;
                const su_q = try getQuantLayer(ckpt, ts_ptr, &nb, prefix, li, "mixer.shared_experts.up_proj", c.moe_shared_intermediate_size, c.hidden_size);
                const sd_q = try getQuantLayer(ckpt, ts_ptr, &nb, prefix, li, "mixer.shared_experts.down_proj", c.hidden_size, c.moe_shared_intermediate_size);
                const su_srcs = [1]RawQuant{su_q};
                const sd_srcs = [1]RawQuant{sd_q};
                const su_bytes = try measureLinear(&su_srcs, c.moe_shared_intermediate_size, c.hidden_size, keep_bf16);
                const sd_bytes = try measureLinear(&sd_srcs, c.hidden_size, c.moe_shared_intermediate_size, keep_bf16);
                const fc1_total = c.n_routed_experts * fc1_stride;
                const fc2_total = c.n_routed_experts * fc2_stride;
                const lbuf = try allocTracked(w, ctx, su_bytes + sd_bytes + fc1_total + fc2_total);
                var off: usize = 0;

                w.layers[li].moe.shared_up = try packLinearInto(lbuf, &off, &su_srcs, c.moe_shared_intermediate_size, c.hidden_size, keep_bf16);
                w.layers[li].moe.shared_down = try packLinearInto(lbuf, &off, &sd_srcs, c.hidden_size, c.moe_shared_intermediate_size, keep_bf16);

                const fc1_w = try ckpt.get(std.fmt.bufPrint(&nb, "{s}layers.{d}.mixer.switch_mlp.fc1.weight", .{ prefix, li }) catch return error.NameTooLong);
                const fc1_s = ckpt.getOptional(std.fmt.bufPrint(&b1, "{s}layers.{d}.mixer.switch_mlp.fc1.scales", .{ prefix, li }) catch return error.NameTooLong);
                const fc1_b = ckpt.getOptional(std.fmt.bufPrint(&b2, "{s}layers.{d}.mixer.switch_mlp.fc1.biases", .{ prefix, li }) catch return error.NameTooLong);
                const fc1_off = off;
                try packQkExperts(lbuf.ptr + fc1_off, fc1_w, fc1_s, fc1_b, c.n_routed_experts, c.moe_intermediate_size, c.hidden_size, fc1_stride);
                off += fc1_total;
                w.layers[li].moe.fc1_experts = lbuf.view(fc1_off);
                w.layers[li].moe.fc1_expert_stride = fc1_stride;

                const fc2_w = try ckpt.get(std.fmt.bufPrint(&nb, "{s}layers.{d}.mixer.switch_mlp.fc2.weight", .{ prefix, li }) catch return error.NameTooLong);
                const fc2_s = ckpt.getOptional(std.fmt.bufPrint(&b1, "{s}layers.{d}.mixer.switch_mlp.fc2.scales", .{ prefix, li }) catch return error.NameTooLong);
                const fc2_b = ckpt.getOptional(std.fmt.bufPrint(&b2, "{s}layers.{d}.mixer.switch_mlp.fc2.biases", .{ prefix, li }) catch return error.NameTooLong);
                const fc2_off = off;
                try packQkExperts(lbuf.ptr + fc2_off, fc2_w, fc2_s, fc2_b, c.n_routed_experts, c.hidden_size, c.moe_intermediate_size, fc2_stride);
                off += fc2_total;
                w.layers[li].moe.fc2_experts = lbuf.view(fc2_off);
                w.layers[li].moe.fc2_expert_stride = fc2_stride;
            },
            .full => {
                const q_q = try getQuantLayer(ckpt, ts_ptr, &nb, prefix, li, "mixer.q_proj", c.qProjOut(), c.hidden_size);
                const k_q = try getQuantLayer(ckpt, ts_ptr, &nb, prefix, li, "mixer.k_proj", c.kvProjOut(), c.hidden_size);
                const v_q = try getQuantLayer(ckpt, ts_ptr, &nb, prefix, li, "mixer.v_proj", c.kvProjOut(), c.hidden_size);
                const qkv_srcs = [3]RawQuant{ q_q, k_q, v_q };
                const o_q = try getQuantLayer(ckpt, ts_ptr, &nb, prefix, li, "mixer.o_proj", c.hidden_size, attn_o_k);
                const o_srcs = [1]RawQuant{o_q};
                const qkv_bytes = try measureLinear(&qkv_srcs, attn_qkv_n, c.hidden_size, keep_bf16);
                const o_bytes = try measureLinear(&o_srcs, c.hidden_size, attn_o_k, keep_bf16);
                var lstage: ?mtl.Context.StagedPrivate = if (qkv_bytes + o_bytes > 0) try allocTrackedPrivateStage(w, ctx, qkv_bytes + o_bytes) else null;
                defer if (lstage) |*stg| stg.commitAndFreeStaging(ctx);
                const lbuf: ?Buffer = if (lstage) |stg| stg.work else null;
                var off: usize = 0;

                w.layers[li].full.qkv_proj = try packLinearInto(lbuf, &off, &qkv_srcs, attn_qkv_n, c.hidden_size, keep_bf16);
                w.layers[li].full.o_proj = try packLinearInto(lbuf, &off, &o_srcs, c.hidden_size, attn_o_k, keep_bf16);
            },
            .linear, .short_conv => unreachable,
        }
    }
}

fn requireElems(t: st.Tensor, bf16_only: bool, want: usize) !void {
    if (bf16_only and t.dtype != .bf16) return error.InvalidCheckpoint;
    if ((t.checkedElemCount() catch return error.InvalidCheckpoint) != want) return error.InvalidCheckpoint;
}

/// The small buffer is sized from config.json at BF16 widths; the embed quantizer reads vocab*hidden BF16 values.
fn checkNemotronSources(c: ModelConfig, ckpt: *const st.Checkpoint, keep_bf16: bool) !void {
    const packed_embed = ckpt.getOptional("backbone.embeddings.scales") != null and ckpt.getOptional("backbone.embeddings.biases") != null;
    if (!packed_embed and !keep_bf16) {
        const vh = std.math.mul(usize, c.vocab_size, c.hidden_size) catch return error.InvalidCheckpoint;
        try requireElems(try ckpt.get("backbone.embeddings.weight"), true, vh);
    }
    // add_rms_norm_sums reads `hidden` BF16 weights from final_norm, which is copied raw.
    try requireElems(try ckpt.get("backbone.norm_f.weight"), true, c.hidden_size);
    const conv_w = std.math.mul(usize, c.mambaConvDim(), c.conv_kernel) catch return error.InvalidCheckpoint;
    const gate_w = std.math.mul(usize, c.n_routed_experts, c.hidden_size) catch return error.InvalidCheckpoint;
    var nb: [160]u8 = undefined;
    for (0..c.num_layers) |li| {
        try requireElems(try getLayer(ckpt, &nb, "backbone.", li, "norm.weight"), true, c.hidden_size);
        switch (c.layer_kinds[li]) {
            .mamba => {
                try requireElems(try getLayer(ckpt, &nb, "backbone.", li, "mixer.conv1d.weight"), true, conv_w);
                try requireElems(try getLayer(ckpt, &nb, "backbone.", li, "mixer.conv1d.bias"), true, c.mambaConvDim());
                try requireElems(try getLayer(ckpt, &nb, "backbone.", li, "mixer.A_log"), false, c.mamba_num_heads);
                try requireElems(try getLayer(ckpt, &nb, "backbone.", li, "mixer.dt_bias"), true, c.mamba_num_heads);
                try requireElems(try getLayer(ckpt, &nb, "backbone.", li, "mixer.D"), true, c.mamba_num_heads);
                try requireElems(try getLayer(ckpt, &nb, "backbone.", li, "mixer.norm.weight"), true, c.mambaInterDim());
            },
            .moe => {
                try requireElems(try getLayer(ckpt, &nb, "backbone.", li, "mixer.gate.weight"), true, gate_w);
                try requireElems(try getLayer(ckpt, &nb, "backbone.", li, "mixer.gate.e_score_correction_bias"), false, c.n_routed_experts);
            },
            else => {},
        }
    }
}

const test_raw: [256]u8 = @splat(0);

fn putTest(ck: *st.Checkpoint, key: []const u8, dt: st.DType, shape: []const usize) !void {
    var t: st.Tensor = .{ .bytes = undefined, .dtype = dt, .rank = shape.len };
    var n: usize = dt.byteSize();
    for (shape, 0..) |d, i| {
        t.shape[i] = d;
        n *= d;
    }
    t.bytes = test_raw[0..n];
    try ck.tensors.put(ck.a, key, t);
}

/// Valid sources: vocab 4, hidden 8, a Mamba-2 layer (2 heads of 2, 1 group, state 2, kernel 4), a 2-expert MoE.
fn putTestModel(ck: *st.Checkpoint) !ModelConfig {
    var c: ModelConfig = .{ .arch = .nemotron_h, .hidden_size = 8, .intermediate_size = 8, .num_layers = 2, .vocab_size = 4, .num_heads = 1, .num_kv_heads = 1, .head_dim = 8, .rms_eps = 1e-5, .rope_dims = 8, .rope_theta = 1e4, .mamba_num_heads = 2, .mamba_head_dim = 2, .ssm_state_size = 2, .mamba_n_groups = 1, .n_routed_experts = 2 };
    c.layer_kinds[0] = .mamba;
    c.layer_kinds[1] = .moe;
    ck.tensors.clearRetainingCapacity();
    try putTest(ck, "backbone.embeddings.weight", .bf16, &.{ 4, 8 });
    try putTest(ck, "backbone.norm_f.weight", .bf16, &.{8});
    try putTest(ck, "backbone.layers.0.norm.weight", .bf16, &.{8});
    try putTest(ck, "backbone.layers.0.mixer.conv1d.weight", .bf16, &.{ 8, 1, 4 });
    try putTest(ck, "backbone.layers.0.mixer.conv1d.bias", .bf16, &.{8});
    try putTest(ck, "backbone.layers.0.mixer.A_log", .f32, &.{2});
    try putTest(ck, "backbone.layers.0.mixer.dt_bias", .bf16, &.{2});
    try putTest(ck, "backbone.layers.0.mixer.D", .bf16, &.{2});
    try putTest(ck, "backbone.layers.0.mixer.norm.weight", .bf16, &.{4});
    try putTest(ck, "backbone.layers.1.norm.weight", .bf16, &.{8});
    try putTest(ck, "backbone.layers.1.mixer.gate.weight", .bf16, &.{ 2, 8 });
    try putTest(ck, "backbone.layers.1.mixer.gate.e_score_correction_bias", .f32, &.{2});
    return c;
}

test "loadNemotronH refuses embeddings and small tensors that do not fit their buffers before it allocates" {
    var ck: st.Checkpoint = .{ .a = std.testing.allocator };
    defer ck.tensors.deinit(ck.a);
    const Bad = struct { key: []const u8, dt: st.DType = .bf16, shape: []const usize };
    const bad = [_]Bad{
        .{ .key = "backbone.embeddings.weight", .shape = &.{ 5, 8 } },
        .{ .key = "backbone.embeddings.weight", .dt = .f32, .shape = &.{ 4, 8 } },
        .{ .key = "backbone.layers.0.norm.weight", .dt = .f32, .shape = &.{8} },
        .{ .key = "backbone.layers.1.norm.weight", .shape = &.{16} },
        .{ .key = "backbone.layers.0.mixer.conv1d.weight", .shape = &.{ 8, 1, 5 } },
        .{ .key = "backbone.layers.0.mixer.conv1d.bias", .dt = .f32, .shape = &.{8} },
        .{ .key = "backbone.layers.0.mixer.A_log", .dt = .f32, .shape = &.{3} },
        .{ .key = "backbone.layers.0.mixer.dt_bias", .dt = .f32, .shape = &.{2} },
        .{ .key = "backbone.layers.0.mixer.D", .shape = &.{4} },
        .{ .key = "backbone.layers.0.mixer.norm.weight", .shape = &.{8} },
        .{ .key = "backbone.layers.1.mixer.gate.weight", .shape = &.{ 3, 8 } },
        .{ .key = "backbone.layers.1.mixer.gate.e_score_correction_bias", .dt = .bf16, .shape = &.{4} },
    };
    for (bad) |b| {
        const c = try putTestModel(&ck);
        try putTest(&ck, b.key, b.dt, b.shape);
        try std.testing.expectError(error.InvalidCheckpoint, loadNemotronH(undefined, undefined, c, &ck, null, false));
    }
}

test "checkNemotronSources accepts matching sources, and any embed dtype when the embed is kept or packed" {
    var ck: st.Checkpoint = .{ .a = std.testing.allocator };
    defer ck.tensors.deinit(ck.a);
    const c = try putTestModel(&ck);
    try checkNemotronSources(c, &ck, false);
    try putTest(&ck, "backbone.embeddings.weight", .f32, &.{ 4, 8 });
    try checkNemotronSources(c, &ck, true);
}

test "checkNemotronSources refuses a final norm the BF16 norm kernel would misread" {
    var ck: st.Checkpoint = .{ .a = std.testing.allocator };
    defer ck.tensors.deinit(ck.a);
    const Bad = struct { dt: st.DType, shape: []const usize };
    // F32 bytes read as BF16 pairs; 4 of 8 weights leaves the kernel reading the next layer's norm.
    for ([_]Bad{ .{ .dt = .f32, .shape = &.{8} }, .{ .dt = .bf16, .shape = &.{4} } }) |b| {
        const c = try putTestModel(&ck);
        try putTest(&ck, "backbone.norm_f.weight", b.dt, b.shape);
        for ([_]bool{ false, true }) |keep| try std.testing.expectError(error.InvalidCheckpoint, checkNemotronSources(c, &ck, keep));
    }
}
