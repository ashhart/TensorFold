const std = @import("std");
const mgc = @import("muse_glimmer_config.zig");
const mgr = @import("muse_glimmer_ref.zig");

const mm_config_json =
    \\{
    \\  "architectures": ["MuseGlimmerForConditionalGeneration"],
    \\  "model_type": "muse_glimmer",
    \\  "quantization_config": null,
    \\  "vision_config": {"hidden_size": 1152},
    \\  "text_config": {
    \\    "attention_bias": false,
    \\    "bos_token_id": 1,
    \\    "eos_token_id": [2, 3],
    \\    "pad_token_id": 0,
    \\    "final_logit_softcapping": 20.0,
    \\    "head_dim": 4,
    \\    "hidden_activation": "silu",
    \\    "hidden_size": 8,
    \\    "intermediate_size": 16,
    \\    "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
    \\    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
    \\    "max_position_embeddings": 64,
    \\    "model_type": "muse_glimmer_text",
    \\    "num_attention_heads": 4,
    \\    "num_hidden_layers": 4,
    \\    "num_key_value_heads": 2,
    \\    "output_multiplier": 0.19611613513818404,
    \\    "post_norm_eps": 1e-8,
    \\    "qk_scale_factor": 3.87,
    \\    "rms_norm_eps": 1e-5,
    \\    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
    \\    "sliding_window": 3,
    \\    "tie_word_embeddings": false,
    \\    "vocab_size": 32
    \\  }
    \\}
;

const bare_config_json =
    \\{
    \\  "model_type": "muse_glimmer_text",
    \\  "quantization_config": null,
    \\  "vision_config": null,
    \\  "rope_parameters": null,
    \\  "bos_token_id": null,
    \\  "eos_token_id": 2,
    \\  "pad_token_id": null,
    \\  "hidden_activation": "gelu_pytorch_tanh",
    \\  "hidden_size": 8,
    \\  "intermediate_size": 16,
    \\  "num_hidden_layers": 4,
    \\  "num_attention_heads": 4,
    \\  "num_key_value_heads": 2,
    \\  "head_dim": 4,
    \\  "vocab_size": 32,
    \\  "max_position_embeddings": 64,
    \\  "sliding_window": 3,
    \\  "rms_norm_eps": 1e-5,
    \\  "post_norm_eps": 1e-8,
    \\  "qk_scale_factor": 2.5,
    \\  "output_multiplier": 0.5,
    \\  "final_logit_softcapping": 20.0
    \\}
;

fn lcgVal(seed: *u64, scale: f32) f32 {
    seed.* = seed.* *% 6364136223846793005 +% 1442695040888963407;
    const raw: i32 = @intCast((seed.* >> 40) & 0x00ffffff);
    return ((@as(f32, @floatFromInt(raw)) / 8388608.0) - 1.0) * scale;
}

const SyntheticModel = struct {
    embed: []f32,
    final_norm: []f32,
    lm_head: []f32,
    layer_bufs: []f32,
    layers: []mgr.LayerWeights,

    fn init(gpa: std.mem.Allocator, cfg: *const mgc.MuseGlimmerConfig, seed_in: u64) !SyntheticModel {
        var seed = seed_in;
        const h: usize = cfg.hidden_size;
        const inter: usize = cfg.intermediate_size;
        const q_dim: usize = @as(usize, cfg.num_attention_heads) * @as(usize, cfg.head_dim);
        const kv_dim: usize = @as(usize, cfg.num_key_value_heads) * @as(usize, cfg.head_dim);
        const vocab: usize = cfg.vocab_size;
        const nlayers: usize = cfg.num_hidden_layers;

        const embed = try gpa.alloc(f32, vocab * h);
        errdefer gpa.free(embed);
        const final_norm = try gpa.alloc(f32, h);
        errdefer gpa.free(final_norm);
        const lm_head = try gpa.alloc(f32, vocab * h);
        errdefer gpa.free(lm_head);

        const per_layer: usize = 4 * h + q_dim * h + kv_dim * h + kv_dim * h +
            q_dim * h + h * q_dim + inter * h + inter * h + h * inter;
        const layer_bufs = try gpa.alloc(f32, nlayers * per_layer);
        errdefer gpa.free(layer_bufs);
        const layers = try gpa.alloc(mgr.LayerWeights, nlayers);
        errdefer gpa.free(layers);

        for (embed) |*v| v.* = lcgVal(&seed, 2.5);
        for (final_norm) |*v| v.* = 0.85 + lcgVal(&seed, 0.25);
        for (lm_head) |*v| v.* = lcgVal(&seed, 0.4);

        var off: usize = 0;
        for (0..nlayers) |li| {
            const take = struct {
                fn slice(buf: []f32, cur: *usize, n: usize, rng: *u64, sc: f32) []f32 {
                    const s = buf[cur.* .. cur.* + n];
                    cur.* += n;
                    for (s) |*x| x.* = lcgVal(rng, sc);
                    return s;
                }
            }.slice;
            layers[li] = .{
                .input_layernorm = take(layer_bufs, &off, h, &seed, 0.08),
                .post_attention_layernorm = take(layer_bufs, &off, h, &seed, 0.08),
                .pre_feedforward_layernorm = take(layer_bufs, &off, h, &seed, 0.08),
                .post_feedforward_layernorm = take(layer_bufs, &off, h, &seed, 0.08),
                .q_proj = take(layer_bufs, &off, q_dim * h, &seed, 0.35),
                .k_proj = take(layer_bufs, &off, kv_dim * h, &seed, 0.35),
                .v_proj = take(layer_bufs, &off, kv_dim * h, &seed, 0.35),
                .gate_proj = take(layer_bufs, &off, q_dim * h, &seed, 0.35),
                .o_proj = take(layer_bufs, &off, h * q_dim, &seed, 0.35),
                .mlp_gate_proj = take(layer_bufs, &off, inter * h, &seed, 0.35),
                .mlp_up_proj = take(layer_bufs, &off, inter * h, &seed, 0.35),
                .mlp_down_proj = take(layer_bufs, &off, h * inter, &seed, 0.35),
            };
        }
        return .{
            .embed = embed,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .layer_bufs = layer_bufs,
            .layers = layers,
        };
    }

    fn asWeights(self: *const SyntheticModel) mgr.ModelWeights {
        return .{
            .embed_tokens = self.embed,
            .layers = self.layers,
            .final_norm = self.final_norm,
            .lm_head = self.lm_head,
        };
    }

    fn deinit(self: *SyntheticModel, gpa: std.mem.Allocator) void {
        gpa.free(self.layers);
        gpa.free(self.layer_bufs);
        gpa.free(self.lm_head);
        gpa.free(self.final_norm);
        gpa.free(self.embed);
    }
};

fn buildValidManifest(
    gpa: std.mem.Allocator,
    cfg: *const mgc.MuseGlimmerConfig,
    include_vision: bool,
) !struct { specs: []mgr.TensorSpec, names: [][]u8, shapes: [][2]usize } {
    const h: usize = cfg.hidden_size;
    const inter: usize = cfg.intermediate_size;
    const q_dim: usize = @as(usize, cfg.num_attention_heads) * @as(usize, cfg.head_dim);
    const kv_dim: usize = @as(usize, cfg.num_key_value_heads) * @as(usize, cfg.head_dim);
    const vocab: usize = cfg.vocab_size;
    const prefix = cfg.tensorPrefix();
    const extra_vis: usize = if (include_vision) 2 else 0;
    const total = mgr.expectedTextTensorCount(cfg) + extra_vis;

    const specs = try gpa.alloc(mgr.TensorSpec, total);
    errdefer gpa.free(specs);
    const names = try gpa.alloc([]u8, total);
    errdefer gpa.free(names);
    const shapes = try gpa.alloc([2]usize, total);
    errdefer gpa.free(shapes);

    var n: usize = 0;
    errdefer for (names[0..n]) |nm| gpa.free(nm);

    const push = struct {
        fn add(
            a: std.mem.Allocator,
            sp: []mgr.TensorSpec,
            nm: [][]u8,
            sh: [][2]usize,
            idx: *usize,
            name: []u8,
            rank: usize,
            d0: usize,
            d1: usize,
        ) void {
            _ = a;
            nm[idx.*] = name;
            sh[idx.*] = .{ d0, d1 };
            sp[idx.*] = .{ .name = name, .shape = sh[idx.*][0..rank] };
            idx.* += 1;
        }
    }.add;

    const dupeFmt = struct {
        fn run(a: std.mem.Allocator, comptime fmt: []const u8, args: anytype) ![]u8 {
            var buf: [256]u8 = undefined;
            const s = try std.fmt.bufPrint(&buf, fmt, args);
            return a.dupe(u8, s);
        }
    }.run;

    push(gpa, specs, names, shapes, &n, try dupeFmt(gpa, "{s}embed_tokens.weight", .{prefix}), 2, vocab, h);
    push(gpa, specs, names, shapes, &n, try dupeFmt(gpa, "{s}norm.weight", .{prefix}), 1, h, 0);
    if (!cfg.tie_word_embeddings) {
        push(gpa, specs, names, shapes, &n, try gpa.dupe(u8, "lm_head.weight"), 2, vocab, h);
    }
    for (0..cfg.num_hidden_layers) |i| {
        const norms = [_][]const u8{
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        };
        for (norms) |nf| {
            push(gpa, specs, names, shapes, &n, try dupeFmt(gpa, "{s}layers.{d}.{s}", .{ prefix, i, nf }), 1, h, 0);
        }
        const projs = [_]struct { suf: []const u8, r: usize, c: usize }{
            .{ .suf = "self_attn.q_proj.weight", .r = q_dim, .c = h },
            .{ .suf = "self_attn.k_proj.weight", .r = kv_dim, .c = h },
            .{ .suf = "self_attn.v_proj.weight", .r = kv_dim, .c = h },
            .{ .suf = "self_attn.gate_proj.weight", .r = q_dim, .c = h },
            .{ .suf = "self_attn.o_proj.weight", .r = h, .c = q_dim },
            .{ .suf = "mlp.gate_proj.weight", .r = inter, .c = h },
            .{ .suf = "mlp.up_proj.weight", .r = inter, .c = h },
            .{ .suf = "mlp.down_proj.weight", .r = h, .c = inter },
        };
        for (projs) |p| {
            push(gpa, specs, names, shapes, &n, try dupeFmt(gpa, "{s}layers.{d}.{s}", .{ prefix, i, p.suf }), 2, p.r, p.c);
        }
    }
    if (include_vision) {
        push(gpa, specs, names, shapes, &n, try gpa.dupe(u8, "model.vision_tower.patch_embed.weight"), 2, 16, 16);
        push(gpa, specs, names, shapes, &n, try gpa.dupe(u8, "model.multi_modal_projector.linear.weight"), 2, 8, 16);
    }
    return .{ .specs = specs, .names = names, .shapes = shapes };
}

test "parseConfig supports multimodal and standalone configs with null-safe fields" {
    var mm = try mgc.parseConfig(std.testing.allocator, mm_config_json);
    defer mm.deinit(std.testing.allocator);
    try std.testing.expect(mm.is_multimodal);
    try std.testing.expectEqualStrings("model.language_model.", mm.tensorPrefix());
    try std.testing.expectEqual(@as(?u32, 1), mm.bos_token_id);
    try std.testing.expectEqual(@as(?u32, 2), mm.eos_token_id);
    try std.testing.expectEqual(@as(?u32, 0), mm.pad_token_id);
    try std.testing.expectEqual(mgc.Activation.silu, mm.activation);
    try std.testing.expect(!mm.isFullLayer(0));
    try std.testing.expect(mm.isFullLayer(3));
    try std.testing.expectEqual(@as(f64, 0.0), mm.layer_rope_theta[3]);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), mm.smScale(), 1e-12);

    var bare = try mgc.parseConfig(std.testing.allocator, bare_config_json);
    defer bare.deinit(std.testing.allocator);
    try std.testing.expect(!bare.is_multimodal);
    try std.testing.expectEqualStrings("model.", bare.tensorPrefix());
    try std.testing.expectEqual(@as(?u32, null), bare.bos_token_id);
    try std.testing.expectEqual(@as(?u32, null), bare.pad_token_id);
    try std.testing.expectEqual(mgc.Activation.gelu_tanh, bare.activation);
    try std.testing.expect(bare.isFullLayer(3));
    try std.testing.expectEqual(@as(f64, 0.0), bare.layer_rope_theta[3]);
}

test "parseConfig refuses malformed, quantized, overflow, and invalid-schedule configs" {
    try std.testing.expectError(error.InvalidJson, mgc.parseConfig(std.testing.allocator, "{bad"));
    try std.testing.expectError(
        error.UnsupportedModelType,
        mgc.parseConfig(std.testing.allocator, "{\"model_type\":\"llama\"}"),
    );
    const bad_quant =
        \\{"model_type":"muse_glimmer","quantization_config":{"quant_method":"fractional_q4"},"text_config":{}}
    ;
    try std.testing.expectError(error.UnsupportedQuantization, mgc.parseConfig(std.testing.allocator, bad_quant));

    const bad_tok =
        \\{"model_type":"muse_glimmer_text","hidden_size":8,"intermediate_size":16,"num_hidden_layers":2,
        \\"num_attention_heads":4,"num_key_value_heads":2,"head_dim":4,"vocab_size":32,
        \\"max_position_embeddings":64,"sliding_window":4,"eos_token_id":999}
    ;
    try std.testing.expectError(error.TokenIdOutOfBounds, mgc.parseConfig(std.testing.allocator, bad_tok));

    const bad_nope =
        \\{"model_type":"muse_glimmer_text","hidden_size":8,"intermediate_size":16,"num_hidden_layers":2,
        \\"num_attention_heads":4,"num_key_value_heads":2,"head_dim":4,"vocab_size":32,
        \\"max_position_embeddings":64,"sliding_window":4,
        \\"layer_types":["sliding_attention","full_attention"],"layer_rope_theta":[500000.0,10000.0]}
    ;
    try std.testing.expectError(error.InvalidLayerSchedule, mgc.parseConfig(std.testing.allocator, bad_nope));

    const bad_gelu =
        \\{"model_type":"muse_glimmer_text","hidden_size":8,"intermediate_size":16,"num_hidden_layers":2,
        \\"num_attention_heads":4,"num_key_value_heads":2,"head_dim":4,"vocab_size":32,
        \\"max_position_embeddings":64,"sliding_window":4,"hidden_activation":"gelu"}
    ;
    try std.testing.expectError(error.UnsupportedActivation, mgc.parseConfig(std.testing.allocator, bad_gelu));

    const bad_act_conflict =
        \\{"model_type":"muse_glimmer_text","hidden_size":8,"intermediate_size":16,"num_hidden_layers":2,
        \\"num_attention_heads":4,"num_key_value_heads":2,"head_dim":4,"vocab_size":32,
        \\"max_position_embeddings":64,"sliding_window":4,
        \\"hidden_activation":"silu","hidden_act":"gelu_pytorch_tanh"}
    ;
    try std.testing.expectError(error.UnsupportedActivation, mgc.parseConfig(std.testing.allocator, bad_act_conflict));
}

test "validateManifest skips vision tensors on multimodal and rejects unknown, duplicate, or missing tensors" {
    var mm = try mgc.parseConfig(std.testing.allocator, mm_config_json);
    defer mm.deinit(std.testing.allocator);

    const m = try buildValidManifest(std.testing.allocator, &mm, true);
    defer {
        for (m.names) |nm| std.testing.allocator.free(nm);
        std.testing.allocator.free(m.names);
        std.testing.allocator.free(m.shapes);
        std.testing.allocator.free(m.specs);
    }

    const rep = try mgr.validateManifest(std.testing.allocator, &mm, m.specs);
    try std.testing.expectEqual(mgr.expectedTextTensorCount(&mm), rep.matched_text);
    try std.testing.expectEqual(@as(usize, 2), rep.skipped_vision);

    // Missing tensor fails closed.
    try std.testing.expectError(
        error.MissingTensor,
        mgr.validateManifest(std.testing.allocator, &mm, m.specs[1..]),
    );

    // Unknown stray tensor fails closed.
    var stray = try std.testing.allocator.alloc(mgr.TensorSpec, m.specs.len + 1);
    defer std.testing.allocator.free(stray);
    @memcpy(stray[0..m.specs.len], m.specs);
    const bad_shape = [_]usize{ 8, 8 };
    stray[m.specs.len] = .{ .name = "model.language_model.layers.0.mlp.stray.weight", .shape = &bad_shape };
    try std.testing.expectError(error.UnexpectedTensor, mgr.validateManifest(std.testing.allocator, &mm, stray));

    // Duplicate tensor fails closed.
    stray[m.specs.len] = m.specs[0];
    try std.testing.expectError(error.DuplicateTensor, mgr.validateManifest(std.testing.allocator, &mm, stray));
}

test "4-layer micro-model f32 vs f64 parity and planted negative controls for embed_norm, qk_norm, and final norm" {
    var cfg = try mgc.parseConfig(std.testing.allocator, mm_config_json);
    defer cfg.deinit(std.testing.allocator);
    var synth = try SyntheticModel.init(std.testing.allocator, &cfg, 0x10801080);
    defer synth.deinit(std.testing.allocator);
    const w = synth.asWeights();

    const tokens = [_]u32{ 1, 5, 11, 2, 19, 7 };
    const out_len = tokens.len * cfg.vocab_size;
    const logits_f64 = try std.testing.allocator.alloc(f64, out_len);
    defer std.testing.allocator.free(logits_f64);
    const logits_f32 = try std.testing.allocator.alloc(f32, out_len);
    defer std.testing.allocator.free(logits_f32);
    const logits_ctl = try std.testing.allocator.alloc(f32, out_len);
    defer std.testing.allocator.free(logits_ctl);

    try mgr.forwardSequence(f64, std.testing.allocator, &cfg, &w, &tokens, .{}, logits_f64);
    try mgr.forwardSequence(f32, std.testing.allocator, &cfg, &w, &tokens, .{}, logits_f32);

    var max_err: f64 = 0.0;
    for (logits_f32, logits_f64) |a, b| {
        try std.testing.expect(std.math.isFinite(a) and std.math.isFinite(b));
        max_err = @max(max_err, @abs(@as(f64, a) - b));
    }
    try std.testing.expect(max_err < 1e-5);

    // Planted negative controls: omitting embed_norm, omitting qk_norm, or centering final norm must diverge.
    const controls = [_]mgr.RefOptions{
        .{ .apply_embed_norm = false },
        .{ .apply_qk_norm = false },
        .{ .centered_final_norm = true },
    };
    for (controls) |ctl| {
        try mgr.forwardSequence(f32, std.testing.allocator, &cfg, &w, &tokens, ctl, logits_ctl);
        var ctl_diff: f64 = 0.0;
        for (logits_ctl, logits_f32) |a, b| ctl_diff = @max(ctl_diff, @abs(@as(f64, a) - @as(f64, b)));
        try std.testing.expect(ctl_diff > 1e-2);
    }
}

fn oomCycle(gpa: std.mem.Allocator) !void {
    var cfg = try mgc.parseConfig(gpa, mm_config_json);
    defer cfg.deinit(gpa);
    const m = try buildValidManifest(gpa, &cfg, true);
    defer {
        for (m.names) |nm| gpa.free(nm);
        gpa.free(m.names);
        gpa.free(m.shapes);
        gpa.free(m.specs);
    }
    _ = try mgr.validateManifest(gpa, &cfg, m.specs);
    var synth = try SyntheticModel.init(gpa, &cfg, 0x4242);
    defer synth.deinit(gpa);
    const w = synth.asWeights();
    const tokens = [_]u32{ 1, 4, 9, 2 };
    const logits = try gpa.alloc(f32, tokens.len * cfg.vocab_size);
    defer gpa.free(logits);
    try mgr.forwardSequence(f32, gpa, &cfg, &w, &tokens, .{}, logits);
}

test "parseConfig, validateManifest, and forwardSequence unwind cleanly on every OOM failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomCycle, .{});
}

test "validateManifest skips vision_adapter and vision_projection prefixes on multimodal and rejects on standalone" {
    const adapter_names = [_][]const u8{
        "model.vision_adapter.fc1.weight",
        "model.vision_projection.weight",
        "vision_adapter.fc1.weight",
        "vision_projection.weight",
    };
    for (adapter_names) |nm| {
        try std.testing.expect(mgr.isVisionTensor(nm));
    }

    var mm = try mgc.parseConfig(std.testing.allocator, mm_config_json);
    defer mm.deinit(std.testing.allocator);
    const m = try buildValidManifest(std.testing.allocator, &mm, true);
    defer {
        for (m.names) |nm| std.testing.allocator.free(nm);
        std.testing.allocator.free(m.names);
        std.testing.allocator.free(m.shapes);
        std.testing.allocator.free(m.specs);
    }

    var with_adapters = try std.testing.allocator.alloc(mgr.TensorSpec, m.specs.len + adapter_names.len);
    defer std.testing.allocator.free(with_adapters);
    @memcpy(with_adapters[0..m.specs.len], m.specs);
    const vis_shape = [_]usize{ 8, 8 };
    for (adapter_names, 0..) |nm, idx| {
        with_adapters[m.specs.len + idx] = .{ .name = nm, .shape = &vis_shape };
    }
    const rep = try mgr.validateManifest(std.testing.allocator, &mm, with_adapters);
    try std.testing.expectEqual(mgr.expectedTextTensorCount(&mm), rep.matched_text);
    try std.testing.expectEqual(@as(usize, 2 + adapter_names.len), rep.skipped_vision);

    var bare = try mgc.parseConfig(std.testing.allocator, bare_config_json);
    defer bare.deinit(std.testing.allocator);
    const bm = try buildValidManifest(std.testing.allocator, &bare, false);
    defer {
        for (bm.names) |nm| std.testing.allocator.free(nm);
        std.testing.allocator.free(bm.names);
        std.testing.allocator.free(bm.shapes);
        std.testing.allocator.free(bm.specs);
    }
    var bare_plus = try std.testing.allocator.alloc(mgr.TensorSpec, bm.specs.len + 1);
    defer std.testing.allocator.free(bare_plus);
    @memcpy(bare_plus[0..bm.specs.len], bm.specs);
    for (adapter_names) |nm| {
        bare_plus[bm.specs.len] = .{ .name = nm, .shape = &vis_shape };
        try std.testing.expectError(
            error.UnexpectedTensor,
            mgr.validateManifest(std.testing.allocator, &bare, bare_plus),
        );
    }
}

test "forwardSequence uses embed_tokens when tie_word_embeddings is true and rejects mismatched slices" {
    const tied_mm_json =
        \\{
        \\  "model_type": "muse_glimmer",
        \\  "tie_word_embeddings": true,
        \\  "text_config": {
        \\    "model_type": "muse_glimmer_text",
        \\    "hidden_size": 8,
        \\    "intermediate_size": 16,
        \\    "num_hidden_layers": 4,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 4,
        \\    "vocab_size": 32,
        \\    "max_position_embeddings": 64,
        \\    "sliding_window": 3
        \\  }
        \\}
    ;
    var cfg = try mgc.parseConfig(std.testing.allocator, tied_mm_json);
    defer cfg.deinit(std.testing.allocator);
    try std.testing.expect(cfg.tie_word_embeddings);

    var synth = try SyntheticModel.init(std.testing.allocator, &cfg, 0x998877);
    defer synth.deinit(std.testing.allocator);

    const tokens = [_]u32{ 1, 3, 7 };
    const out_len = tokens.len * cfg.vocab_size;
    const logits_tied = try std.testing.allocator.alloc(f32, out_len);
    defer std.testing.allocator.free(logits_tied);
    const logits_ref = try std.testing.allocator.alloc(f32, out_len);
    defer std.testing.allocator.free(logits_ref);

    var w_tied = synth.asWeights();
    w_tied.lm_head = &.{};
    try mgr.forwardSequence(f32, std.testing.allocator, &cfg, &w_tied, &tokens, .{}, logits_tied);

    var cfg_untied = cfg;
    cfg_untied.tie_word_embeddings = false;
    var w_explicit_embed = synth.asWeights();
    w_explicit_embed.lm_head = synth.embed;
    try mgr.forwardSequence(f32, std.testing.allocator, &cfg_untied, &w_explicit_embed, &tokens, .{}, logits_ref);
    for (logits_tied, logits_ref) |a, b| try std.testing.expectEqual(b, a);

    // Untied config with empty lm_head must fail closed instead of panicking.
    try std.testing.expectError(
        error.ShapeMismatch,
        mgr.forwardSequence(f32, std.testing.allocator, &cfg_untied, &w_tied, &tokens, .{}, logits_ref),
    );

    // Truncated embed_tokens, final_norm, layers, schedule, and layer projections must fail closed.
    var w_bad = w_tied;
    w_bad.embed_tokens = synth.embed[0 .. synth.embed.len - 1];
    try std.testing.expectError(
        error.ShapeMismatch,
        mgr.forwardSequence(f32, std.testing.allocator, &cfg, &w_bad, &tokens, .{}, logits_ref),
    );
    w_bad = w_tied;
    w_bad.final_norm = synth.final_norm[0 .. synth.final_norm.len - 1];
    try std.testing.expectError(
        error.ShapeMismatch,
        mgr.forwardSequence(f32, std.testing.allocator, &cfg, &w_bad, &tokens, .{}, logits_ref),
    );
    w_bad = w_tied;
    w_bad.layers = synth.layers[0 .. synth.layers.len - 1];
    try std.testing.expectError(
        error.ShapeMismatch,
        mgr.forwardSequence(f32, std.testing.allocator, &cfg, &w_bad, &tokens, .{}, logits_ref),
    );
    var cfg_bad_sched = cfg;
    cfg_bad_sched.layer_types = cfg.layer_types[0 .. cfg.layer_types.len - 1];
    try std.testing.expectError(
        error.ShapeMismatch,
        mgr.forwardSequence(f32, std.testing.allocator, &cfg_bad_sched, &w_tied, &tokens, .{}, logits_ref),
    );
    var bad_layers = try std.testing.allocator.dupe(mgr.LayerWeights, synth.layers);
    defer std.testing.allocator.free(bad_layers);
    bad_layers[0].q_proj = bad_layers[0].q_proj[0 .. bad_layers[0].q_proj.len - 1];
    w_bad = w_tied;
    w_bad.layers = bad_layers;
    try std.testing.expectError(
        error.ShapeMismatch,
        mgr.forwardSequence(f32, std.testing.allocator, &cfg, &w_bad, &tokens, .{}, logits_ref),
    );
}
