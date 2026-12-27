//! Host regression tests for weight quantization bounds, MoE loaders, shard maps, and scratch layout.
const std = @import("std");
const cfg_mod = @import("config.zig");
const model = @import("model.zig");
const model_init = @import("model_init.zig");
const os = @import("os.zig");
const st = @import("safetensors.zig");
const weights = @import("weights.zig");
const pcache = @import("pack_cache.zig");

test "QK4 cache follows the affine layout, not just the layer name and dimensions" {
    const a = std.testing.allocator;
    var arena: weights.WeightArena = .{ .a = a, .ctx = undefined, .slab_cap = 0 };
    defer arena.ext_shards.deinit(a);
    var data: [1088]u8 align(64) = @splat(0);
    try arena.ext_shards.append(a, .{ .base = @intFromPtr(&data), .len = data.len, .buf = .{ .gpu_addr = 0x1000, .len = data.len } });
    var cache: pcache.PackCache = .{ .a = a, .ctx = undefined, .fingerprint = 0 };
    defer cache.deinit();
    const key = "layers.0.feed_forward.gate";
    try cache.putEntry(key, .{ .ref = .{ .gpu_addr = 0x2000 }, .n = 2, .k = 256, .byte_len = 288 });
    var pctx: weights.PackContext = .{ .a = a, .ctx = undefined, .cache = &cache, .writer = undefined };
    var ckpt: st.Checkpoint = .{ .a = a };
    defer ckpt.tensors.deinit(a);

    const bf = st.Tensor{ .bytes = data[0..1024], .dtype = .bf16, .rank = 2, .shape = .{ 2, 256, 0, 0, 0, 0 } };
    try ckpt.tensors.put(a, key ++ ".weight", bf);
    const dense = try weights.loadLinearLayer(&arena, &pctx, &ckpt, "", 0, "feed_forward.gate", 2, 256);
    try std.testing.expectEqual(.bf16, dense.kind);
    try std.testing.expectEqual(@as(u64, 0x1000), dense.w.gpu_addr);

    const sb = st.Tensor{ .bytes = data[1024..1040], .dtype = .f16, .rank = 2, .shape = .{ 2, 4, 0, 0, 0, 0 } };
    const q8 = st.Tensor{ .bytes = data[0..512], .dtype = .u32, .rank = 2, .shape = .{ 2, 64, 0, 0, 0, 0 } };
    const router = try weights.loadLinearFromTensors(&arena, &pctx, key, q8, sb, sb, 2, 256);
    try std.testing.expectEqual(.q8, router.kind);
    try std.testing.expectEqual(@as(u8, 8), router.bits);
    const q4 = st.Tensor{ .bytes = data[0..256], .dtype = .u32, .rank = 2, .shape = .{ 2, 32, 0, 0, 0, 0 } };
    const bad = st.Tensor{ .bytes = data[1024..1036], .dtype = .f16, .rank = 2, .shape = .{ 2, 3, 0, 0, 0, 0 } };
    try std.testing.expectError(error.ShapeMismatch, weights.loadStacked3DExpert(&arena, &pctx, key, q4, bad, bad, 2, 1, 256));
    try std.testing.expectEqual(@as(usize, 0), pctx.cache_hits);

    const hit = try weights.loadLinearFromTensors(&arena, &pctx, key, q4, sb, sb, 2, 256);
    try std.testing.expectEqual(.qk4, hit.kind);
    try std.testing.expectEqual(@as(u64, 0x2000), hit.w.gpu_addr);
    try std.testing.expectEqual(@as(usize, 1), pctx.cache_hits);
}

test "QK4 cache checks the last expert before reusing the stack" {
    const a = std.testing.allocator;
    var arena: weights.WeightArena = .{ .a = a, .ctx = undefined, .slab_cap = 0 };
    var cache: pcache.PackCache = .{ .a = a, .ctx = undefined, .fingerprint = 0 };
    defer cache.deinit();
    try cache.putEntry("layers.0.feed_forward.experts.w1", .{ .ref = .{ .gpu_addr = 0x2000 }, .n = 2, .k = 256, .byte_len = 288 });
    var pctx: weights.PackContext = .{ .a = a, .ctx = undefined, .cache = &cache, .writer = undefined };
    var ckpt: st.Checkpoint = .{ .a = a };
    defer ckpt.tensors.deinit(a);
    const data: [128]u8 = @splat(0);
    const w = st.Tensor{ .bytes = &data, .dtype = .u32, .rank = 2, .shape = .{ 1, 32, 0, 0, 0, 0 } };
    const sb = st.Tensor{ .bytes = data[0..4], .dtype = .bf16, .rank = 2, .shape = .{ 1, 2, 0, 0, 0, 0 } };
    inline for (.{ "0", "1" }) |e| {
        const key = "layers.0.feed_forward.experts." ++ e ++ ".w1";
        try ckpt.tensors.put(a, key ++ ".weight", w);
        try ckpt.tensors.put(a, key ++ ".scales", sb);
        try ckpt.tensors.put(a, key ++ ".biases", sb);
    }
    const last = ckpt.tensors.getPtr("layers.0.feed_forward.experts.1.w1.biases").?;
    last.dtype = .f16;
    try std.testing.expectError(error.UnsupportedDType, weights.loadPerExpertStacked(&arena, &pctx, &ckpt, "", 0, "feed_forward.", "w1", 2, 1, 256));
    try std.testing.expectEqual(@as(usize, 0), pctx.cache_hits);
    last.dtype = .bf16;
    const hit = try weights.loadPerExpertStacked(&arena, &pctx, &ckpt, "", 0, "feed_forward.", "w1", 2, 1, 256);
    try std.testing.expectEqual(.qk4, hit.storage);
    try std.testing.expectEqual(@as(usize, 1), pctx.cache_hits);
}

test "quantized loaders refuse non-divisible k/groups and invalid geometry" {
    const a = std.testing.allocator;
    var arena: weights.WeightArena = .{ .a = a, .ctx = undefined, .slab_cap = 0 };
    var pctx: weights.PackContext = undefined;
    pctx.allow_pack = false;

    var w_bytes: [64]u8 = @splat(0);
    var sb_bytes: [64]u8 = @splat(0);
    // k = 10, groups = 3 -> k % groups != 0 (previously caused OOB scale/bias read).
    const w_t = st.Tensor{ .bytes = w_bytes[0..16], .dtype = .u32, .shape = .{ 2, 2, 0, 0, 0, 0 }, .rank = 2 };
    const sb_t = st.Tensor{ .bytes = sb_bytes[0..12], .dtype = .bf16, .shape = .{ 2, 3, 0, 0, 0, 0 }, .rank = 2 };

    try std.testing.expectError(error.ShapeMismatch, weights.loadEmbed(&arena, w_t, sb_t, sb_t, 2, 10));
    try std.testing.expectError(error.ShapeMismatch, weights.loadLinearFromTensors(&arena, &pctx, "", w_t, sb_t, sb_t, 2, 10));
    try std.testing.expectError(error.ShapeMismatch, weights.loadStacked3DExpert(&arena, &pctx, "", w_t, sb_t, sb_t, 1, 2, 10));

    // Zero dimensions, unaligned weight bytes, and non-divisible bit-width packing must fail closed.
    const sb_ok = st.Tensor{ .bytes = sb_bytes[0..8], .dtype = .bf16, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 2 };
    try std.testing.expectError(error.ShapeMismatch, weights.validateAffineQuantGeometry(0, 64, 64, sb_ok, sb_ok));
    try std.testing.expectError(error.ShapeMismatch, weights.validateAffineQuantGeometry(2, 0, 64, sb_ok, sb_ok));
    try std.testing.expectError(error.ShapeMismatch, weights.validateAffineQuantGeometry(2, 64, 60, sb_ok, sb_ok));
    try std.testing.expectError(error.ShapeMismatch, weights.validateAffineQuantGeometry(2, 64, 1024, sb_ok, sb_ok));
}

test "loadPerExpertStacked and Layout B gate_up_proj refuse truncated and invalid tensors" {
    const a = std.testing.allocator;
    var arena: weights.WeightArena = .{ .a = a, .ctx = undefined, .slab_cap = 0 };
    var pctx: weights.PackContext = undefined;
    pctx.allow_pack = false;

    var ckpt: st.Checkpoint = .{ .a = a };
    defer ckpt.tensors.deinit(a);

    var sb_bytes: [16]u8 = @splat(0);
    const w_empty = st.Tensor{ .bytes = &.{}, .dtype = .u32, .shape = .{ 2, 0, 0, 0, 0, 0 }, .rank = 2 };
    const sb_ok = st.Tensor{ .bytes = sb_bytes[0..4], .dtype = .bf16, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 2 };

    try ckpt.tensors.put(a, "layers.0.mlp.experts.0.gate_proj.weight", w_empty);
    try ckpt.tensors.put(a, "layers.0.mlp.experts.0.gate_proj.scales", sb_ok);
    try ckpt.tensors.put(a, "layers.0.mlp.experts.0.gate_proj.biases", sb_ok);

    try std.testing.expectError(
        error.ShapeMismatch,
        weights.loadPerExpertStacked(&arena, &pctx, &ckpt, "", 0, "mlp.", "gate_proj", 1, 2, 64),
    );

    // Dense BF16 stacked expert must refuse short payload before upload.
    const short_bf = st.Tensor{ .bytes = sb_bytes[0..8], .dtype = .bf16, .shape = .{ 1, 2, 2, 0, 0, 0 }, .rank = 3 };
    try std.testing.expectError(
        error.ShapeMismatch,
        weights.loadStacked3DExpert(&arena, &pctx, "", short_bf, null, null, 2, 4, 8),
    );
}

test "dequantAffineToU16 unpacks cross-word 3-bit and 4-bit weights bit-accurately" {
    const a = std.testing.allocator;
    const total_n: usize = 2;
    const k: usize = 64;
    const words_per_row: usize = (k * 3) / 32;
    var words: [total_n * words_per_row]u32 = @splat(0);

    // Pack deterministic 3-bit codes including cross-word boundaries (col 10, 21, 32, 42, 53, 63).
    for (0..total_n) |r| {
        for (0..k) |col| {
            const code: u32 = @intCast((r * 3 + col) & 7);
            const bit_off = col * 3;
            const wi = r * words_per_row + (bit_off >> 5);
            const rem: u5 = @intCast(bit_off & 31);
            words[wi] |= code << rem;
            if (@as(usize, rem) + 3 > 32) {
                const shift: u5 = @intCast(32 - @as(usize, rem));
                words[wi + 1] |= code >> shift;
            }
        }
    }

    const scales = [_]f32{ 0.5, 1.25 };
    const biases = [_]f32{ -1.0, 0.25 };
    const w_t = st.Tensor{
        .bytes = std.mem.sliceAsBytes(&words),
        .dtype = .u32,
        .shape = .{ total_n, words_per_row, 0, 0, 0, 0 },
        .rank = 2,
    };
    const s_t = st.Tensor{
        .bytes = std.mem.sliceAsBytes(&scales),
        .dtype = .f32,
        .shape = .{ total_n, 1, 0, 0, 0, 0 },
        .rank = 2,
    };
    const b_t = st.Tensor{
        .bytes = std.mem.sliceAsBytes(&biases),
        .dtype = .f32,
        .shape = .{ total_n, 1, 0, 0, 0, 0 },
        .rank = 2,
    };

    const geom = try weights.validateAffineQuantGeometry(total_n, k, w_t.bytes.len, s_t, b_t);
    try std.testing.expectEqual(@as(usize, 3), geom.bits);
    try std.testing.expectEqual(@as(u16, 64), geom.gs);

    const bf16 = try weights.dequantAffineToU16(a, w_t, s_t, b_t, total_n, k, geom, false);
    defer a.free(bf16);
    const f16_out = try weights.dequantAffineToU16(a, w_t, s_t, b_t, total_n, k, geom, true);
    defer a.free(f16_out);

    for (0..total_n) |r| {
        for (0..k) |col| {
            const code: f32 = @floatFromInt((r * 3 + col) & 7);
            const expected = code * scales[r] + biases[r];
            try std.testing.expectEqual(weights.f32ToBf16(expected), bf16[r * k + col]);
            try std.testing.expectEqual(weights.f32ToF16Bits(expected), f16_out[r * k + col]);
        }
    }
}

test "Checkpoint.takeMaps transfers shard map ownership without UAF or double-free" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const hdr = "{\"w\":{\"dtype\":\"U32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    const payload = [8]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const blob = try a.alloc(u8, 8 + hdr.len + payload.len);
    defer a.free(blob);
    std.mem.writeInt(u64, blob[0..8], hdr.len, .little);
    @memcpy(blob[8..][0..hdr.len], hdr);
    @memcpy(blob[8 + hdr.len ..], &payload);
    try tmp.dir.writeFile(io, .{ .sub_path = "shard.safetensors", .data = blob });

    const path = try tmp.dir.realPathFileAlloc(io, "shard.safetensors", a);
    defer a.free(path);

    var ckpt = try st.Checkpoint.openFile(a, path);
    var keep_maps = ckpt.takeMaps();
    // Closing ckpt after takeMaps must leave keep_maps intact and owned by the caller.
    ckpt.close();

    try std.testing.expectEqual(@as(usize, 1), keep_maps.items.len);
    try std.testing.expectEqual(blob.len, keep_maps.items[0].len);
    try std.testing.expectEqualSlices(u8, &payload, keep_maps.items[0][8 + hdr.len ..]);
    for (keep_maps.items) |m| os.unmapFile(m);
    keep_maps.deinit(a);
}

test "computeScratchLayout covers inferred shared MoE widths and rejects overflows" {
    var c = std.mem.zeroInit(cfg_mod.ModelConfig, .{
        .hidden_size = 1024,
        .intermediate_size = 0,
        .num_layers = 1,
        .vocab_size = 32000,
        .num_heads = 8,
        .num_kv_heads = 4,
        .head_dim = 128,
        .rms_eps = 1e-5,
        .rope_dims = 128,
        .rope_theta = 10000.0,
        .n_routed_experts = 8,
        .num_experts_per_tok = 2,
        .moe_intermediate_size = 2048,
        .moe_shared_intermediate_size = 0,
    });
    c.layer_kinds[0] = .full;
    c.layer_is_moe[0] = true;

    var layers: [1]weights.LayerWeights = .{.{
        .kind = .full,
        .is_moe = true,
        .moe = .{
            .fc1_or_gate = .{ .n_experts = 8, .n = 2048, .k = 1024 },
            .down = .{ .n_experts = 8, .n = 1024, .k = 2048 },
            .has_shared = true,
            .shared_gate = .{ .kind = .bf16, .w = .{}, .n = 1408, .k = 1024 },
            .shared_up = .{ .kind = .bf16, .w = .{}, .n = 1408, .k = 1024 },
            .shared_down = .{ .kind = .bf16, .w = .{}, .n = 1024, .k = 1408 },
        },
    }};

    const layout = try model_init.computeScratchLayout(c, &layers, 16, 4096);
    try std.testing.expectEqual(@as(usize, 16 * 1408 * 4), layout.mlp_gate_bytes);
    try std.testing.expectEqual(@as(usize, 16 * 1408 * 4), layout.mlp_up_bytes);
    try std.testing.expect(layout.act_bytes >= 16 * 1408 * 4);
    try std.testing.expect(layout.x_f16_bytes >= 16 * 2048 * 2);
    try std.testing.expect(layout.tfq3_xrot_bytes >= 16 * 2048 * 4);
    try std.testing.expectEqual(@as(usize, 16 * 2 * 2048 * 4), layout.moe_gate_bytes);

    // Overflowing dimensions return ScratchOverflow instead of wrapping.
    var bad = c;
    bad.vocab_size = std.math.maxInt(usize) / 2;
    try std.testing.expectError(error.ScratchOverflow, model_init.computeScratchLayout(bad, &layers, 16, 4096));

    // TFQ5 ceilDiv covers non-128-aligned rows while preserving 128-aligned group counts.
    try std.testing.expectEqual(@as(u32, 2), model.ceilDiv(192, 128));
    try std.testing.expectEqual(@as(u32, 2), model.ceilDiv(256, 128));
}

var router_backing: [16384]u8 align(64) = @splat(0);

test "loadSwigluMoeLayer refuses a router bias whose length is not the expert count" {
    const a = std.testing.allocator;
    var arena: weights.WeightArena = .{ .a = a, .ctx = undefined, .slab_cap = 0 };
    defer arena.ext_shards.deinit(a);
    // Uploads of slices inside this shard become views of it, so the loader never touches a device.
    try arena.ext_shards.append(a, .{ .base = @intFromPtr(&router_backing), .len = router_backing.len, .buf = .{ .gpu_addr = 0x1000, .len = router_backing.len } });
    var pctx: weights.PackContext = .{ .a = a, .ctx = undefined, .allow_pack = false, .writer = undefined };
    const c: cfg_mod.ModelConfig = .{ .hidden_size = 16, .intermediate_size = 32, .num_layers = 1, .vocab_size = 8, .num_heads = 2, .num_kv_heads = 2, .head_dim = 8, .rms_eps = 1e-6, .rope_dims = 8, .rope_theta = 1e4, .n_routed_experts = 4, .moe_intermediate_size = 8 };
    for ([_][]const u8{ "mlp.gate.e_score_correction_bias", "feed_forward.expert_bias" }) |bias_name| {
        for ([_]usize{ 4, 1, 2, 3, 5, 8 }) |bias_len| {
            var ckpt: st.Checkpoint = .{ .a = a };
            defer ckpt.tensors.deinit(a);
            var off: usize = 0;
            const pfx = if (std.mem.startsWith(u8, bias_name, "mlp.")) "mlp." else "feed_forward.";
            var names: [5][64]u8 = undefined;
            var keys: [5][64]u8 = undefined;
            var bias_off: usize = 0;
            const specs = [_]struct { name: []const u8, dtype: st.DType, shape: []const usize }{
                .{ .name = "gate.weight", .dtype = .bf16, .shape = &.{ 4, 16 } },
                .{ .name = "switch_mlp.gate_proj.weight", .dtype = .bf16, .shape = &.{ 4, 8, 16 } },
                .{ .name = "switch_mlp.up_proj.weight", .dtype = .bf16, .shape = &.{ 4, 8, 16 } },
                .{ .name = "switch_mlp.down_proj.weight", .dtype = .bf16, .shape = &.{ 4, 16, 8 } },
                .{ .name = bias_name, .dtype = .f32, .shape = &.{bias_len} },
            };
            for (specs, 0..) |spec, i| {
                var t = st.Tensor{ .bytes = undefined, .dtype = spec.dtype, .rank = spec.shape.len };
                var n: usize = spec.dtype.byteSize();
                for (spec.shape, 0..) |d, j| {
                    t.shape[j] = d;
                    n *= d;
                }
                if (i == 4) bias_off = off;
                t.bytes = router_backing[off..][0..n];
                off += std.mem.alignForward(usize, n, 64);
                const key = if (i == 4) bias_name else try std.fmt.bufPrint(&keys[i], "{s}{s}", .{ pfx, spec.name });
                try ckpt.tensors.put(a, try std.fmt.bufPrint(&names[i], "layers.0.{s}", .{key}), t);
            }
            if (bias_len == 4) {
                const moe = try weights.loadSwigluMoeLayer(&arena, &pctx, &ckpt, "", 0, c);
                try std.testing.expectEqual(@as(u64, 0x1000 + bias_off), moe.gate_bias.?.ref.gpu_addr);
            } else {
                try std.testing.expectError(error.ShapeMismatch, weights.loadSwigluMoeLayer(&arena, &pctx, &ckpt, "", 0, c));
            }
        }
    }
}
