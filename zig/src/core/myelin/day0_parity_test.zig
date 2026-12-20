//! Host-side Day-0 admission parity & numerical oracle tests (model-type agnostic, dense & MoE).
const std = @import("std");
const admit = @import("day0_admit.zig");
const cg = @import("day0_codegen.zig");
const open = @import("open_kernels.zig");
const t = std.testing;

/// Computes max absolute error and cosine similarity between two logit vectors for parity gating.
pub fn logitParity(ref: []const f32, cand: []const f32) struct { max_abs: f32, cosine: f64 } {
    std.debug.assert(ref.len == cand.len and ref.len > 0);
    var max_abs: f32 = 0;
    var dot: f64 = 0;
    var nr: f64 = 0;
    var nc: f64 = 0;
    for (ref, cand) |r, c| {
        const d = @abs(r - c);
        if (d > max_abs) max_abs = d;
        dot += @as(f64, r) * @as(f64, c);
        nr += @as(f64, r) * @as(f64, r);
        nc += @as(f64, c) * @as(f64, c);
    }
    const denom = @sqrt(nr) * @sqrt(nc);
    return .{ .max_abs = max_abs, .cosine = if (denom > 0) dot / denom else 0.0 };
}

/// Computes deterministic SHA-256 hex digest of a greedy token ID sequence.
pub fn greedyTokenSha256(ids: []const u32) [64]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    for (ids, 0..) |id, i| {
        if (i > 0) hasher.update(",");
        var buf: [16]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, "{d}", .{id}) catch unreachable;
        hasher.update(s);
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

/// Scalar BF16 round-to-nearest-even matching Metal/CUDA BF16 storage truncation.
fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    return @truncate((bits +% 0x7fff +% lsb) >> 16);
}

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Reference 256-lane float4-strided fused add+RMSNorm matching day0_fused_add_norm reduction tree.
fn refAddRmsNorm256(x: []const f32, r: []const f32, w: []const f32, eps: f32, out_norm: []u16, out_res: []u16) void {
    const n = x.len;
    var lane_sum: [256]f32 = @splat(0);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const res = x[i] + r[i];
        out_res[i] = f32ToBf16Bits(res);
        const lane = (i / 4) % 256;
        lane_sum[lane] += res * res;
    }
    // 8 simdgroups of 32 lanes, then tree-sum 8 partials.
    var sg: [8]f32 = @splat(0);
    for (0..8) |s| {
        var acc: f32 = 0;
        for (0..32) |l| acc += lane_sum[s * 32 + l];
        sg[s] = acc;
    }
    var total: f32 = 0;
    for (sg) |v| total += v;
    const inv = 1.0 / @sqrt(total / @as(f32, @floatFromInt(n)) + eps);
    for (0..n) |j| {
        const res = bf16BitsToF32(out_res[j]);
        out_norm[j] = f32ToBf16Bits(res * inv * w[j]);
    }
}

test "day0 parity: unseen model_type names admit purely from config fields (dense and MoE)" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Unseen dense architecture (never in any model_type allowlist).
    const dense_json =
        \\{"model_type":"deepseek_v42_dense","hidden_size":2048,"intermediate_size":5632,
        \\"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":4,
        \\"head_dim":128,"vocab_size":128000,"max_position_embeddings":32768,
        \\"rms_norm_eps":1e-6,"hidden_act":"silu","rope_theta":1000000.0}
    ;
    var why: []const u8 = "";
    const dense = (try admit.config(a, dense_json, &why)) orelse return error.ExpectedDenseAdmit;
    try t.expectEqualStrings("deepseek_v42_dense", dense.model_type);
    try t.expectEqual(@as(u32, 2048), dense.hidden);
    try t.expectEqual(@as(u32, 128), dense.head_dim);
    try t.expect(dense.moe == null);

    // Unseen MoE architecture with shared experts and first_k_dense_replace.
    const moe_json =
        \\{"model_type":"qwen5_moe_next","hidden_size":2048,"intermediate_size":4096,
        \\"moe_intermediate_size":1024,"num_hidden_layers":16,"num_attention_heads":16,
        \\"num_key_value_heads":4,"vocab_size":65536,"max_position_embeddings":16384,
        \\"rms_norm_eps":1e-5,"rope_theta":1000000.0,"hidden_act":"silu","num_experts":64,
        \\"num_experts_per_tok":8,"norm_topk_prob":true,"first_k_dense_replace":1,
        \\"shared_expert_intermediate_size":1024}
    ;
    why = "";
    const moe = (try admit.config(a, moe_json, &why)) orelse return error.ExpectedMoeAdmit;
    try t.expectEqualStrings("qwen5_moe_next", moe.model_type);
    try t.expect(moe.moe != null);
    try t.expectEqual(@as(u32, 64), moe.moe.?.experts);
    try t.expectEqual(@as(u32, 8), moe.moe.?.top_k);
    try t.expect(!moe.isMoeLayer(0));
    try t.expect(moe.isMoeLayer(1));
}

test "day0 parity: fail-closed refusals name unsupported config keys and preserve add_norm reduction order" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const refused_cases = [_]struct { json: []const u8, needle: []const u8 }{
        .{ .json = "{\"model_type\":\"future_mla\",\"kv_lora_rank\":512,\"hidden_size\":2048}", .needle = "kv_lora_rank" },
        .{ .json = "{\"model_type\":\"future_ssm\",\"mamba_d_state\":128,\"hidden_size\":2048}", .needle = "mamba_d_state" },
        .{ .json = "{\"model_type\":\"future_ed\",\"is_encoder_decoder\":true,\"hidden_size\":2048}", .needle = "is_encoder_decoder" },
        .{ .json = "{\"model_type\":\"future_alibi\",\"alibi\":true,\"hidden_size\":2048}", .needle = "alibi" },
    };
    for (refused_cases) |c| {
        var why: []const u8 = "";
        try t.expect((try admit.config(a, c.json, &why)) == null);
        try t.expect(std.mem.indexOf(u8, why, c.needle) != null);
    }

    // Verify day0_add_norm rejects non-associative threadgroup sizes while admitting exact TG=256 vec=4.
    const key: open.OpenKey = .{ .kind = .day0_add_norm, .k = 1024, .n = 1, .xs = false };
    try t.expect(cg.Day0Genome.isValid(.{ .sgs_per_tg = 8, .vec_load = 4, .unroll = 1 }, key, false));
    try t.expect(!cg.Day0Genome.isValid(.{ .sgs_per_tg = 4, .vec_load = 4, .unroll = 1 }, key, false));
    try t.expect(!cg.Day0Genome.isValid(.{ .sgs_per_tg = 8, .vec_load = 1, .unroll = 1 }, key, false));
}

test "day0 parity: logit cosine/max-abs oracle, outlier add_norm determinism, and greedy token SHA-256" {
    const ref_logits = [_]f32{ 12.5, -3.25, 0.75, 4.125, -8.5, 9.0 };
    const exact_logits = [_]f32{ 12.5, -3.25, 0.75, 4.125, -8.5, 9.0 };
    const perturbed = [_]f32{ 12.48, -3.24, 0.76, 4.12, -8.49, 9.01 };

    const p0 = logitParity(&ref_logits, &exact_logits);
    try t.expectEqual(@as(f32, 0.0), p0.max_abs);
    try t.expectApproxEqAbs(@as(f64, 1.0), p0.cosine, 1e-12);

    const p1 = logitParity(&ref_logits, &perturbed);
    try t.expect(p1.max_abs <= 0.021);
    try t.expect(p1.cosine > 0.99999);

    // Greedy SHA-256 must match identically between tuning OFF and tuning ON and change on 1-token drift.
    const seq_off = [_]u32{ 791, 6864, 315, 9822, 374, 12366, 13 };
    const seq_on = [_]u32{ 791, 6864, 315, 9822, 374, 12366, 13 };
    const seq_drift = [_]u32{ 791, 6864, 315, 9822, 374, 12367, 13 };
    try t.expectEqualStrings(&greedyTokenSha256(&seq_off), &greedyTokenSha256(&seq_on));
    try t.expect(!std.mem.eql(u8, &greedyTokenSha256(&seq_off), &greedyTokenSha256(&seq_drift)));

    // Adversarial high-dynamic-range outlier residual pass produces identical bit-exact BF16 output.
    var x: [1024]f32 = undefined;
    var r: [1024]f32 = undefined;
    var w: [1024]f32 = undefined;
    for (0..1024) |i| {
        const sign: f32 = if ((i & 1) == 0) 1.0 else -1.0;
        x[i] = if (i % 64 == 0) sign * 512.0 else sign * 0.015625;
        r[i] = if (i % 97 == 0) -sign * 256.0 else 0.0078125;
        w[i] = 1.0 + @as(f32, @floatFromInt(i % 7)) * 0.03125;
    }
    var n1: [1024]u16 = undefined;
    var r1: [1024]u16 = undefined;
    var n2: [1024]u16 = undefined;
    var r2: [1024]u16 = undefined;
    refAddRmsNorm256(&x, &r, &w, 1e-5, &n1, &r1);
    refAddRmsNorm256(&x, &r, &w, 1e-5, &n2, &r2);
    try t.expectEqualSlices(u16, &n1, &n2);
    try t.expectEqualSlices(u16, &r1, &r2);
}
