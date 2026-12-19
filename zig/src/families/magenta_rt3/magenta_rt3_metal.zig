//! Magenta RealTime 3 (google/magenta-realtime-3) native Metal/Zig family root and GPU parity tests.
const std = @import("std");
pub const config = @import("config.zig");
pub const names = @import("names.zig");
pub const stft = @import("stft.zig");
pub const spm = @import("spm.zig");
pub const musiccoca_mapper = @import("musiccoca_mapper.zig");
pub const musiccoca = @import("musiccoca.zig");
pub const ws = @import("ws.zig");
pub const studio_ui = @import("studio_ui.zig");
pub const reference = @import("reference.zig");
pub const gpu = @import("metal/gpu.zig");
pub const kernels = @import("metal/kernels.zig");
pub const weights = @import("metal/weights.zig");
pub const depthformer = @import("metal/depthformer.zig");
pub const spectrostream = @import("metal/spectrostream.zig");
pub const engine = @import("metal/engine.zig");

pub const Engine = engine.Engine;

test {
    _ = config;
    _ = names;
    _ = stft;
    _ = spm;
    _ = musiccoca_mapper;
    _ = musiccoca;
    _ = ws;
    _ = reference;
}

test "magenta_rt3 Metal: RMSNorm, LayerNorm, GEMV+GELU, local sink+DAD attention match FP64 reference" {
    const t = std.testing;
    const g = try gpu.Gpu.open(t.allocator);
    defer g.close();

    // 1. RMSNorm & LayerNorm parity on D=128.
    const D: usize = 128;
    const x_buf = try g.alloc(D * 2);
    const s_bf = try g.alloc(D * 2);
    const s_f32 = try g.alloc(D * 4);
    const b_f32 = try g.alloc(D * 4);
    const y_buf = try g.alloc(D * 2);
    var x_h: [D]f32 = undefined;
    var s_h: [D]f32 = undefined;
    var b_h: [D]f32 = undefined;
    for (0..D) |i| {
        const fi: f32 = @floatFromInt(i);
        x_h[i] = reference.roundBf16(@sin(fi * 0.13) * 1.5);
        s_h[i] = reference.roundBf16(0.75 + 0.01 * fi);
        b_h[i] = 0.05 * @cos(fi * 0.2);
        g.hostTyped(u16, x_buf, D)[i] = reference.f32ToBf16(x_h[i]);
        g.hostTyped(u16, s_bf, D)[i] = reference.f32ToBf16(s_h[i]);
        g.hostTyped(f32, s_f32, D)[i] = s_h[i];
        g.hostTyped(f32, b_f32, D)[i] = b_h[i];
    }
    var ref_y: [D]f32 = undefined;
    reference.rmsNorm(&x_h, &s_h, 1e-6, &ref_y);
    kernels.rmsNorm(g, x_buf, s_bf, y_buf, D, 1e-6);
    try g.flush();
    for (0..D) |i| {
        const got = reference.bf16ToF32(g.hostTyped(u16, y_buf, D)[i]);
        try t.expectApproxEqAbs(ref_y[i], got, 2e-2);
    }

    reference.layerNorm(&x_h, &s_h, &b_h, 1e-6, &ref_y);
    kernels.layerNormF32(g, x_buf, s_f32, b_f32, y_buf, D, 1e-6);
    try g.flush();
    for (0..D) |i| {
        const got = reference.bf16ToF32(g.hostTyped(u16, y_buf, D)[i]);
        try t.expectApproxEqAbs(ref_y[i], got, 2e-2);
    }

    // 2. Local attention with sink_scalar and inference-time DistanceAwareDropout over 3 ring steps.
    const H: usize = 2;
    const HD: usize = 32;
    const W: usize = 4;
    const q_buf = try g.alloc(H * HD * 2);
    const kc_buf = try g.alloc(W * H * HD * 2);
    const vc_buf = try g.alloc(W * H * HD * 2);
    const sk_buf = try g.alloc(H * 4);
    const ao_buf = try g.alloc(H * HD * 2);
    var q_h: [HD]f32 = undefined;
    var k_hist: [3 * HD]f32 = undefined;
    var v_hist: [3 * HD]f32 = undefined;
    for (0..HD) |j| {
        const fj: f32 = @floatFromInt(j);
        q_h[j] = reference.roundBf16(0.2 * @sin(fj * 0.3));
        g.hostTyped(u16, q_buf, H * HD)[j] = reference.f32ToBf16(q_h[j]);
        for (0..3) |s| {
            const fs: f32 = @floatFromInt(s + 1);
            const kv = reference.roundBf16(0.25 * @cos((fj + fs) * 0.2));
            const vv = reference.roundBf16(0.5 * fs + 0.01 * fj);
            k_hist[s * HD + j] = kv;
            v_hist[s * HD + j] = vv;
            g.hostTyped(u16, kc_buf, W * H * HD)[(s * H + 0) * HD + j] = reference.f32ToBf16(kv);
            g.hostTyped(u16, vc_buf, W * H * HD)[(s * H + 0) * HD + j] = reference.f32ToBf16(vv);
        }
    }
    g.hostTyped(f32, sk_buf, H)[0] = 0.75;
    g.hostTyped(f32, sk_buf, H)[1] = -0.5;
    var ref_ao: [HD]f32 = undefined;
    reference.localAttentionHead(&q_h, &k_hist, &v_hist, 3, HD, 0.75, 0.999, 0.9, &ref_ao);
    kernels.localAttn(g, q_buf, kc_buf, vc_buf, sk_buf, ao_buf, H, HD, W, 2, 0.999, 0.9);
    try g.flush();
    for (0..HD) |j| {
        const got = reference.bf16ToF32(g.hostTyped(u16, ao_buf, H * HD)[j]);
        try t.expectApproxEqAbs(ref_ao[j], got, 2e-2);
    }
}

test "magenta_rt3 Metal: synthetic tiny Depthformer multi-step determinism and RVQ round-trip" {
    const t = std.testing;
    const tiny = config.Config{
        .encoder_layers = 2,
        .temporal_layers = 2,
        .depth_layers = 2,
        .model_dim = 64,
        .ffn_dim = 128,
        .num_heads = 2,
        .head_dim = 32,
        .depth_dim = 64,
        .depth_ffn_dim = 128,
        .depth_heads = 2,
        .depth_head_dim = 32,
        .window = 4,
        .mulan_dim = 32,
        .mulan_channels = 12,
        .mulan_vocab = 12 * 1031,
        .regular_channels = 12,
        .regular_vocab = 8448,
        .output_codebooks = 12,
        .codebook_size = 1024,
        .reserved_tokens = 6,
    };
    const eng = try Engine.openSynthetic(t.allocator, tiny, 12345, true);
    defer eng.close();

    // Full-duplex stepAudio + reset + repeat must be bit-identical across frames (zeroing GPU conv history).
    const samp = config.Sampling{ .temperature = 1.0, .top_k = 30, .seed = 7 };
    var in_pcm: [config.samples_per_frame][2]f32 = undefined;
    for (&in_pcm, 0..) |*s, i| {
        const v: f32 = @floatCast(0.25 * @sin(2.0 * std.math.pi * 440.0 * @as(f64, @floatFromInt(i)) / 48000.0));
        s.* = .{ v, -v };
    }
    var run1: [2][config.samples_per_frame][2]f32 = undefined;
    for (0..2) |f| _ = try eng.stepAudio(&in_pcm, null, .bass, .{}, 6, samp, null, &run1[f]);
    try eng.reset();
    for (0..2) |f| {
        var got: [config.samples_per_frame][2]f32 = undefined;
        _ = try eng.stepAudio(&in_pcm, null, .bass, .{}, 6, samp, null, &got);
        try t.expectEqualSlices(u8, std.mem.asBytes(&run1[f]), std.mem.asBytes(&got));
    }

    // RVQ encode/decode GPU check with orthogonal codebook entries.
    const tbl = try eng.g.alloc(8 * 1024 * 256 * 4);
    const lat = try eng.g.alloc(256 * 4);
    const codes = try eng.g.alloc(8 * 4);
    const rec = try eng.g.alloc(256 * 4);
    const td = eng.g.hostTyped(f32, tbl, 8 * 1024 * 256);
    for (0..8) |l| td[(l * 1024 + (l * 37 + 5)) * 256 + l] = 1.0;
    const ld = eng.g.hostTyped(f32, lat, 256);
    for (0..8) |l| ld[l] = 1.0;
    kernels.rvqEncode(eng.g, lat, tbl, codes, 8, 1024, 256);
    kernels.rvqDecode(eng.g, codes, tbl, rec, 8, 1024, 256);
    try eng.g.flush();
    for (0..8) |l| {
        try t.expectEqual(@as(u32, @intCast(l * 37 + 5)), eng.g.hostTyped(u32, codes, 8)[l]);
        try t.expectApproxEqAbs(@as(f32, 1.0), eng.g.hostTyped(f32, rec, 256)[l], 1e-6);
    }
}
