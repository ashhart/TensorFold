//! Host bitwise parity, ABI, and aliasing tests for fused EXL3 SwiGLU + rotate_in.
const std = @import("std");
const src = @import("inkling2_exl3_metal");

const hadamard_norm: f32 = 0.08838834764831845;

const SwigluArgsAbi = extern struct { pairs: u32, inter: u32, gate_cap: f32, up_cap: f32 };
const ExpertDescAbi = extern struct {
    trellis: u64,
    su: u64,
    sv: u64,
    bias: u64,
    tile_k_stride: u64,
    tile_n_stride: u64,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
    has_bias: u32,
    reserved: u32,
};

const ScaleKind = enum { f16, words };

const ExpertParams = struct {
    sv_g: []const u16,
    sv_g_kind: ScaleKind,
    bias_g: ?[]const u16,
    sv_u: []const u16,
    sv_u_kind: ScaleKind,
    bias_u: ?[]const u16,
    su_d: []const u16,
    su_d_kind: ScaleKind,
};

/// IEEE-754 binary32 to bfloat16 round-to-nearest-even, matching Metal bfloat(x).
fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7fff + lsb);
    return @truncate(rounded >> 16);
}

fn bf16ToF32(bf: u16) f32 {
    return @bitCast(@as(u32, bf) << 16);
}

fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

/// Exact mirror of exl3_projection.metal::tf_exl3_scale.
fn exl3Scale(p: []const u16, i: usize, kind: ScaleKind) f32 {
    return switch (kind) {
        .words => if (((p[i / 16] >> @as(u4, @intCast(i % 16))) & 1) != 0) -1.0 else 1.0,
        .f16 => f16BitsToF32(p[i]),
    };
}

/// Exact 7-stage 128-point Hadamard butterfly mirroring exl3_projection.metal::tf_exl3_hadamard.
fn exl3Hadamard128(tile: *[128]f32) void {
    var v: [32][4]f32 = undefined;
    for (0..32) |lane| {
        for (0..4) |j| v[lane][j] = tile[lane + 32 * j];
    }
    var d: usize = 1;
    while (d < 32) : (d *= 2) {
        var next: [32][4]f32 = undefined;
        for (0..32) |lane| {
            for (0..4) |j| {
                const peer = v[lane ^ d][j];
                next[lane][j] = if ((lane & d) != 0) peer - v[lane][j] else v[lane][j] + peer;
            }
        }
        v = next;
    }
    for (0..32) |lane| {
        const a = v[lane][0];
        const b = v[lane][1];
        const c = v[lane][2];
        const dv = v[lane][3];
        const e = a + b;
        const f = a - b;
        const g = c + dv;
        const h = c - dv;
        tile[lane + 0] = e + g;
        tile[lane + 32] = f + h;
        tile[lane + 64] = e - g;
        tile[lane + 96] = f - h;
    }
}

/// Exact mirror of experts_exl3_units.metal::exl3_epi_term.
fn exl3EpiTerm(val: f32, sv: []const u16, n: usize, kind: ScaleKind, bias: ?[]const u16) f32 {
    var out = (val * hadamard_norm) * exl3Scale(sv, n, kind);
    if (bias) |b| out += f16BitsToF32(b[n]);
    return out;
}

/// Exact mirror of experts_exl3_units.metal::exl3_epi_swiglu.
fn exl3EpiSwiglu(gate_in: f32, up_in: f32, gate_cap: f32, up_cap: f32) f32 {
    const sigmoid: f32 = 1.0 / (1.0 + @exp(-gate_in));
    const gate: f32 = std.math.tanh(gate_in / gate_cap) * gate_cap;
    const up: f32 = std.math.tanh(up_in / up_cap) * up_cap;
    return (gate * sigmoid) * up;
}

/// Unfused chain: tf_exl3_units_swiglu -> bf16 act DRAM -> tf_exl3_rotate_in(down) -> half down_x.
fn runUnfused(
    sums_g: []const f32,
    sums_u: []const f32,
    ids: []const u32,
    experts: []const ExpertParams,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
    act_bf_dram: []u16,
    down_x_out: []u16,
) void {
    const pairs = ids.len;
    for (0..pairs) |pair| {
        const ep = experts[ids[pair]];
        var base: usize = 0;
        while (base < inter) : (base += 128) {
            var vg: [128]f32 = undefined;
            var vu: [128]f32 = undefined;
            @memcpy(&vg, sums_g[pair * inter + base ..][0..128]);
            @memcpy(&vu, sums_u[pair * inter + base ..][0..128]);
            exl3Hadamard128(&vg);
            exl3Hadamard128(&vu);
            for (0..128) |c| {
                const n = base + c;
                const rg = exl3EpiTerm(vg[c], ep.sv_g, n, ep.sv_g_kind, ep.bias_g);
                const ru = exl3EpiTerm(vu[c], ep.sv_u, n, ep.sv_u_kind, ep.bias_u);
                const y = exl3EpiSwiglu(bf16ToF32(f32ToBf16(rg)), bf16ToF32(f32ToBf16(ru)), gate_cap, up_cap);
                act_bf_dram[pair * inter + n] = f32ToBf16(y);
            }
        }
    }
    for (0..pairs) |pair| {
        const ep = experts[ids[pair]];
        var base: usize = 0;
        while (base < inter) : (base += 128) {
            var vd: [128]f32 = undefined;
            for (0..128) |c| {
                const k = base + c;
                vd[c] = bf16ToF32(act_bf_dram[pair * inter + k]) * exl3Scale(ep.su_d, k, ep.su_d_kind);
            }
            exl3Hadamard128(&vd);
            for (0..128) |c| {
                down_x_out[pair * inter + base + c] = f32ToF16Bits(vd[c] * hadamard_norm);
            }
        }
    }
}

/// Fused kernel simulation mirroring tf_exl3_units_swiglu_rot threadgroup execution.
fn runFused(
    sums_g: []const f32,
    sums_u: []const f32,
    ids: []const u32,
    experts: []const ExpertParams,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
    round_act_bf16: bool,
    down_x_out: []u16,
) void {
    const pairs = ids.len;
    for (0..pairs) |pair| {
        const ep = experts[ids[pair]];
        var base: usize = 0;
        while (base < inter) : (base += 128) {
            var rot: [2][128]f32 = undefined;
            for (0..2) |sg| {
                var v: [128]f32 = undefined;
                const s_buf = if (sg == 0) sums_g else sums_u;
                @memcpy(&v, s_buf[pair * inter + base ..][0..128]);
                exl3Hadamard128(&v);
                const sv = if (sg == 0) ep.sv_g else ep.sv_u;
                const kind = if (sg == 0) ep.sv_g_kind else ep.sv_u_kind;
                const bias = if (sg == 0) ep.bias_g else ep.bias_u;
                for (0..128) |c| rot[sg][c] = exl3EpiTerm(v[c], sv, base + c, kind, bias);
            }
            var act_bf: [128]u16 = undefined;
            var act_f32: [128]f32 = undefined;
            for (0..64) |t| {
                var c: usize = t;
                while (c < 128) : (c += 64) {
                    const y = exl3EpiSwiglu(bf16ToF32(f32ToBf16(rot[0][c])), bf16ToF32(f32ToBf16(rot[1][c])), gate_cap, up_cap);
                    act_bf[c] = f32ToBf16(y);
                    act_f32[c] = y;
                }
            }
            var vd: [128]f32 = undefined;
            for (0..32) |lane| {
                for (0..4) |j| {
                    const idx = lane + 32 * j;
                    const x = if (round_act_bf16) bf16ToF32(act_bf[idx]) else act_f32[idx];
                    vd[idx] = x * exl3Scale(ep.su_d, base + idx, ep.su_d_kind);
                }
            }
            exl3Hadamard128(&vd);
            for (0..32) |lane| {
                for (0..4) |j| {
                    const idx = lane + 32 * j;
                    down_x_out[pair * inter + base + idx] = f32ToF16Bits(vd[idx] * hadamard_norm);
                }
            }
        }
    }
}

test "exl3 swiglu rot: shader source, ABI sizes, and down_x scratch non-aliasing invariants" {
    try std.testing.expect(std.mem.indexOf(u8, src.experts_exl3_units, "#if TF_INK_EXL3_FUSE_SWIGLU_ROT") != null);
    try std.testing.expect(std.mem.indexOf(u8, src.experts_exl3_units, "void tf_exl3_units_swiglu_rot(") != null);
    try std.testing.expect(std.mem.indexOf(u8, src.experts_exl3_units, "inline void exl3_epi_rotate_in(") != null);
    try std.testing.expect(std.mem.indexOf(u8, src.experts_exl3_units, "constant Exl3EpiSwigluArgs& a [[buffer(7)]]") != null);
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(SwigluArgsAbi));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(ExpertDescAbi));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(ExpertDescAbi, "su"));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(ExpertDescAbi, "su_signs"));
    for ([_][3]usize{ .{ 2304, 1280, 8 }, .{ 2304, 1280, 64 }, .{ 128, 128, 1 }, .{ 128, 256, 8 }, .{ 1280, 2304, 16 } }) |cfg| {
        const hidden = cfg[0];
        const inter = cfg[1];
        const pairs = cfg[2];
        const gu_x_aligned = (pairs * hidden * 2 + 15) & ~@as(usize, 15);
        const down_x_bytes = pairs * inter * 2;
        const down_x_aligned = (down_x_bytes + 15) & ~@as(usize, 15);
        const exl3_need = @max(gu_x_aligned + pairs * inter * 4 * 2, down_x_aligned + pairs * hidden * 4);
        const down_x_off: usize = if (inter > hidden) std.mem.alignForward(usize, exl3_need, 256) else 0;
        const down_x_end = down_x_off + down_x_bytes;
        const sums_g_off = gu_x_aligned;
        const sums_u_end = gu_x_aligned + pairs * inter * 8;
        const sums_d_off = down_x_aligned;
        const sums_d_end = down_x_aligned + pairs * hidden * 4;
        try std.testing.expect(down_x_end <= sums_g_off or down_x_off >= sums_u_end);
        try std.testing.expect(down_x_end <= sums_d_off or down_x_off >= sums_d_end);
        try std.testing.expectEqual(@as(usize, 0), down_x_off % 16);
    }
}

test "exl3 swiglu rot: bitwise exact half parity across f16 and packed-words su at inter=1280" {
    const gpa = std.testing.allocator;
    const inter: usize = 1280;
    const pairs: usize = 8;
    const num_experts: usize = 6;
    var prng = std.Random.DefaultPrng.init(0x5357_4947_4c55_0131);
    const rng = prng.random();

    const sums_g = try gpa.alloc(f32, pairs * inter);
    defer gpa.free(sums_g);
    const sums_u = try gpa.alloc(f32, pairs * inter);
    defer gpa.free(sums_u);
    for (sums_g, sums_u) |*g, *u| {
        g.* = (rng.float(f32) * 2.0 - 1.0) * 40.0;
        u.* = (rng.float(f32) * 2.0 - 1.0) * 40.0;
    }

    var sv_g_bufs: [num_experts][]u16 = undefined;
    var sv_u_bufs: [num_experts][]u16 = undefined;
    var su_d_bufs: [num_experts][]u16 = undefined;
    var bias_g_bufs: [num_experts]?[]u16 = @splat(null);
    var bias_u_bufs: [num_experts]?[]u16 = @splat(null);
    var experts: [num_experts]ExpertParams = undefined;
    defer for (0..num_experts) |e| {
        gpa.free(sv_g_bufs[e]);
        gpa.free(sv_u_bufs[e]);
        gpa.free(su_d_bufs[e]);
        if (bias_g_bufs[e]) |b| gpa.free(b);
        if (bias_u_bufs[e]) |b| gpa.free(b);
    };

    for (0..num_experts) |e| {
        const su_kind: ScaleKind = if ((e & 1) == 0) .f16 else .words;
        const sv_g_kind: ScaleKind = if ((e % 3) == 0) .words else .f16;
        const sv_u_kind: ScaleKind = if ((e % 3) == 1) .words else .f16;
        sv_g_bufs[e] = try gpa.alloc(u16, if (sv_g_kind == .words) inter / 16 else inter);
        sv_u_bufs[e] = try gpa.alloc(u16, if (sv_u_kind == .words) inter / 16 else inter);
        su_d_bufs[e] = try gpa.alloc(u16, if (su_kind == .words) inter / 16 else inter);
        for (sv_g_bufs[e]) |*w| w.* = if (sv_g_kind == .words) rng.int(u16) else f32ToF16Bits((rng.float(f32) * 2.0 - 1.0) * 2.0);
        for (sv_u_bufs[e]) |*w| w.* = if (sv_u_kind == .words) rng.int(u16) else f32ToF16Bits((rng.float(f32) * 2.0 - 1.0) * 2.0);
        for (su_d_bufs[e]) |*w| w.* = if (su_kind == .words) rng.int(u16) else f32ToF16Bits((rng.float(f32) * 2.0 - 1.0) * 3.0);
        if ((e % 2) == 0) {
            bias_g_bufs[e] = try gpa.alloc(u16, inter);
            bias_u_bufs[e] = try gpa.alloc(u16, inter);
            for (bias_g_bufs[e].?, bias_u_bufs[e].?) |*bg, *bu| {
                bg.* = f32ToF16Bits((rng.float(f32) * 2.0 - 1.0) * 0.5);
                bu.* = f32ToF16Bits((rng.float(f32) * 2.0 - 1.0) * 0.5);
            }
        }
        experts[e] = .{
            .sv_g = sv_g_bufs[e],
            .sv_g_kind = sv_g_kind,
            .bias_g = bias_g_bufs[e],
            .sv_u = sv_u_bufs[e],
            .sv_u_kind = sv_u_kind,
            .bias_u = bias_u_bufs[e],
            .su_d = su_d_bufs[e],
            .su_d_kind = su_kind,
        };
    }

    const ids = [_]u32{ 0, 1, 2, 3, 4, 5, 1, 0 };
    const act_dram = try gpa.alloc(u16, pairs * inter);
    defer gpa.free(act_dram);
    const ref_out = try gpa.alloc(u16, pairs * inter);
    defer gpa.free(ref_out);
    const fused_out = try gpa.alloc(u16, pairs * inter);
    defer gpa.free(fused_out);
    const unrounded_out = try gpa.alloc(u16, pairs * inter);
    defer gpa.free(unrounded_out);

    runUnfused(sums_g, sums_u, &ids, &experts, inter, 30.0, 60.0, act_dram, ref_out);
    runFused(sums_g, sums_u, &ids, &experts, inter, 30.0, 60.0, true, fused_out);
    try std.testing.expectEqualSlices(u16, ref_out, fused_out);

    // Positive control: skipping the intermediate bf16 round must diverge from unfused rotate_in(down).
    runFused(sums_g, sums_u, &ids, &experts, inter, 30.0, 60.0, false, unrounded_out);
    var diffs: usize = 0;
    for (ref_out, unrounded_out) |a, b| if (a != b) {
        diffs += 1;
    };
    try std.testing.expect(diffs > 0);
}

test "exl3 swiglu rot: bitwise exact half parity on edge values (negatives, subnormals, large magnitudes)" {
    const gpa = std.testing.allocator;
    const inter: usize = 256;
    const pairs: usize = 8;
    const edge_vals = [_]f32{
        0.0,                             -0.0,                            1e-7,                            -1e-7,
        @bitCast(@as(u32, 0x0001_0000)), @bitCast(@as(u32, 0x8001_0000)), @bitCast(@as(u32, 0x3f80_8000)), @bitCast(@as(u32, 0x3f81_8000)),
        1.0e-4,                          -1.0e-4,                         0.25,                            -0.25,
        3.5,                             -3.5,                            29.9,                            -29.9,
        120.0,                           -120.0,                          2000.0,                          -2000.0,
        65504.0,                         -65504.0,                        1.0e5,                           -1.0e5,
    };
    const edge_f16_scales = [_]u16{
        0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3c00, 0xbc00,
        0x4000, 0xc000, 0x5bff, 0xdbff, 0x7bff, 0xfbff, 0x3555, 0xb555,
    };
    const edge_sign_words = [_]u16{ 0x0000, 0xffff, 0xaaaa, 0x5555, 0x0f0f, 0xf0f0, 0x1357, 0x9bdf };

    const sums_g = try gpa.alloc(f32, pairs * inter);
    defer gpa.free(sums_g);
    const sums_u = try gpa.alloc(f32, pairs * inter);
    defer gpa.free(sums_u);
    for (0..pairs) |p| {
        for (0..inter) |c| {
            sums_g[p * inter + c] = edge_vals[(p * 7 + c) % edge_vals.len];
            sums_u[p * inter + c] = edge_vals[(p * 11 + c * 3 + 5) % edge_vals.len];
        }
    }

    var sv_f16: [inter]u16 = undefined;
    var sv_words: [inter / 16]u16 = undefined;
    var su_f16: [inter]u16 = undefined;
    var su_words: [inter / 16]u16 = undefined;
    var bias_edge: [inter]u16 = undefined;
    for (0..inter) |i| {
        sv_f16[i] = edge_f16_scales[i % edge_f16_scales.len];
        su_f16[i] = edge_f16_scales[(i * 5 + 3) % edge_f16_scales.len];
        bias_edge[i] = edge_f16_scales[(i * 3 + 1) % 10];
    }
    for (0..inter / 16) |w| {
        sv_words[w] = edge_sign_words[w % edge_sign_words.len];
        su_words[w] = edge_sign_words[(w + 3) % edge_sign_words.len];
    }

    const experts = [_]ExpertParams{
        .{ .sv_g = &sv_f16, .sv_g_kind = .f16, .bias_g = &bias_edge, .sv_u = &sv_f16, .sv_u_kind = .f16, .bias_u = null, .su_d = &su_f16, .su_d_kind = .f16 },
        .{ .sv_g = &sv_words, .sv_g_kind = .words, .bias_g = null, .sv_u = &sv_words, .sv_u_kind = .words, .bias_u = &bias_edge, .su_d = &su_words, .su_d_kind = .words },
        .{ .sv_g = &sv_f16, .sv_g_kind = .f16, .bias_g = null, .sv_u = &sv_words, .sv_u_kind = .words, .bias_u = null, .su_d = &su_words, .su_d_kind = .words },
        .{ .sv_g = &sv_words, .sv_g_kind = .words, .bias_g = &bias_edge, .sv_u = &sv_f16, .sv_u_kind = .f16, .bias_u = &bias_edge, .su_d = &su_f16, .su_d_kind = .f16 },
    };
    const ids = [_]u32{ 0, 1, 2, 3, 1, 0, 3, 2 };
    const act_dram = try gpa.alloc(u16, pairs * inter);
    defer gpa.free(act_dram);
    const ref_out = try gpa.alloc(u16, pairs * inter);
    defer gpa.free(ref_out);
    const fused_out = try gpa.alloc(u16, pairs * inter);
    defer gpa.free(fused_out);

    for ([_][2]f32{ .{ 30.0, 60.0 }, .{ 4.0, 4.0 } }) |caps| {
        runUnfused(sums_g, sums_u, &ids, &experts, inter, caps[0], caps[1], act_dram, ref_out);
        runFused(sums_g, sums_u, &ids, &experts, inter, caps[0], caps[1], true, fused_out);
        try std.testing.expectEqualSlices(u16, ref_out, fused_out);
    }
}
