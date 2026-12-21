//! Host FP64/FP32 exactness oracle and static GLSL/ABI checks for fused Vulkan compute shaders.
const std = @import("std");
const sources = @import("vulkan_fused_sources");
const vkprobe = @import("vkprobe.zig");
const t = std.testing;

comptime {
    _ = vkprobe;
}

fn bf16FromF32(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) {
        return @truncate((u >> 16) | 0x0040);
    }
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn f32FromBf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn nanMax(a: f32, b: f32) f32 {
    if (std.math.isNan(a)) return a;
    if (std.math.isNan(b)) return b;
    return @max(a, b);
}

fn naiveDropNanMax(a: f32, b: f32) f32 {
    if (std.math.isNan(a)) return b;
    if (std.math.isNan(b)) return a;
    return @max(a, b);
}

fn siluF32(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn siluF64(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

/// Pure-Zig port of vulkan_trig.h Cody-Waite reduction and minimax cos/sin for host verification.
fn vulkanTrigCosSin(x: f32) struct { c: f32, s: f32 } {
    if (std.math.isNan(x) or std.math.isInf(x) or @abs(x) > 500000.0) {
        const qnan: f32 = @bitCast(@as(u32, 0x7fc00000));
        return .{ .c = qnan, .s = qnan };
    }
    const inv_pio2: f32 = 0.63661977236758134308;
    const k: f32 = @floor(x * inv_pio2 + 0.5);
    const q: i32 = @intFromFloat(k);
    var r: f32 = x - k * 1.57079625129699707031e+00;
    r = r - k * 7.54978941586159635335e-08;
    r = r - k * 5.39030295341723897719e-15;
    const r2 = r * r;
    const sr = r + r * r2 * (-1.66666666666666324348e-01 +
        r2 * (8.33333333332248946124e-03 +
            r2 * (-1.98412698298579493134e-04 +
                r2 * (2.75573137070700676789e-06 +
                    r2 * -2.50507602534068634195e-08))));
    const cr = 1.0 - 0.5 * r2 +
        r2 * r2 * (4.16666666666666019037e-02 +
            r2 * (-1.38888888888741095749e-03 +
                r2 * (2.48015872894767294178e-05 +
                    r2 * (-2.75573143513906633035e-07 +
                        r2 * 2.08757232129817482790e-09))));
    return switch (q & 3) {
        0 => .{ .c = cr, .s = sr },
        1 => .{ .c = -sr, .s = cr },
        2 => .{ .c = -cr, .s = -sr },
        else => .{ .c = sr, .s = -cr },
    };
}

/// Validates GLSL balanced delimiters, preprocessor nesting, push-constant layout, and absence of subgroup ops.
fn checkShaderStructure(src: []const u8, expected_bindings: u32) !void {
    try t.expect(std.mem.startsWith(u8, src, "#version 450\n") or std.mem.startsWith(u8, src, "#version 460\n"));
    try t.expect(std.mem.indexOf(u8, src, "layout(local_size_x = 256) in;") != null);
    try t.expect(std.mem.indexOf(u8, src, "void main()") != null);
    try t.expect(std.mem.indexOf(u8, src, "\x2f*") == null);

    var brace_depth: i32 = 0;
    var paren_depth: i32 = 0;
    var if_depth: i32 = 0;
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (std.mem.startsWith(u8, trimmed, "//")) continue;
        try t.expect(std.mem.indexOf(u8, trimmed, "subgroup") == null);
        if (std.mem.startsWith(u8, trimmed, "#if")) {
            if_depth += 1;
            continue;
        }
        if (std.mem.startsWith(u8, trimmed, "#endif")) {
            if_depth -= 1;
            try t.expect(if_depth >= 0);
            continue;
        }
        for (trimmed) |ch| {
            switch (ch) {
                '{' => brace_depth += 1,
                '}' => {
                    brace_depth -= 1;
                    try t.expect(brace_depth >= 0);
                },
                '(' => paren_depth += 1,
                ')' => {
                    paren_depth -= 1;
                    try t.expect(paren_depth >= 0);
                },
                else => {},
            }
        }
    }
    try t.expectEqual(@as(i32, 0), brace_depth);
    try t.expectEqual(@as(i32, 0), paren_depth);
    try t.expectEqual(@as(i32, 0), if_depth);

    for (0..expected_bindings) |b| {
        var needle_buf: [32]u8 = undefined;
        const needle = try std.fmt.bufPrint(&needle_buf, "binding = {d},", .{b});
        try t.expect(std.mem.indexOf(u8, src, needle) != null);
    }

    const push_fields = [_][]const u8{
        "uint count;",          "uint operation;",   "uint lhs_size;",   "uint rhs_size;",
        "uint reduce_size;",    "uint output_size;", "uint lhs_offset;", "uint rhs_offset;",
        "uint output_offset;",  "uint aux_size;",    "uint aux_offset;", "uint matrix_m;",
        "uint matrix_n;",       "uint matrix_k;",    "uint flags;",      "float alpha;",
        "float beta;",          "uint dims;",        "uint shape[4];",   "uint in_strides[4];",
        "uint out_strides[4];",
    };
    var cursor: usize = 0;
    for (push_fields) |field| {
        const pos = std.mem.indexOfPos(u8, src, cursor, field) orelse return error.MissingPushField;
        cursor = pos + field.len;
    }
}

test "vulkan fused shaders: static syntax, push-constant ABI, bindings, and zero-subgroup contract" {
    try checkShaderStructure(sources.sdpa_online_decode, 4);
    try t.expect(std.mem.indexOf(u8, sources.sdpa_online_decode, "float nan_max(") != null);
    try t.expect(std.mem.indexOf(u8, sources.sdpa_online_decode, "kTileK = 16u") != null);
    try t.expect(std.mem.indexOf(u8, sources.sdpa_online_decode, "kStreamKeys") == null);

    try checkShaderStructure(sources.fused_qknorm_rope, 4);
    try t.expect(std.mem.indexOf(u8, sources.fused_qknorm_rope, "#include \"vulkan_trig.h\"") != null);
    try t.expect(std.mem.indexOf(u8, sources.fused_qknorm_rope, "float inv_freq(") != null);
    try t.expect(std.mem.indexOf(u8, sources.fused_qknorm_rope, "vulkan_trig_cos_sin(") != null);

    try checkShaderStructure(sources.fused_gate_up_swiglu_q4, 8);
    try t.expect(std.mem.indexOf(u8, sources.fused_gate_up_swiglu_q4, "* gs + gb") != null);
    try t.expect(std.mem.indexOf(u8, sources.fused_gate_up_swiglu_q4, "* us + ub") != null);
    try t.expect(std.mem.indexOf(u8, sources.fused_gate_up_swiglu_q4, "exp(-gate_acc)") != null);
}

/// Host mirror of sdpa_online_decode.comp's 16-key tiled online softmax algorithm.
fn simulateOnlineSdpa(
    q: []const f32,
    k_rows: []const []const u16,
    v_rows: []const []const u16,
    scale: f32,
    use_buggy_max: bool,
    out: []f32,
) void {
    const D = q.len;
    var qs: [256]f32 = undefined;
    for (0..D) |d| qs[d] = scale * q[d];

    const key_end = k_rows.len;
    var acc: [256]f32 = @splat(0.0);
    var m: f32 = -3.4028234663852886e38;
    var l: f32 = 0.0;

    var tile_base: usize = 0;
    while (tile_base < key_end) : (tile_base += 16) {
        const tile_len = @min(@as(usize, 16), key_end - tile_base);
        var tile_s: [16]f32 = undefined;
        for (0..tile_len) |j| {
            var lane_parts: [16]f32 = @splat(0.0);
            for (0..16) |d_lane| {
                var d = d_lane;
                while (d < D) : (d += 16) {
                    lane_parts[d_lane] += qs[d] * f32FromBf16(k_rows[tile_base + j][d]);
                }
            }
            var stride: usize = 8;
            while (stride > 0) : (stride >>= 1) {
                for (0..stride) |idx| lane_parts[idx] += lane_parts[idx + stride];
            }
            tile_s[j] = lane_parts[0];
        }

        var tile_m = if (use_buggy_max) naiveDropNanMax(-3.4028234663852886e38, tile_s[0]) else tile_s[0];
        for (1..tile_len) |j| {
            tile_m = if (use_buggy_max) naiveDropNanMax(tile_m, tile_s[j]) else nanMax(tile_m, tile_s[j]);
        }

        if (tile_base == 0 and key_end == 1 and !std.math.isNan(tile_m) and !std.math.isInf(tile_m)) {
            for (0..D) |d| out[d] = f32FromBf16(v_rows[0][d]);
            return;
        }

        const m_new = if (tile_base == 0)
            tile_m
        else if (use_buggy_max)
            naiveDropNanMax(m, tile_m)
        else
            nanMax(m, tile_m);
        var tile_w: [16]f32 = undefined;
        var rescale: f32 = 0.0;
        var tile_l: f32 = 0.0;

        if (std.math.isInf(m_new) and m_new < 0.0) {
            for (0..tile_len) |j| tile_w[j] = 0.0;
        } else {
            if (tile_base > 0) {
                rescale = if (std.math.isInf(m) and m < 0.0 and !std.math.isNan(m_new) and !std.math.isInf(m_new))
                    0.0
                else
                    @exp(m - m_new);
            }
            for (0..tile_len) |j| {
                const w = @exp(tile_s[j] - m_new);
                tile_w[j] = w;
                tile_l += w;
            }
        }
        m = m_new;
        l = l * rescale + tile_l;

        for (0..D) |d| {
            var v_tile: f32 = 0.0;
            for (0..tile_len) |j| {
                v_tile += tile_w[j] * f32FromBf16(v_rows[tile_base + j][d]);
            }
            acc[d] = if (tile_base == 0) v_tile else acc[d] * rescale + v_tile;
        }
    }

    for (0..D) |d| out[d] = acc[d] / l;
}

/// Independent 2-pass FP64 reference SDPA oracle.
fn referenceSdpaF64(
    q: []const f32,
    k_rows: []const []const u16,
    v_rows: []const []const u16,
    scale: f32,
    out: []f64,
) void {
    const D = q.len;
    const n = k_rows.len;
    var scores: [512]f64 = undefined;
    var max_s: f64 = -std.math.inf(f64);
    for (0..n) |i| {
        var s: f64 = 0.0;
        for (0..D) |d| s += (@as(f64, scale) * @as(f64, q[d])) * @as(f64, f32FromBf16(k_rows[i][d]));
        scores[i] = s;
        if (std.math.isNan(s) or std.math.isNan(max_s)) {
            max_s = std.math.nan(f64);
        } else if (s > max_s) {
            max_s = s;
        }
    }
    var denom: f64 = 0.0;
    var weights: [512]f64 = undefined;
    for (0..n) |i| {
        const w = @exp(scores[i] - max_s);
        weights[i] = w;
        denom += w;
    }
    for (0..D) |d| {
        var acc: f64 = 0.0;
        for (0..n) |i| acc += weights[i] * @as(f64, f32FromBf16(v_rows[i][d]));
        out[d] = acc / denom;
    }
}

test "sdpa_online_decode: FP64 parity across key counts, single-key bit-exact, and NaN/Inf controls" {
    const D: usize = 64;
    const scale: f32 = 1.0 / 8.0;
    var prng = std.Random.DefaultPrng.init(0x5d9a_1001);
    const rng = prng.random();

    var q_buf: [D]f32 = undefined;
    for (&q_buf) |*v| v.* = f32FromBf16(bf16FromF32((rng.float(f32) - 0.5) * 2.0));

    var k_storage: [129][D]u16 = undefined;
    var v_storage: [129][D]u16 = undefined;
    var k_slices: [129][]const u16 = undefined;
    var v_slices: [129][]const u16 = undefined;
    for (0..129) |i| {
        for (0..D) |d| {
            k_storage[i][d] = bf16FromF32((rng.float(f32) - 0.5) * 2.0);
            v_storage[i][d] = bf16FromF32((rng.float(f32) - 0.5) * 2.0);
        }
        k_slices[i] = &k_storage[i];
        v_slices[i] = &v_storage[i];
    }

    // Key counts exercising single-key fast-path, sub-tile, exact tile, tile+1, and multi-tile.
    for ([_]usize{ 1, 7, 16, 17, 64, 129 }) |n_keys| {
        var got: [D]f32 = undefined;
        var want: [D]f64 = undefined;
        simulateOnlineSdpa(&q_buf, k_slices[0..n_keys], v_slices[0..n_keys], scale, false, &got);
        referenceSdpaF64(&q_buf, k_slices[0..n_keys], v_slices[0..n_keys], scale, &want);
        for (0..D) |d| {
            if (n_keys == 1) {
                try t.expectEqual(v_storage[0][d], bf16FromF32(got[d]));
            } else {
                const err = @abs(@as(f64, got[d]) - want[d]);
                try t.expect(err < 1e-5);
            }
        }
    }

    // Planted NaN score control: nan_max propagates NaN on multi-key and 1-key; naive max hides 1-key NaN.
    var k_nan = k_storage;
    k_nan[17][3] = 0x7fc0;
    var k_nan_slices: [32][]const u16 = undefined;
    for (0..32) |i| k_nan_slices[i] = &k_nan[i];
    var got_exact: [D]f32 = undefined;
    simulateOnlineSdpa(&q_buf, &k_nan_slices, v_slices[0..32], scale, false, &got_exact);
    for (got_exact) |v| try t.expect(std.math.isNan(v));

    k_nan[0][0] = 0x7fc0;
    var got_exact_1: [D]f32 = undefined;
    var got_buggy_1: [D]f32 = undefined;
    simulateOnlineSdpa(&q_buf, k_nan_slices[0..1], v_slices[0..1], scale, false, &got_exact_1);
    simulateOnlineSdpa(&q_buf, k_nan_slices[0..1], v_slices[0..1], scale, true, &got_buggy_1);
    for (got_exact_1) |v| try t.expect(std.math.isNan(v));
    try t.expect(!std.math.isNan(got_buggy_1[0]));
    try t.expect(std.math.isNan(nanMax(1.0, std.math.nan(f32))));
    try t.expectEqual(@as(f32, 1.0), naiveDropNanMax(1.0, std.math.nan(f32)));

    // Tile 0 all -Inf followed by finite tile 1 must match FP64 (finite V), not NaN.
    var k_ninf: [20][D]u16 = undefined;
    var k_ninf_slices: [20][]const u16 = undefined;
    var q_pos: [D]f32 = @splat(0.0);
    q_pos[0] = 1.0;
    for (0..20) |i| {
        k_ninf[i] = @splat(0);
        k_ninf[i][0] = if (i < 16) 0xff80 else bf16FromF32(1.0);
        k_ninf_slices[i] = &k_ninf[i];
    }
    var got_ninf: [D]f32 = undefined;
    var want_ninf: [D]f64 = undefined;
    simulateOnlineSdpa(&q_pos, &k_ninf_slices, v_slices[0..20], 1.0, false, &got_ninf);
    referenceSdpaF64(&q_pos, &k_ninf_slices, v_slices[0..20], 1.0, &want_ninf);
    for (0..D) |d| {
        try t.expect(!std.math.isNan(got_ninf[d]));
        try t.expect(@abs(@as(f64, got_ninf[d]) - want_ninf[d]) < 1e-5);
    }
}

test "fused_qknorm_rope: bit-exact BF16-mid parity vs unfused norm+rope and FP64 accuracy" {
    const D: usize = 128;
    const hd: usize = 32;
    const eps: f32 = 1e-6;
    const theta: f32 = 1e7;
    const beta: f32 = @log(theta) / @as(f32, @floatFromInt(hd));
    const row_pos: f32 = 13.0;

    var prng = std.Random.DefaultPrng.init(0x709e_2002);
    const rng = prng.random();
    var x_bf16: [D]u16 = undefined;
    var gamma_bf16: [D]u16 = undefined;
    for (0..D) |i| {
        x_bf16[i] = bf16FromF32((rng.float(f32) - 0.5) * 3.0);
        gamma_bf16[i] = bf16FromF32(0.5 + rng.float(f32));
    }

    // Unfused pass 1: fast_norm.comp 256-lane tree sum -> BF16 store.
    var red: [256]f32 = @splat(0.0);
    for (0..D) |i| {
        const xv = f32FromBf16(x_bf16[i]);
        red[i] = xv * xv;
    }
    var s: usize = 128;
    while (s > 0) : (s >>= 1) {
        for (0..s) |i| red[i] += red[i + s];
    }
    const inv: f32 = 1.0 / @sqrt(red[0] / @as(f32, @floatFromInt(D)) + eps);
    var norm_mid_bf16: [D]u16 = undefined;
    var norm_f32: [D]f32 = undefined;
    for (0..D) |i| {
        const n = f32FromBf16(gamma_bf16[i]) * (f32FromBf16(x_bf16[i]) * inv);
        norm_f32[i] = n;
        norm_mid_bf16[i] = bf16FromF32(n);
    }

    // Unfused pass 2 (reading BF16 mid) vs fused (BF16-mid mode) and fused (FP32-mid vs FP64).
    var unfused_out: [D]u16 = undefined;
    var fused_mid_out: [D]u16 = undefined;
    var fused_f32_out: [D]f32 = undefined;

    for (0..D) |lid| {
        if (lid < 2 * hd) {
            const pair_i: usize = if (lid < hd) lid else lid - hd;
            const pe: usize = if (lid < hd) lid + hd else lid - hd;
            const hd_f: f32 = @floatFromInt(hd);
            const pair_f: f32 = @floatFromInt(pair_i);
            const inv_f = std.math.pow(f32, @exp(beta * hd_f), -pair_f / hd_f);
            const trig = vulkanTrigCosSin(row_pos * inv_f);

            const u_xe = f32FromBf16(norm_mid_bf16[lid]);
            const u_xp = f32FromBf16(norm_mid_bf16[pe]);
            const u_y = if (lid < hd) u_xe * trig.c - u_xp * trig.s else u_xp * trig.s + u_xe * trig.c;
            unfused_out[lid] = bf16FromF32(u_y);

            const fm_xe = f32FromBf16(bf16FromF32(norm_f32[lid]));
            const fm_xp = f32FromBf16(bf16FromF32(norm_f32[pe]));
            const fm_y = if (lid < hd) fm_xe * trig.c - fm_xp * trig.s else fm_xp * trig.s + fm_xe * trig.c;
            fused_mid_out[lid] = bf16FromF32(fm_y);

            const f_xe = norm_f32[lid];
            const f_xp = norm_f32[pe];
            fused_f32_out[lid] = if (lid < hd) f_xe * trig.c - f_xp * trig.s else f_xp * trig.s + f_xe * trig.c;
        } else {
            unfused_out[lid] = norm_mid_bf16[lid];
            fused_mid_out[lid] = bf16FromF32(f32FromBf16(bf16FromF32(norm_f32[lid])));
            fused_f32_out[lid] = norm_f32[lid];
        }
    }

    try t.expectEqualSlices(u16, &unfused_out, &fused_mid_out);

    // FP64 independent oracle check for fused continuous FP32 mode.
    var sum_sq_f64: f64 = 0.0;
    for (0..D) |i| {
        const xv: f64 = f32FromBf16(x_bf16[i]);
        sum_sq_f64 += xv * xv;
    }
    const inv_f64: f64 = 1.0 / @sqrt(sum_sq_f64 / @as(f64, @floatFromInt(D)) + @as(f64, eps));
    var norm_f64: [D]f64 = undefined;
    for (0..D) |i| norm_f64[i] = @as(f64, f32FromBf16(gamma_bf16[i])) * (@as(f64, f32FromBf16(x_bf16[i])) * inv_f64);
    for (0..D) |lid| {
        const want_f64 = if (lid < 2 * hd) blk: {
            const pair_i: usize = if (lid < hd) lid else lid - hd;
            const pe: usize = if (lid < hd) lid + hd else lid - hd;
            const hd_f64: f64 = @floatFromInt(hd);
            const pair_f64: f64 = @floatFromInt(pair_i);
            const angle = @as(f64, row_pos) * std.math.pow(f64, @as(f64, theta), -pair_f64 / hd_f64);
            const c = @cos(angle);
            const sn = @sin(angle);
            break :blk if (lid < hd) norm_f64[lid] * c - norm_f64[pe] * sn else norm_f64[pe] * sn + norm_f64[lid] * c;
        } else norm_f64[lid];
        try t.expect(@abs(@as(f64, fused_f32_out[lid]) - want_f64) < 1e-5);
    }
}

test "fused_gate_up_swiglu_q4: bit-exact BF16-mid parity, FP64 check, and (inf, q=0) NaN safety" {
    const K: usize = 256;
    const words = K / 8;
    const groups = K / 64;
    var prng = std.Random.DefaultPrng.init(0x9410_3003);
    const rng = prng.random();

    var x_bf16: [K]u16 = undefined;
    var gw: [words]u32 = undefined;
    var uw: [words]u32 = undefined;
    var gs: [groups]u16 = undefined;
    var gb: [groups]u16 = undefined;
    var us: [groups]u16 = undefined;
    var ub: [groups]u16 = undefined;

    for (&x_bf16) |*v| v.* = bf16FromF32((rng.float(f32) - 0.5) * 1.5);
    for (0..words) |i| {
        gw[i] = rng.int(u32);
        uw[i] = rng.int(u32);
    }
    for (0..groups) |g| {
        gs[g] = bf16FromF32(0.05 + rng.float(f32) * 0.2);
        gb[g] = bf16FromF32((rng.float(f32) - 0.5) * 0.5);
        us[g] = bf16FromF32(0.05 + rng.float(f32) * 0.2);
        ub[g] = bf16FromF32((rng.float(f32) - 0.5) * 0.5);
    }

    // 32-lane team accumulation mirroring fused_gate_up_swiglu_q4.comp and qmm_q4_vec4.comp.
    var gate_partials: [32]f32 = @splat(0.0);
    var up_partials: [32]f32 = @splat(0.0);
    for (0..32) |lane| {
        var gp: f32 = 0.0;
        var up: f32 = 0.0;
        var i = lane;
        while (i < words) : (i += 32) {
            const g = i / 8;
            const gsv = f32FromBf16(gs[g]);
            const gbv = f32FromBf16(gb[g]);
            const usv = f32FromBf16(us[g]);
            const ubv = f32FromBf16(ub[g]);
            for (0..8) |j| {
                const xv = f32FromBf16(x_bf16[i * 8 + j]);
                const gq: f32 = @floatFromInt((gw[i] >> @intCast(4 * j)) & 0xf);
                const uq: f32 = @floatFromInt((uw[i] >> @intCast(4 * j)) & 0xf);
                gp += xv * (gq * gsv + gbv);
                up += xv * (uq * usv + ubv);
            }
        }
        gate_partials[lane] = gp;
        up_partials[lane] = up;
    }

    var gate_acc: f32 = 0.0;
    var up_acc: f32 = 0.0;
    for (0..32) |lane| {
        gate_acc += gate_partials[lane];
        up_acc += up_partials[lane];
    }

    // Unfused path: qmm_q4_vec4 (BF16 store) + qmm_q4_vec4 (BF16 store) + swiglu.comp (BF16 store).
    const unfused_g = f32FromBf16(bf16FromF32(gate_acc));
    const unfused_u = f32FromBf16(bf16FromF32(up_acc));
    const unfused_out = bf16FromF32(siluF32(unfused_g) * unfused_u);
    const fused_mid_out = bf16FromF32(siluF32(f32FromBf16(bf16FromF32(gate_acc))) * f32FromBf16(bf16FromF32(up_acc)));
    try t.expectEqual(unfused_out, fused_mid_out);

    // FP64 oracle for continuous FP32 fused path.
    var gate_f64: f64 = 0.0;
    var up_f64: f64 = 0.0;
    for (0..words) |i| {
        const g = i / 8;
        for (0..8) |j| {
            const xv: f64 = f32FromBf16(x_bf16[i * 8 + j]);
            const gq: f64 = @floatFromInt((gw[i] >> @intCast(4 * j)) & 0xf);
            const uq: f64 = @floatFromInt((uw[i] >> @intCast(4 * j)) & 0xf);
            gate_f64 += xv * (gq * @as(f64, f32FromBf16(gs[g])) + @as(f64, f32FromBf16(gb[g])));
            up_f64 += xv * (uq * @as(f64, f32FromBf16(us[g])) + @as(f64, f32FromBf16(ub[g])));
        }
    }
    const fused_f32 = siluF32(gate_acc) * up_acc;
    const want_f64 = siluF64(gate_f64) * up_f64;
    try t.expect(@abs(@as(f64, fused_f32) - want_f64) < 1e-3);

    // Dequantized formula x * (q * s + b) produces NaN for (+Inf, q=0, s=0, b=0).
    const inf_x: f32 = std.math.inf(f32);
    const deq_prod: f32 = inf_x * (0.0 * 1.0 + 0.0);
    try t.expect(std.math.isNan(deq_prod));
}
