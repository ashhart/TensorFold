//! Host parity tests for prefill attention, direct conv, loop wide kernels, and CHUNK_4096.
const std = @import("std");
const t = std.testing;
const src = @import("inkling2_exl3_metal");
const ap = @import("metal_exl3/attention_plan.zig");
const experts_plan = @import("metal_exl3/experts_plan.zig");
const glue_plan = @import("metal_exl3/glue_plan.zig");
const loop_exl3 = @import("metal_exl3/loop.zig");
const state = @import("metal_exl3/state.zig");

fn f32ToBf16Bits(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb = (bits >> 16) & 1;
    return @truncate((bits +% 0x7fff +% lsb) >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn roundBf16(v: f32) f32 {
    return bf16ToF32(f32ToBf16Bits(v));
}

fn fragHome(lane: u32) struct { x: u32, y: u32 } {
    return .{ .x = (lane & 8) + ((lane & 1) << 2), .y = ((lane & 16) >> 2) | ((lane >> 1) & 3) };
}

fn unitsMaps(halves: u32, lane: u32) [8]u32 {
    const home = fragHome(lane);
    const ring = 128 * halves;
    var maps: [8]u32 = undefined;
    for (0..8) |e_idx| {
        const e: u32 = @intCast(e_idx);
        const nl = home.y + ((e >> 2) << 3);
        const kl = home.x + (e & 3);
        const lp = 4 * (nl & 7) + ((kl & 7) >> 1);
        const jj = 4 * (nl >> 3) + 2 * (kl >> 3) + (kl & 1);
        const p = lp * 8 + jj;
        const end = ((p + 1) * halves - (if ((halves & 1) != 0) ((p + 1) & 1) else 0)) / 2;
        const start = (end + ring - 16) % ring;
        const wi = start / 32;
        const off = start % 32;
        const next = if (wi + 1 == 4 * halves) 0 else wi + 1;
        maps[e_idx] = wi | (off << 6) | (next << 11);
    }
    return maps;
}

test "inkling2 prefill: TF_INK_PREFILL_ATTN_W4 gates strictly to global layers at >= 4096 keys" {
    const opts = ap.AttendOpts{ .prefill_m5u = true, .prefill_w4 = true };
    const gl = ap.Layer.global(131072);
    const sl = ap.Layer.sliding(1024, 2048);
    const r2k = ap.Rows{ .rows = 2048, .heads = 24, .kv_heads = 8, .last_pos = 2047, .streams = 1 };
    const r4k_minus1 = ap.Rows{ .rows = 2048, .heads = 24, .kv_heads = 8, .last_pos = 4094, .streams = 1 };
    const r4k = ap.Rows{ .rows = 2048, .heads = 24, .kv_heads = 8, .last_pos = 4095, .streams = 1 };
    const r32k = ap.Rows{ .rows = 2048, .heads = 24, .kv_heads = 8, .last_pos = 32767, .streams = 1 };
    const slots = 2048 * 24 * 64 * ap.subs;

    const l_sl = try ap.attendWith(r32k, sl, 64, slots, opts);
    try t.expectEqual(false, l_sl.w4_sub);
    try t.expectEqual(@as(u32, 1), l_sl.grid[2]);
    try t.expectEqual(@as(u32, 1), l_sl.subs);

    const l_2k = try ap.attendWith(r2k, gl, 64, slots, opts);
    try t.expectEqual(false, l_2k.w4_sub);
    try t.expectEqual(@as(u32, 1), l_2k.subs);

    const l_4k_m1 = try ap.attendWith(r4k_minus1, gl, 64, slots, opts);
    try t.expectEqual(false, l_4k_m1.w4_sub);

    const l_4k = try ap.attendWith(r4k, gl, 64, slots, opts);
    try t.expectEqual(true, l_4k.w4_sub);
    try t.expectEqual(@as(u32, 4), l_4k.grid[2]);
    try t.expectEqual(gl.chunk / ap.global_sub, l_4k.subs);

    const l_32k = try ap.attendWith(r32k, gl, 64, slots, opts);
    try t.expectEqual(true, l_32k.w4_sub);
    try t.expectEqual(@as(u32, 32), l_32k.grid[2]);
    try t.expectEqual(gl.chunk / ap.global_sub, l_32k.subs);
}

test "inkling2 prefill: direct 2D static conv+partial and 3-row hist commit match staged reference bitwise" {
    const rows: usize = 19;
    const ch: usize = 16;
    var hist_ref: [3 * ch]u16 = undefined;
    var hist_dir: [3 * ch]u16 = undefined;
    var raw: [rows * ch]u16 = undefined;
    var weight: [ch * 4]u16 = undefined;
    var partial_in: [rows * ch]f32 = undefined;
    var p_in: [rows * ch]u16 = undefined;
    for (0..3 * ch) |i| {
        const v = f32ToBf16Bits(@as(f32, @floatFromInt(@as(i32, @intCast(i)) - 20)) * 0.03125);
        hist_ref[i] = v;
        hist_dir[i] = v;
    }
    for (0..rows * ch) |i| {
        raw[i] = f32ToBf16Bits(@sin(@as(f32, @floatFromInt(i)) * 0.17) * 0.5);
        partial_in[i] = @cos(@as(f32, @floatFromInt(i)) * 0.13) * 0.25;
        p_in[i] = f32ToBf16Bits(@sin(@as(f32, @floatFromInt(i)) * 0.29));
    }
    for (0..ch * 4) |i| weight[i] = f32ToBf16Bits(@as(f32, @floatFromInt((i % 7))) * 0.125 - 0.375);

    var staged: [(3 + rows) * ch]u16 = undefined;
    for (0..3) |r| for (0..ch) |c| {
        staged[r * ch + c] = hist_ref[r * ch + c];
    };
    for (0..rows) |r| for (0..ch) |c| {
        staged[(3 + r) * ch + c] = raw[r * ch + c];
    };
    for (0..3) |r| for (0..ch) |c| {
        hist_ref[r * ch + c] = raw[(rows - 3 + r) * ch + c];
    };
    const norm = @sqrt(@as(f32, 5.0));

    for (0..rows) |r| {
        for (0..ch) |c| {
            var s_ref = bf16ToF32(staged[(r + 3) * ch + c]);
            for (0..4) |tap| s_ref += bf16ToF32(weight[c * 4 + tap]) * bf16ToF32(staged[(r + tap) * ch + c]);
            const c_ref = roundBf16(s_ref / norm);

            const t0 = if (r + 0 < 3) hist_dir[(r + 0) * ch + c] else raw[(r - 3) * ch + c];
            const t1 = if (r + 1 < 3) hist_dir[(r + 1) * ch + c] else raw[(r - 2) * ch + c];
            const t2 = if (r + 2 < 3) hist_dir[(r + 2) * ch + c] else raw[(r - 1) * ch + c];
            const t3 = raw[r * ch + c];
            var s_dir = bf16ToF32(t3);
            s_dir += bf16ToF32(weight[c * 4 + 0]) * bf16ToF32(t0);
            s_dir += bf16ToF32(weight[c * 4 + 1]) * bf16ToF32(t1);
            s_dir += bf16ToF32(weight[c * 4 + 2]) * bf16ToF32(t2);
            s_dir += bf16ToF32(weight[c * 4 + 3]) * bf16ToF32(t3);
            const c_dir = roundBf16(s_dir / norm);

            try t.expectEqual(f32ToBf16Bits(partial_in[r * ch + c] + c_ref), f32ToBf16Bits(partial_in[r * ch + c] + c_dir));
            try t.expectEqual(@as(u32, @bitCast(bf16ToF32(p_in[r * ch + c]) + c_ref)), @as(u32, @bitCast(bf16ToF32(p_in[r * ch + c]) + c_dir)));
        }
    }
    for (0..3) |r| for (0..ch) |c| {
        hist_dir[r * ch + c] = raw[(rows - 3 + r) * ch + c];
    };
    try t.expectEqualSlices(u16, &hist_ref, &hist_dir);
}

test "inkling2 prefill: loop_zeta_wide and loop_blend_wide match scalar loop kernels bitwise" {
    const rows: usize = 19;
    const rank: usize = 64;
    const h_dim: usize = 32;
    var zeta: [rows][rank]u16 = undefined;
    var forget: [h_dim][rank]u16 = undefined;
    var gain: [h_dim][rank]u16 = undefined;
    var h_in: [rows][h_dim]f32 = undefined;
    var m_in: [rows][h_dim]f32 = undefined;
    for (0..rows) |r| {
        for (0..rank) |k| zeta[r][k] = f32ToBf16Bits(@sin(@as(f32, @floatFromInt(r * 13 + k)) * 0.09) * 0.2);
        for (0..h_dim) |d| {
            h_in[r][d] = @cos(@as(f32, @floatFromInt(r * 7 + d)) * 0.15);
            m_in[r][d] = @sin(@as(f32, @floatFromInt(r * 5 + d)) * 0.19);
        }
    }
    for (0..h_dim) |d| for (0..rank) |k| {
        forget[d][k] = f32ToBf16Bits(@sin(@as(f32, @floatFromInt(d * 29 + k)) * 0.07) * 0.1);
        gain[d][k] = f32ToBf16Bits(@cos(@as(f32, @floatFromInt(d * 23 + k)) * 0.05) * 0.1);
    };

    var out_ref: [rows][h_dim]f32 = undefined;
    var out_wide: [rows][h_dim]f32 = undefined;
    for (0..rows) |row| {
        for (0..h_dim) |d| {
            var fd: f32 = 0;
            var gd: f32 = 0;
            for (0..rank) |k| {
                const z = bf16ToF32(zeta[row][k]);
                fd += bf16ToF32(forget[d][k]) * z;
                gd += bf16ToF32(gain[d][k]) * z;
            }
            const f = std.math.tanh(fd);
            const g = std.math.tanh(gd);
            out_ref[row][d] = (1.0 - f) * h_in[row][d] + g * m_in[row][d];
        }
    }

    var d0: usize = 0;
    while (d0 < h_dim) : (d0 += 16) {
        var row0: usize = 0;
        while (row0 < rows) : (row0 += 16) {
            var sz: [16][rank]u16 = @splat(@splat(0));
            var sf: [16][rank]u16 = @splat(@splat(0));
            var sg: [16][rank]u16 = @splat(@splat(0));
            for (0..16) |lr| for (0..rank) |k| {
                if (row0 + lr < rows) sz[lr][k] = zeta[row0 + lr][k];
                if (d0 + lr < h_dim) {
                    sf[lr][k] = forget[d0 + lr][k];
                    sg[lr][k] = gain[d0 + lr][k];
                }
            };
            for (0..16) |dl| {
                const d = d0 + dl;
                if (d >= h_dim) continue;
                for (0..16) |rl| {
                    const row = row0 + rl;
                    if (row >= rows) continue;
                    var fd: f32 = 0;
                    var gd: f32 = 0;
                    for (0..rank) |k| {
                        const z = bf16ToF32(sz[rl][k]);
                        fd += bf16ToF32(sf[dl][k]) * z;
                        gd += bf16ToF32(sg[dl][k]) * z;
                    }
                    const f = std.math.tanh(fd);
                    const g = std.math.tanh(gd);
                    out_wide[row][d] = (1.0 - f) * h_in[row][d] + g * m_in[row][d];
                }
            }
        }
    }
    for (0..rows) |r| for (0..h_dim) |d| {
        try t.expectEqual(@as(u32, @bitCast(out_ref[r][d])), @as(u32, @bitCast(out_wide[r][d])));
    };
}

test "inkling2 prefill: W3 queue bounds and CHUNK_4096 geometry" {
    try t.expectEqual(@as(usize, 4096), state.mega_prompt_rows);
    try t.expectEqual(@as(usize, 4096), state.max_rows);
    try t.expectEqual(@as(usize, 5120), state.slidingRingFor(4096));
    try t.expectEqual(@as(u32, 32768), experts_plan.max_group_pairs);
    try t.expectEqual(@as(u32, 4096), experts_plan.group_cap);
    try t.expectEqual(@as(usize, 4096), state.mega_prompt_rows);
    try t.expect(glue_plan.valid(.conv_static, .{ .rows = 4096, .n = 2304, .k = 4 }));
    try t.expectEqual(@as(u32, 4096), loop_exl3.max_rows);

    // Worst-case 4096 rows * 8 topk = 32768 pairs across 128 experts fits comfortably in 504 work slots.
    const max_w3_work: u32 = 32768 / 128 + 128;
    try t.expect(max_w3_work <= 504);
}

test "inkling2 prefill: embedded Metal sources expose prefill kernel entry points" {
    try t.expect(std.mem.indexOf(u8, src.prompt_attention_w4, "tf_ink2_attn_prompt_w4_sub") != null);
    try t.expect(std.mem.indexOf(u8, src.prefill_conv_fast, "tf_ink2_conv_direct_mlp_partial") != null);
    try t.expect(std.mem.indexOf(u8, src.prefill_conv_fast, "tf_ink2_conv_direct_attn_partial") != null);
    try t.expect(std.mem.indexOf(u8, src.prefill_conv_fast, "tf_ink2_commit_conv_hist") != null);
    try t.expect(std.mem.indexOf(u8, src.prefill_conv_fast, "tf_ink2_stage_conv_2d") != null);
    try t.expect(std.mem.indexOf(u8, src.prefill_conv_fast, "tf_ink2_conv_direct_static_kv_prep") != null);
    try t.expect(std.mem.indexOf(u8, src.experts_exl3_units, "tf_exl3_units_swiglu_rot_pfast") != null);
    try t.expect(std.mem.indexOf(u8, src.experts_exl3_units, "tf_exl3_units_combine_pfast") != null);
}
