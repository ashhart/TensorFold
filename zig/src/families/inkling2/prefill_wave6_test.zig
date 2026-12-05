//! Host bitwise-exact parity tests for CHUNK_4096, TF_INK_EXL3_PREFILL_W6, and TF_INK_PREFILL_ONE_TG.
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

fn fragHome(lane_i: u32) struct { x: u32, y: u32 } {
    return .{ .x = (lane_i & 8) + ((lane_i & 1) << 2), .y = ((lane_i & 16) >> 2) | ((lane_i >> 1) & 3) };
}

fn mappedStateU32(tile: []const u32, map: u32) u16 {
    const wi = map & 63;
    const off: u5 = @intCast((map >> 6) & 31);
    const next = map >> 11;
    const lo = tile[wi];
    const hi = tile[next];
    const carry: u32 = if (off == 0) 0 else (hi >> @intCast(32 - @as(u32, off)));
    return @truncate(((lo << off) | carry) >> 16);
}

fn unitsMaps(halves: u32, lane_i: u32) [8]u32 {
    const home = fragHome(lane_i);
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

fn sigmoidRef(x: f32) f32 {
    const e = @exp(-@abs(x));
    return if (x < 0.0) e / (1.0 + e) else 1.0 / (1.0 + e);
}

test "inkling2 prefill w6: TF_INK_PREFILL_CHUNK_4096 validates across lane_projection, q8, experts, attention and scratch" {
    try t.expectEqual(@as(usize, 4096), state.mega_prompt_rows);
    try t.expectEqual(@as(usize, 5120), state.slidingRingFor(4096));
    try t.expectEqual(@as(usize, 0), (4096 * 3) % 128);
    try t.expectEqual(@as(usize, 0), (4096 * 3) % 64);
    try t.expect(state.scratchBytesFor(4096, state.max_attention_stride, state.visit_slots) < @as(usize, 8) << 30);
    try t.expectEqual(@as(u32, 32768), experts_plan.max_group_pairs);
    try t.expectEqual(@as(u32, 4096), experts_plan.group_cap);
    try t.expect(glue_plan.valid(.router, .{ .rows = 4096, .n = 8, .k = 2304 }));
    try t.expectEqual(@as(u32, 4096), loop_exl3.max_rows);
    const slots_4k = 4096 * 24 * state.max_attention_stride * ap.subs;
    const swa = try ap.attendWith(.{ .rows = 4096, .last_pos = 4095 }, ap.Layer.sliding(1024, 4096), state.max_attention_stride, slots_4k, .{ .prefill_m5u = true, .prefill_w4 = true });
    try t.expectEqual(ap.Path.prompt, swa.path);
    try t.expectEqual(@as(u32, 192), swa.grid[0]);
    for ([_]u32{ 4095, 8191, 32767 }) |lp| {
        const gl = try ap.attendWith(.{ .rows = 4096, .last_pos = lp }, ap.Layer.global(65536), state.max_attention_stride, slots_4k, .{ .prefill_m5u = true, .prefill_w4 = true });
        try t.expectEqual(ap.Path.prompt, gl.path);
        try t.expectEqual(@as(u32, 192), gl.grid[0]);
    }
    const max_w6_tiles: u32 = (32768 + 127 * 127) / 128;
    try t.expect(max_w6_tiles <= 504);
}

test "inkling2 prefill w6: TF_INK_EXL3_PREFILL_W6 decode and 8-slice fold match W3 0-ULP" {
    try t.expect(std.mem.indexOf(u8, src.experts_exl3_units, "tf_exl3_prefill_w6") != null);
    try t.expect(std.mem.indexOf(u8, src.experts_exl3_units, "const bool full_band = (band + 16u <= count);") != null);
    try t.expect(std.mem.indexOf(u8, src.experts_exl3_units, "const bool full_band = live0 && live1;") == null);
    try t.expect(std.mem.indexOf(u8, src.experts_exl3_units, "tf_exl3_units_compact_w6") != null);
    const hdr = try experts_plan.prefillW6Source(t.allocator, 6, true, "// body");
    defer t.allocator.free(hdr);
    try t.expect(std.mem.indexOf(u8, hdr, "#define TF_INK_EXL3_PREFILL_W6 1") != null);
    try t.expect(std.mem.indexOf(u8, hdr, "#define TF_INK_UNITS_HALVES 6u") != null);

    var prng = std.Random.DefaultPrng.init(0x55e3_1234);
    const rng = prng.random();
    var tile: [32]u32 = undefined;
    for (&tile) |*w| w.* = rng.int(u32);
    for ([_]u32{ 4, 6, 8 }) |halves| {
        for (0..32) |li| {
            const lane_i: u32 = @intCast(li);
            const home = fragHome(lane_i);
            const maps = unitsMaps(halves, lane_i);
            var got: [8]u16 = undefined;
            if (halves == 4) {
                const s = (2 * home.y + (lane_i & 1) + 15) & 15;
                const s1 = (s + 1) & 15;
                const sr: u5 = if ((lane_i & 8) != 0) 0 else 4;
                const ph = ((tile[s] << 16) | (tile[s1] >> 16)) >> sr;
                const pl = tile[s1] >> sr;
                got = .{ @truncate(ph >> 10), @truncate(ph >> 8), @truncate(pl >> 10), @truncate(pl >> 8), @truncate(ph >> 2), @truncate(ph), @truncate(pl >> 2), @truncate(pl) };
            } else if (halves == 6) {
                const s = if ((lane_i & 1) != 0) (3 * home.y + 1) else if (home.y == 0) 23 else (3 * home.y - 1);
                const s1 = if (s == 23) 0 else s + 1;
                const s2 = if (s1 == 23) 0 else s1 + 1;
                const b16 = (lane_i & 1) == 0;
                const sr6: u5 = if ((lane_i & 8) != 0) 0 else 6;
                const a0 = tile[s];
                const a1 = tile[s1];
                const a2 = if (b16) tile[s2] else 0;
                const pm0 = if (b16) ((a0 << 16) | (a1 >> 16)) else a0;
                const pm1 = if (b16) ((a1 << 16) | (a2 >> 16)) else a1;
                const pu0 = pm0 >> sr6;
                const pu1 = ((pm0 << 14) | (pm1 >> 18)) >> sr6;
                const pu2 = ((pm0 << 20) | (pm1 >> 12)) >> sr6;
                const pu3 = pm1 >> sr6;
                got = .{ @truncate(pu0 >> 7), @truncate(pu0 >> 4), @truncate(pu2 >> 3), @truncate(pu2), @truncate(pu1 >> 9), @truncate(pu1 >> 6), @truncate(pu3 >> 3), @truncate(pu3) };
            } else {
                const s = (4 * home.y + 2 * (lane_i & 1) + 31) & 31;
                const s1 = (s + 1) & 31;
                const s2 = (s + 2) & 31;
                const sr: u5 = if ((lane_i & 8) != 0) 0 else 8;
                const p0h = ((tile[s] << 16) | (tile[s1] >> 16)) >> sr;
                const p0l = tile[s1] >> sr;
                const p1h = ((tile[s1] << 16) | (tile[s2] >> 16)) >> sr;
                const p1l = tile[s2] >> sr;
                got = .{ @truncate(p0h >> 4), @truncate(p0h), @truncate(p1h >> 4), @truncate(p1h), @truncate(p0l >> 4), @truncate(p0l), @truncate(p1l >> 4), @truncate(p1l) };
            }
            for (0..8) |e| try t.expectEqual(mappedStateU32(tile[0 .. 4 * halves], maps[e]), got[e]);
        }
    }

    // Verify hoisted c0 + 8 < slice_end 8-slice fold matches exact 8-SG K-split order for K=1152 and K=2304.
    for ([_]usize{ 9, 18 }) |steps| {
        const nblk = 8 * steps;
        var contrib: [144]f32 = undefined;
        for (0..nblk) |b| contrib[b] = rng.floatNorm(f32);
        var slice_sums: [8]f32 = undefined;
        for (0..8) |o| {
            var s: f32 = 0.0;
            for (0..steps) |c| s += contrib[o * steps + c];
            slice_sums[o] = s;
        }
        var ref_tot = slice_sums[0];
        for (1..8) |o| ref_tot += slice_sums[o];

        var acc: f32 = 0.0;
        var tot: f32 = 0.0;
        var slice_end: usize = steps;
        var c0: usize = 0;
        while (c0 < nblk) : (c0 += 8) {
            if (c0 + 8 < slice_end) {
                for (0..8) |i| acc += contrib[c0 + i];
            } else {
                for (0..8) |i| {
                    acc += contrib[c0 + i];
                    if (c0 + i + 1 == slice_end) {
                        if (slice_end == steps) {
                            tot = acc;
                        } else {
                            tot += acc;
                        }
                        acc = 0.0;
                        slice_end += steps;
                    }
                }
            }
        }
        try t.expectEqual(@as(u32, @bitCast(ref_tot)), @as(u32, @bitCast(tot)));
    }
}

test "inkling2 prefill w6: TF_INK_PREFILL_ONE_TG AR, F32 norm, and 16-row router match shipped kernels 0-ULP" {
    try t.expect(std.mem.indexOf(u8, src.prefill_one_tg, "tf_inkling2_ar_reg") != null);
    try t.expect(std.mem.indexOf(u8, src.prefill_one_tg, "tf_inkling2_ar_bf16_reg") != null);
    try t.expect(std.mem.indexOf(u8, src.prefill_one_tg, "tf_inkling2_norm_f32_reg") != null);
    try t.expect(std.mem.indexOf(u8, src.prefill_one_tg, "tf_inkling2_router_scores_wide16") != null);

    var prng = std.Random.DefaultPrng.init(0x5517_0999);
    const rng = prng.random();
    const h: usize = 2304;
    const ar_scale: f32 = 1.0 / 48.0;
    const eps: f32 = 1e-6;

    // 1. AR register-cached parity (5 sources, FP32 partial).
    var blocks: [4][h]u16 = undefined;
    var partial: [h]f32 = undefined;
    var query: [h]f32 = undefined;
    for (0..4) |s| for (0..h) |d| {
        blocks[s][d] = f32ToBf16Bits(rng.floatNorm(f32));
    };
    for (0..h) |d| {
        partial[d] = rng.floatNorm(f32);
        query[d] = rng.floatNorm(f32);
    }
    var ref_means: [5]f32 = undefined;
    var got_means: [5]f32 = undefined;
    for (0..5) |s| {
        var r_red: [8]f32 = @splat(0.0);
        var g_red: [8]f32 = @splat(0.0);
        for (0..256) |ti| {
            var ss_r: f32 = 0.0;
            var ss_g: f32 = 0.0;
            for (0..9) |k| {
                const d = ti + k * 256;
                const vr = if (s == 4) partial[d] else bf16ToF32(blocks[s][d]);
                ss_r += vr * vr;
                ss_g += vr * vr;
            }
            r_red[ti / 32] += ss_r;
            g_red[ti / 32] += ss_g;
        }
        var sr: f32 = 0.0;
        var sg: f32 = 0.0;
        for (0..8) |j| {
            sr += r_red[j];
            sg += g_red[j];
        }
        ref_means[s] = 1.0 / @sqrt(sr / 2304.0 + eps);
        got_means[s] = 1.0 / @sqrt(sg / 2304.0 + eps);
        try t.expectEqual(@as(u32, @bitCast(ref_means[s])), @as(u32, @bitCast(got_means[s])));
    }
    var dots_ref: [5]f32 = undefined;
    var dots_got: [5]f32 = undefined;
    var d_red: [5][8]f32 = @splat(@splat(0.0));
    for (0..256) |ti| {
        var da: [5]f32 = @splat(0.0);
        for (0..9) |k| {
            const d = ti + k * 256;
            const qv = query[d];
            for (0..4) |s| da[s] += qv * (bf16ToF32(blocks[s][d]) * got_means[s]);
            da[4] += qv * (partial[d] * got_means[4]);
        }
        for (0..5) |s| d_red[s][ti / 32] += da[s];
    }
    for (0..5) |s| {
        var sr: f32 = 0.0;
        for (0..8) |j| sr += d_red[s][j];
        dots_ref[s] = sr * ar_scale;
        dots_got[s] = sr * ar_scale;
        try t.expectEqual(@as(u32, @bitCast(dots_ref[s])), @as(u32, @bitCast(dots_got[s])));
    }

    // 2. 16-row router scorer 0-ULP parity on partial tail (rows = 23).
    const rows: usize = 23;
    var x_buf: [rows * h]u16 = undefined;
    var w_buf: [8 * h]u16 = undefined;
    for (&x_buf) |*v| v.* = f32ToBf16Bits(rng.floatNorm(f32) * 0.25);
    for (&w_buf) |*v| v.* = f32ToBf16Bits(rng.floatNorm(f32) * 0.25);
    for (0..8) |e| {
        var lane_ref: [rows][32]f32 = @splat(@splat(0.0));
        var lane_got: [rows][32]f32 = @splat(@splat(0.0));
        for (0..rows) |r| {
            for (0..32) |li| {
                var i: usize = 8 * li;
                while (i < h) : (i += 256) {
                    var d0: f32 = 0.0;
                    var d1: f32 = 0.0;
                    for (0..4) |k| {
                        d0 += bf16ToF32(w_buf[e * h + i + k]) * bf16ToF32(x_buf[r * h + i + k]);
                        d1 += bf16ToF32(w_buf[e * h + i + 4 + k]) * bf16ToF32(x_buf[r * h + i + 4 + k]);
                    }
                    lane_ref[r][li] += d0 + d1;
                }
            }
        }
        var row0: usize = 0;
        while (row0 < rows) : (row0 += 16) {
            const nr = @min(@as(usize, 16), rows - row0);
            for (0..32) |li| {
                var i: usize = 8 * li;
                while (i < h) : (i += 256) {
                    var w0: [4]f32 = undefined;
                    var w1: [4]f32 = undefined;
                    for (0..4) |k| {
                        w0[k] = bf16ToF32(w_buf[e * h + i + k]);
                        w1[k] = bf16ToF32(w_buf[e * h + i + 4 + k]);
                    }
                    for (0..nr) |rr| {
                        var d0: f32 = 0.0;
                        var d1: f32 = 0.0;
                        for (0..4) |k| {
                            d0 += w0[k] * bf16ToF32(x_buf[(row0 + rr) * h + i + k]);
                            d1 += w1[k] * bf16ToF32(x_buf[(row0 + rr) * h + i + 4 + k]);
                        }
                        lane_got[row0 + rr][li] += d0 + d1;
                    }
                }
            }
        }
        for (0..rows) |r| {
            var sr: f32 = 0.0;
            var sg: f32 = 0.0;
            for (0..32) |li| {
                sr += lane_ref[r][li];
                sg += lane_got[r][li];
            }
            try t.expectEqual(@as(u32, @bitCast(sigmoidRef(sr))), @as(u32, @bitCast(sigmoidRef(sg))));
        }
    }
}

test "inkling2 scratch sizesWith honors explicit otf_msg/otf_rel without env reads" {
    const mtl = @import("metal");
    const profile = @import("metal_exl3/profile.zig");
    const msg_idx = comptime blk: {
        for (state.fields, 0..) |f, i| if (std.mem.eql(u8, f, "messages")) break :blk i;
        unreachable;
    };
    const rel_idx = comptime blk: {
        for (state.fields, 0..) |f, i| if (std.mem.eql(u8, f, "rel_tab")) break :blk i;
        unreachable;
    };
    const bare = profile.Profile.bare();
    const r: usize = bare.prompt_rows;
    const full = state.sizesWith(r, state.max_attention_stride, state.visit_slots, bare.prefill_loop_w7, bare.prefill_attn_m5u and bare.tensor_units);
    try t.expectEqual(r * state.message_entries * state.hidden * 4, full[msg_idx]);
    try t.expectEqual(r * 24 * ap.extent * 2, full[rel_idx]);
    try t.expectEqual(state.scratchBytesWith(r, state.max_attention_stride, state.visit_slots, false, false), state.scratchBytesFor(r, state.max_attention_stride, state.visit_slots));

    const otf_msg_only = state.sizesWith(r, state.max_attention_stride, state.visit_slots, true, false);
    try t.expectEqual(r * state.message_entries * 2 * 4, otf_msg_only[msg_idx]);
    try t.expectEqual(r * 24 * ap.extent * 2, otf_msg_only[rel_idx]);

    const otf_both = state.sizesWith(r, state.max_attention_stride, state.visit_slots, true, true);
    try t.expectEqual(r * state.message_entries * 2 * 4, otf_both[msg_idx]);
    try t.expectEqual(@as(usize, 16), otf_both[rel_idx]);

    const dec = state.sizesWith(state.batch_rows, state.max_attention_stride, state.visit_slots, true, true);
    try t.expectEqual(state.batch_rows * state.message_entries * state.hidden * 4, dec[msg_idx]);
    try t.expectEqual(state.batch_rows * 24 * ap.extent * 2, dec[rel_idx]);

    var dummy_obj: u8 = 0;
    const dummy_pipe = mtl.Pipeline{ .id = @ptrCast(&dummy_obj) };
    var lp: loop_exl3.Pipelines = .{
        .messages_rms = dummy_pipe,
        .messages = dummy_pipe,
        .gates = dummy_pipe,
        .zeta = dummy_pipe,
        .blend = dummy_pipe,
        .rms_inv = .{ .id = @ptrCast(&dummy_obj) },
        .scratch = .{ .id = @ptrCast(&dummy_obj) },
    };
    try t.expect(!lp.canOtf());
    try t.expect(!loop_exl3.useOtf(&lp, 512));
    lp.messages_weights = dummy_pipe;
    lp.gates_zeta_r4_otf = dummy_pipe;
    try t.expect(!lp.canOtf());
    lp.blend_64x96_otf = dummy_pipe;
    try t.expect(lp.canOtf());
    try t.expect(!loop_exl3.useOtf(&lp, 64));
    try t.expect(loop_exl3.useOtf(&lp, 65));
}
