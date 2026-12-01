//! Host-only Mini window, ring, tau and dispatch/ABI checks; no Metal import.
const std = @import("std");
const p = @import("attention_plan.zig");
const t = std.testing;

fn tau(pos: usize) f64 {
    return 1 + 0.1 * @log(@max(@as(f64, @floatFromInt(pos + 1)) / 8192, 1));
}

test "inkling2 metal ABI matches the shaders" {
    try t.expectEqual(@as(usize, 24), @sizeOf(p.Seg));
    try t.expectEqual(@as(usize, 36), @sizeOf(p.PrepArgs));
    try t.expectEqual(@as(usize, 40), @sizeOf(p.AttnArgs));
    try t.expectEqual(@as(usize, 160), @sizeOf(p.AttnSlotsArgs));
    try t.expectEqual(@as(usize, 28), @sizeOf(p.MergeArgs));
    try t.expectEqual(@as(usize, 32), @sizeOf(p.PromptArgs));
    try t.expectEqual(@as(usize, 20), @sizeOf(p.RelTableFromRawArgs));
    try t.expectEqual(@as(usize, 24), @sizeOf(p.KvTarget));
    try t.expectEqual(@as(usize, 40), @sizeOf(p.StaticKvConvPrepArgs));
    try t.expectEqual(@as(u32, 24), (p.Rows{ .rows = 1, .last_pos = 0 }).heads);
    try t.expectEqual(@as(u32, 8), (p.Rows{ .rows = 1, .last_pos = 0 }).kv_heads);
    try t.expectEqual(@as(f32, 8192), (p.Prep{}).floor);
}

test "inkling2 metal Mini ring and window boundaries" {
    try t.expectEqual(@as(u32, 1024), p.ringFor(1024, 1));
    try t.expectEqual(@as(u32, 1088), p.ringFor(1024, 2));
    try t.expectEqual(@as(u32, 3072), p.Layer.sliding(1024, 2048).ring);
    const l = p.Layer.sliding(1024, 1);
    try t.expectEqual(@as(u32, 33), p.slotsFor(l, 1048576));
    try t.expectEqual(@as(?usize, 31), p.partialSlot(l, 31, 1023));
    try t.expectEqual(@as(?usize, null), p.partialSlot(l, 32, 1023));
    try t.expectEqual(@as(?usize, 32), p.partialSlot(l, 32, 1024));
    try t.expectEqual(@as(?usize, 31), p.partialSlot(l, 63, 2047));
    try t.expectEqual(@as(usize, 1023), @as(usize, 8191) % 1024);
    try t.expectEqual(@as(usize, 0), @as(usize, 8192) % 8192);
}

test "inkling2 metal tau starts strictly above its 8192 floor" {
    try t.expectEqual(@as(f64, 1), tau(0));
    try t.expectEqual(@as(f64, 1), tau(8191));
    try t.expect(tau(8192) > 1);
    try t.expectApproxEqAbs(1 + 0.1 * @log(@as(f64, 2)), tau(16383), 1e-15);
}

test "inkling2 metal decode and prompt dispatch geometry" {
    const sl = p.Layer.sliding(1024, 8);
    const sr = p.Rows{ .rows = 8, .last_pos = 4095, .streams = 2 };
    const sd = try p.attend(sr, sl, 33, 8 * 24 * 33);
    try t.expectEqual(p.Path.decode, sd.path);
    try t.expectEqual([3]u32{ 8, 33, 4 }, sd.grid);
    try t.expectEqual([3]u32{ 192, 1, 1 }, sd.merge_grid);
    try t.expectEqual(@as(u32, 192), sd.threads);
    const gl = p.Layer.global(1048576);
    try t.expectEqual(@as(u32, 16384), gl.chunk);
    try t.expectEqual(@as(u32, 1024), p.Layer.global(65536).chunk);
    try t.expectEqual(@as(u32, 4096), p.Layer.global(262144).chunk);
    try t.expectEqual(@as(u32, 32), p.decodeChunk(1023, 64));
    try t.expectEqual(@as(u32, 32), p.decodeChunk(2047, 64));
    try t.expectEqual(@as(u32, 64), p.decodeChunk(2048, 64));
    try t.expectEqual(@as(u32, 128), p.decodeChunk(8191, 64));
    try t.expectEqual(@as(u32, 512), p.decodeChunk(32767, 64));
    try t.expectEqual(@as(u32, 16384), p.decodeChunk(1048575, 64));
    const one = p.Rows{ .rows = 1, .last_pos = 1048575 };
    const gd = try p.attend(one, gl, 64, 24 * 64 * p.subs - 1);
    try t.expectEqual(p.Path.prompt, gd.path);
    try t.expectEqual([3]u32{ 1, 8, 64 }, gd.grid);
    try t.expectEqual(@as(u32, 256), gd.threads);
    const streamed = p.Rows{ .rows = 1, .last_pos = 1048575, .streams = 2 };
    const scalar = try p.attend(streamed, gl, 64, 0);
    try t.expectEqual(p.Path.decode, scalar.path);
    try t.expectEqual([3]u32{ 8, 64, 1 }, scalar.grid);
    const nine = try p.attend(.{ .rows = 9, .last_pos = 1048575 }, gl, 64, 9 * 24 * 64 * p.subs);
    try t.expectEqual([3]u32{ 8, 64, 5 }, nine.grid);
    const sixteen = try p.attend(.{ .rows = 16, .last_pos = 1048575 }, gl, 64, 16 * 24 * 64 * p.subs);
    try t.expectEqual([3]u32{ 8, 64, 8 }, sixteen.grid);
    try t.expectError(error.Inkling2Partials, p.attend(streamed, gl, 63, 0));
    const prompt = try p.attend(.{ .rows = 130, .last_pos = 20000 }, gl, 2, 130 * 24 * 2);
    try t.expectEqual(p.Path.prompt, prompt.path);
    try t.expectEqual([3]u32{ 4, 8, 2 }, prompt.grid); // ceil(130 * 3 / 128)
    const sl_prompt = try p.attend(.{ .rows = 512, .last_pos = 20000 }, p.Layer.sliding(1024, 512), 64, 0);
    try t.expectEqual(p.Path.prompt, sl_prompt.path);
    try t.expectEqual([3]u32{ 12, 8, 1 }, sl_prompt.grid);
    try t.expectEqual(@as(u32, 1), sl_prompt.partials_rh);
    const sl_mid = try p.attend(.{ .rows = 40, .last_pos = 20000 }, p.Layer.sliding(1024, 40), 2, 0);
    try t.expectEqual(p.Path.prompt, sl_mid.path);
    try t.expectEqual(@as(u32, 1), sl_mid.partials_rh);
    const sl_decode = try p.attend(.{ .rows = 32, .last_pos = 20000 }, p.Layer.sliding(1024, 32), 64, 0);
    try t.expectEqual(p.Path.decode, sl_decode.path);
}

fn roundBf16(x: f32) f32 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7f80_0000) == 0x7f80_0000) {
        if ((u & 0x007f_ffff) != 0) return @bitCast((u & 0xffff_0000) | 0x0040_0000);
        return x;
    }
    const r = u +% 0x7fff +% ((u >> 16) & 1);
    return @bitCast(r & 0xffff_0000);
}

fn scalarChunkPartial(scores_log2: []const f32, vals: []const f32, from: usize, to: usize) struct { m: f32, l: f32, o: f32 } {
    var top: f32 = -std.math.inf(f32);
    var total: f32 = 0;
    var acc: f32 = 0;
    for (from..to) |kp| {
        const s = scores_log2[kp];
        const next = @max(top, s);
        const a0 = @exp2(top - next);
        const b0 = roundBf16(@exp2(s - next));
        total = total * a0 + b0;
        acc = acc * a0 + b0 * vals[kp];
        top = next;
    }
    return .{ .m = top, .l = total, .o = acc };
}

fn mergeOrdered(scores_log2: []const f32, vals: []const f32, pos: usize, stride: u32, chunk_max: u32, sink_log2: f32, gate: f32) f32 {
    const chunk = p.decodeChunkCapped(pos, stride, chunk_max);
    var mm: f32 = -std.math.inf(f32);
    var ll: f32 = 0;
    var o: f32 = 0;
    const last_c = pos / chunk;
    for (0..last_c + 1) |c| {
        const from = c * chunk;
        const to = @min(pos + 1, (c + 1) * chunk);
        const part = scalarChunkPartial(scores_log2, vals, from, to);
        const mn = @max(mm, part.m);
        const x = @exp2(mm - mn);
        const y = @exp2(part.m - mn);
        ll = ll * x + part.l * y;
        o = o * x + part.o * y;
        mm = mn;
    }
    const mf = @max(mm, sink_log2);
    const a0 = @exp2(mm - mf);
    const out = o * a0 / (ll * a0 + @exp2(sink_log2 - mf));
    return roundBf16(out * (1.0 / (1.0 + @exp(-gate))));
}

test "TF_INK_DECODE_CHUNK_MAX chunk sizing, active grid bounds and ascending merge parity" {
    try t.expectEqual(@as(u32, 32), p.decodeChunkCapped(511, 256, 256));
    try t.expectEqual(@as(u32, 64), p.decodeChunkCapped(4095, 256, 256));
    try t.expectEqual(@as(u32, 64), p.decodeChunkCapped(4096, 256, 64));
    try t.expectEqual(@as(u32, 128), p.decodeChunkCapped(4096, 256, 256));
    try t.expectEqual(@as(u32, 256), p.decodeChunkCapped(16383, 256, 256));
    try t.expectEqual(@as(u32, 128), p.decodeChunkCapped(16383, 512, 128));
    try t.expectEqual(@as(u32, 256), p.decodeChunkCapped(32767, 256, 256));
    try t.expectEqual(@as(u32, 128), p.decodeChunkCapped(32767, 512, 128));
    try t.expectEqual(@as(u32, 256), p.decodeChunkCapped(65535, 256, 256));
    try t.expectEqual(@as(u32, 128), p.decodeChunkCapped(65535, 512, 128));
    try t.expectEqual(@as(u32, 256), p.decodeChunkCapped(131071, 512, 256));
    try t.expectEqual(@as(u32, 512), p.decodeChunkCapped(131071, 256, 512));
    try t.expectEqual(@as(u32, 128), p.decodeChunkCapped(131071, 1024, 64));
    try t.expectEqual(@as(u32, 1024), p.decodeChunkCapped(1048575, 1024, 64));
    try t.expectEqual(@as(u32, 512), p.decodeChunkCapped(32767, 64, 256));

    // Exhaustive grid-trimming bound: every 0 <= pos <= max_pos fits within activeGlobalChunks.
    for ([_]u32{ 64, 128, 256, 512, 1024 }) |cmax| {
        const stride: u32 = @intCast(std.math.clamp((131072 - 1) / cmax + 1, 64, 1024));
        for ([_]usize{ 511, 4095, 4096, 16383, 32767, 32768, 65535, 65536, 131071 }) |max_pos| {
            const active = p.activeGlobalChunks(max_pos, stride, cmax);
            try t.expect(active <= stride);
            const c_at_max = p.decodeChunkCapped(max_pos, stride, cmax);
            try t.expect(max_pos / c_at_max + 1 <= active);
            if (max_pos >= 4095) {
                const c_prev = p.decodeChunkCapped(4095, stride, cmax);
                try t.expect(4095 / c_prev + 1 <= active);
            }
        }
    }

    // Active grid trimming on sliding and global decode launches.
    const sl = p.Layer.sliding(1024, 8);
    const sd = try p.attendWith(.{ .rows = 4, .last_pos = 32767 }, sl, 512, 4 * 24 * 512 * p.subs, .{ .decode_chunk_max = 128 });
    try t.expectEqual([3]u32{ 8, 33, 2 }, sd.grid);
    try t.expectEqual(@as(u32, 512), sd.partials_rh);
    const gl = p.Layer.global(65536);
    const gd = try p.attendWith(.{ .rows = 4, .last_pos = 32767 }, gl, 512, 4 * 24 * 512 * p.subs, .{ .decode_chunk_max = 128 });
    try t.expectEqual([3]u32{ 8, 256, 2 }, gd.grid);
    try t.expectEqual(@as(u32, 512), gd.partials_rh);

    // Ascending chunk-index merge determinism and numerical parity across split sizes.
    var scores: [8192]f32 = undefined;
    var vals: [8192]f32 = undefined;
    var rng: u64 = 0x51a7_c0de_127;
    for (0..scores.len) |i| {
        rng = rng *% 6364136223846793005 +% 1442695040888963407;
        const s_raw: f32 = @floatFromInt(@as(i32, @intCast((rng >> 40) & 0x3ff)) - 512);
        scores[i] = s_raw * 0.015;
        rng = rng *% 6364136223846793005 +% 1442695040888963407;
        const v_raw: f32 = @floatFromInt(@as(i32, @intCast((rng >> 40) & 0x3ff)) - 512);
        vals[i] = roundBf16(v_raw * 0.01);
    }
    const base_out = mergeOrdered(&scores, &vals, 8191, 64, 0, -0.5, 0.35);
    const cap_out_a = mergeOrdered(&scores, &vals, 8191, 256, 64, -0.5, 0.35);
    const cap_out_b = mergeOrdered(&scores, &vals, 8191, 256, 64, -0.5, 0.35);
    try t.expectEqual(@as(u32, @bitCast(cap_out_a)), @as(u32, @bitCast(cap_out_b)));
    try t.expect(@abs(base_out - cap_out_a) <= 1e-2);
    // Below pos 4096, capped and uncapped select the exact same chunk and produce identical bits.
    const low_base = mergeOrdered(&scores, &vals, 4095, 64, 0, -0.5, 0.35);
    const low_cap = mergeOrdered(&scores, &vals, 4095, 256, 64, -0.5, 0.35);
    try t.expectEqual(@as(u32, @bitCast(low_base)), @as(u32, @bitCast(low_cap)));
}

const PromptRefResult = struct { m: f32, l: f32, o: f32, bf_out: u16 };

fn promptTileRef(scores_raw: []const f32, vals: []const f32, tab: []const f32, pos: usize, window: usize, b_lo: usize, k_hi: usize, scale: f32, sink_v: f32, gate_v: f32, finish: bool, multi_sub: bool, m5u_mode: bool) PromptRefResult {
    const log2e: f32 = 1.4426950408889634;
    const extent: usize = p.extent;
    const keys: usize = p.tile_keys;
    const win_lo: usize = if (window > 0 and pos + 1 > window) pos + 1 - window else 0;
    var acc: f32 = 0;
    var out: f32 = 0;
    var top: f32 = -std.math.inf(f32);
    var mass: f32 = 0;
    var upper: f32 = -std.math.inf(f32);
    var whole: f32 = 0;
    var kt: usize = b_lo;
    while (kt <= k_hi) : (kt += keys) {
        if (m5u_mode and window > 0 and kt + keys <= win_lo) continue;
        if ((!m5u_mode or multi_sub) and window == 0 and (kt - b_lo) % 1024 == 0) {
            acc = 0;
            top = -std.math.inf(f32);
            mass = 0;
        }
        const run_tile = kt <= pos and (window == 0 or kt + keys > win_lo);
        if (run_tile) {
            const sub_lo = if (!m5u_mode or multi_sub) b_lo + ((kt - b_lo) / 1024) * 1024 else b_lo;
            const sub_hi = sub_lo + 1023;
            const lo = if (window > 0) win_lo else sub_lo;
            const hi = if (window > 0) pos else @min(pos, sub_hi);
            var tile_s: [keys]f32 = undefined;
            var peak = top;
            const interior = m5u_mode and kt >= lo and kt + (keys - 1) <= hi;
            for (0..keys) |off| {
                const kp = kt + off;
                if (interior) {
                    const bias: f32 = if (window == 0 and pos >= kt + (keys - 1) + extent)
                        0.0
                    else if (pos < kt + extent)
                        tab[pos - kp]
                    else if (pos - kp < extent)
                        tab[pos - kp]
                    else
                        0.0;
                    tile_s[off] = (scores_raw[kp] * scale + bias) * log2e;
                } else {
                    const live = kp >= lo and kp <= hi;
                    const dist = if (live) pos - kp else 0;
                    const bias: f32 = if (live and dist < extent) tab[dist] else 0.0;
                    tile_s[off] = if (live) (scores_raw[kp] * scale + bias) * log2e else -std.math.inf(f32);
                }
                peak = @max(peak, tile_s[off]);
            }
            const mu: f32 = if (peak == -std.math.inf(f32)) 0.0 else peak;
            const keep = @exp2(top - mu);
            top = peak;
            mass *= keep;
            acc *= keep;
            for (0..keys) |off| {
                const pr = roundBf16(@exp2(tile_s[off] - mu));
                mass += pr;
                const kp = kt + off;
                const v_val: f32 = if (kp <= k_hi) vals[kp] else 0.0;
                acc += pr * v_val;
            }
        }
        if (!m5u_mode or multi_sub) {
            const fold_now = (window == 0 and (kt - b_lo) % 1024 == 960) or kt + keys > k_hi;
            if (fold_now) {
                if (top == -std.math.inf(f32)) {
                    if (std.math.isNan(mass)) {
                        upper = std.math.nan(f32);
                        whole = std.math.nan(f32);
                        out = std.math.nan(f32);
                    }
                    continue;
                }
                const mn = @max(upper, top);
                const x = @exp2(upper - mn);
                const y = @exp2(top - mn);
                whole = whole * x + mass * y;
                out = out * x + acc * y;
                upper = mn;
            }
        }
    }
    if (m5u_mode and !multi_sub) {
        if (top == -std.math.inf(f32)) {
            if (std.math.isNan(mass)) {
                top = std.math.nan(f32);
                mass = std.math.nan(f32);
                acc = std.math.nan(f32);
            }
        } else if (!std.math.isFinite(top)) {
            top = std.math.nan(f32);
            mass = std.math.nan(f32);
            acc = std.math.nan(f32);
        } else {
            mass = 0.0 + mass;
            acc = 0.0 + acc;
        }
        upper = top;
        whole = mass;
        out = acc;
    }
    if (finish) {
        const sk = sink_v * log2e;
        const mf = @max(upper, sk);
        const a0 = @exp2(upper - mf);
        const den = whole * a0 + @exp2(sk - mf);
        const y = roundBf16((out * a0 / den) * (1.0 / (1.0 + @exp(-gate_v))));
        return .{ .m = upper, .l = whole, .o = out, .bf_out = @truncate(@as(u32, @bitCast(y)) >> 16) };
    }
    return .{ .m = upper, .l = whole, .o = out, .bf_out = 0 };
}

test "TF_INK_PREFILL_ATTN_M5U dispatch geometry and bit-for-bit prompt reference parity" {
    // 512 rows sliding: 192 TGs (3.0 full 64-TG waves, eliminating the 96-TG 1.5-wave tail).
    const sl512 = try p.attendWith(.{ .rows = 512, .last_pos = 8191 }, p.Layer.sliding(1024, 512), 64, 0, .{ .prefill_m5u = true });
    try t.expectEqual(p.Path.prompt, sl512.path);
    try t.expectEqual([3]u32{ 24, 8, 1 }, sl512.grid);
    try t.expectEqual(@as(u32, 128), sl512.threads);
    const sl1024 = try p.attendWith(.{ .rows = 1024, .last_pos = 32767 }, p.Layer.sliding(1024, 1024), 64, 0, .{ .prefill_m5u = true });
    try t.expectEqual([3]u32{ 48, 8, 1 }, sl1024.grid);

    // Global 8K with 64K capacity: grid.z trimmed from 64 to 8 while partials_rh stays 64.
    const gl64k = p.Layer.global(65536);
    const g8k = try p.attendWith(.{ .rows = 512, .last_pos = 8191 }, gl64k, 64, 512 * 24 * 64, .{ .prefill_m5u = true });
    try t.expectEqual(p.Path.prompt, g8k.path);
    try t.expectEqual([3]u32{ 24, 8, 8 }, g8k.grid);
    try t.expectEqual(@as(u32, 64), g8k.partials_rh);
    const g32k = try p.attendWith(.{ .rows = 1024, .last_pos = 32767 }, gl64k, 64, 1024 * 24 * 64, .{ .prefill_m5u = true });
    try t.expectEqual([3]u32{ 48, 8, 32 }, g32k.grid);

    // Bit-for-bit parity between prompt_attention and prompt_attention_m5u across sliding, single-sub and multi-sub.
    var raw: [4096]f32 = undefined;
    var vals: [4096]f32 = undefined;
    var tab: [1024]f32 = undefined;
    var rng: u64 = 0x212_175_206;
    for (0..raw.len) |i| {
        rng = rng *% 6364136223846793005 +% 1;
        raw[i] = @as(f32, @floatFromInt(@as(i32, @intCast((rng >> 40) & 0x3ff)) - 512)) * 0.02;
        rng = rng *% 6364136223846793005 +% 1;
        vals[i] = roundBf16(@as(f32, @floatFromInt(@as(i32, @intCast((rng >> 40) & 0x3ff)) - 512)) * 0.01);
    }
    for (0..tab.len) |i| {
        rng = rng *% 6364136223846793005 +% 1;
        tab[i] = roundBf16(@as(f32, @floatFromInt(@as(i32, @intCast((rng >> 40) & 0xff)) - 128)) * 0.01);
    }
    const scale: f32 = 1.0 / @sqrt(@as(f32, p.head_dim));
    // Sliding window: verify ref_m0 = m0 & ~127 keeps identical b_lo and bit-exact BF16 output.
    for ([_]usize{ 0, 64 }) |m0_off| {
        const ref_lo_pos = 2000 + (m0_off & ~@as(usize, 127)) / 3;
        const b_lo = ref_lo_pos + 1 - 1024;
        const pos = 2000 + (m0_off + 17) / 3;
        const a = promptTileRef(&raw, &vals, &tab, pos, 1024, b_lo, pos, scale, -0.25, 0.4, true, false, false);
        const b = promptTileRef(&raw, &vals, &tab, pos, 1024, b_lo, pos, scale, -0.25, 0.4, true, false, true);
        try t.expectEqual(a.bf_out, b.bf_out);
    }
    // Global single-sub (chunk = 1024): far chunk (distance >= 1024, zero bias), boundary chunk and diagonal chunk.
    for ([_]struct { c: usize, pos: usize }{
        .{ .c = 0, .pos = 3500 },
        .{ .c = 2, .pos = 3500 },
        .{ .c = 3, .pos = 3500 },
    }) |tc| {
        const b_lo = tc.c * 1024;
        const k_hi = @min(b_lo + 1023, tc.pos);
        const a = promptTileRef(&raw, &vals, &tab, tc.pos, 0, b_lo, k_hi, scale, 0, 0, false, false, false);
        const b = promptTileRef(&raw, &vals, &tab, tc.pos, 0, b_lo, k_hi, scale, 0, 0, false, false, true);
        try t.expectEqual(@as(u32, @bitCast(a.m)), @as(u32, @bitCast(b.m)));
        try t.expectEqual(@as(u32, @bitCast(a.l)), @as(u32, @bitCast(b.l)));
        try t.expectEqual(@as(u32, @bitCast(a.o)), @as(u32, @bitCast(b.o)));
    }
    // Global multi-sub (chunk = 2048): 2 sub-chunks of 1024 folded identically.
    const ma = promptTileRef(&raw, &vals, &tab, 3500, 0, 0, 2047, scale, 0, 0, false, true, false);
    const mb = promptTileRef(&raw, &vals, &tab, 3500, 0, 0, 2047, scale, 0, 0, false, true, true);
    try t.expectEqual(@as(u32, @bitCast(ma.m)), @as(u32, @bitCast(mb.m)));
    try t.expectEqual(@as(u32, @bitCast(ma.l)), @as(u32, @bitCast(mb.l)));
    try t.expectEqual(@as(u32, @bitCast(ma.o)), @as(u32, @bitCast(mb.o)));
}

test "inkling2 metal split_rows=64 keeps <=64 rows on decode attention and >64 on prompt" {
    const sl = p.Layer.sliding(1024, 64);
    const gl = p.Layer.global(16384);
    const sl64 = try p.attend(.{ .rows = 64, .last_pos = 127 }, sl, 64, 64 * 24 * 64 * p.subs);
    try t.expectEqual(p.Path.decode, sl64.path);
    const sl65 = try p.attend(.{ .rows = 65, .last_pos = 127 }, sl, 64, 65 * 24 * 64 * p.subs);
    try t.expectEqual(p.Path.prompt, sl65.path);
    const gl64 = try p.attend(.{ .rows = 64, .last_pos = 127 }, gl, 64, 64 * 24 * 64 * p.subs);
    try t.expectEqual(p.Path.decode, gl64.path);
    const gl65 = try p.attend(.{ .rows = 65, .last_pos = 127 }, gl, 64, 65 * 24 * 64 * p.subs);
    try t.expectEqual(p.Path.prompt, gl65.path);
}
