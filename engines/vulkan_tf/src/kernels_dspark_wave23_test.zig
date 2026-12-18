const std = @import("std");
const spv = @import("spv.zig");
const owner = @import("kernels_dspark.zig");
const common = @import("kernels_dspark_common.zig");
const HIDDEN_SIZE = common.HIDDEN_SIZE;
const Q_DIM = common.Q_DIM;
const KV_DIM = common.KV_DIM;
const NUM_HEADS = common.NUM_HEADS;
const NUM_KV_HEADS = common.NUM_KV_HEADS;
const HEAD_DIM = common.HEAD_DIM;
const INTER_SIZE = common.INTER_SIZE;
const BLOCK_ROWS = common.BLOCK_ROWS;
const MAX_DRAFT_DEPTH = common.MAX_DRAFT_DEPTH;
const VEC_WG_SIZE = common.VEC_WG_SIZE;
const BLOCK_QKV_FLAG_INTERLEAVED = common.BLOCK_QKV_FLAG_INTERLEAVED;
const SWIGLU_FLAG_OUT_F16 = common.SWIGLU_FLAG_OUT_F16;
const SWIGLU_FLAG_INTERLEAVED = common.SWIGLU_FLAG_INTERLEAVED;
const EPS_F32 = common.EPS_F32;
const ROPE_THETA_F32 = common.ROPE_THETA_F32;
const buildDsparkBlockQkv = owner.buildDsparkBlockQkv;
const buildDsparkSwiglu = owner.buildDsparkSwiglu;
const validateWithKhronosSpirvVal = owner.validateWithKhronosSpirvVal;

const buildDflash2RmsNorm = owner.buildDflash2RmsNorm;
const buildDflash2GroupedConv = owner.buildDflash2GroupedConv;
const buildDflash2GroupedConvNorm = owner.buildDflash2GroupedConvNorm;
const buildDflash2Top16Stage0 = owner.buildDflash2Top16Stage0;
const buildDflash2Top16Stage1 = owner.buildDflash2Top16Stage1;
const buildDflash2ScoreEdges = owner.buildDflash2ScoreEdges;
const buildDflash2GatherRowsU32 = owner.buildDflash2GatherRowsU32;
const buildDflash2ContextKv = owner.buildDflash2ContextKv;
const buildDflash2BlockQkv = owner.buildDflash2BlockQkv;
const buildDflash2Attention = owner.buildDflash2Attention;
const buildDflash2Swiglu = owner.buildDflash2Swiglu;
const DFLASH2_CONV_PROJ_DIM = common.DFLASH2_CONV_PROJ_DIM;
const DFLASH2_CONV_GROUPS = common.DFLASH2_CONV_GROUPS;
const validate_mod = @import("kernels_dspark_validate_test.zig");
const validateDeepModule = validate_mod.validateDeepModule;
const findSpirvValPath = validate_mod.findSpirvValPath;

test "wave23 interleaved block_qkv and swiglu spirv contract and cpu parity" {
    const a = std.testing.allocator;

    const inspect = struct {
        fn hasOp(words: []const u32, target: u16) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == target) return true;
                pos += wc;
            }
            return false;
        }
        fn hasConst(words: []const u32, bits: u32) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == spv.Op.constant and wc == 4 and words[pos + 3] == bits) return true;
                pos += wc;
            }
            return false;
        }
    };

    const qkv_words = try buildDsparkBlockQkv(a);
    defer a.free(qkv_words);
    try validateDeepModule(a, qkv_words, .{ HEAD_DIM, 1, 1 }, 9);
    try std.testing.expect(inspect.hasConst(qkv_words, BLOCK_QKV_FLAG_INTERLEAVED));
    try std.testing.expect(inspect.hasConst(qkv_words, Q_DIM + 2 * KV_DIM));
    try std.testing.expect(inspect.hasOp(qkv_words, spv.Op.bitwise_and));
    try std.testing.expect(inspect.hasOp(qkv_words, spv.Op.select));

    const sw_words = try buildDsparkSwiglu(a);
    defer a.free(sw_words);
    try validateDeepModule(a, sw_words, .{ VEC_WG_SIZE, 1, 1 }, 4);
    try std.testing.expect(inspect.hasConst(sw_words, SWIGLU_FLAG_OUT_F16));
    try std.testing.expect(inspect.hasConst(sw_words, SWIGLU_FLAG_INTERLEAVED));
    try std.testing.expect(inspect.hasConst(sw_words, INTER_SIZE));
    try std.testing.expect(inspect.hasOp(sw_words, spv.Op.u_div));
    try std.testing.expect(inspect.hasOp(sw_words, spv.Op.bitwise_and));
    try std.testing.expect(inspect.hasOp(sw_words, spv.Op.select));
    try std.testing.expect(inspect.hasOp(sw_words, spv.Op.f_convert));

    const tool = try findSpirvValPath(a);
    defer if (tool) |p| a.free(p);
    if (tool) |t| {
        try validateWithKhronosSpirvVal(a, t, "block_qkv_w23", qkv_words);
        try validateWithKhronosSpirvVal(a, t, "swiglu_w23", sw_words);
    }

    const sim = struct {
        fn f32ToF16Bits(v: f32) u16 {
            return @bitCast(@as(f16, @floatCast(v)));
        }
        fn runBlockQkv(
            q_or_fused: []const f32,
            k_sep: ?[]const f32,
            v_sep: ?[]const f32,
            q_norm: *const [HEAD_DIM]f32,
            k_norm: *const [HEAD_DIM]f32,
            q_out: []u16,
            k_out: []u16,
            v_out: []u16,
            anchor_pos: u32,
            flags: u32,
        ) void {
            const interleaved = (flags & BLOCK_QKV_FLAG_INTERLEAVED) != 0;
            const units: u32 = NUM_HEADS + NUM_KV_HEADS * 2;
            const qkv_stride: usize = Q_DIM + 2 * KV_DIM;
            for (0..BLOCK_ROWS * units) |wg_u| {
                const wg_x: u32 = @intCast(wg_u);
                const row: usize = wg_x / units;
                const work: u32 = wg_x % units;
                if (work >= NUM_HEADS + NUM_KV_HEADS) {
                    const vh: usize = work - (NUM_HEADS + NUM_KV_HEADS);
                    for (0..HEAD_DIM) |d| {
                        const v_col = vh * HEAD_DIM + d;
                        const fused_col = @as(usize, work) * HEAD_DIM + d;
                        const val = if (interleaved)
                            q_or_fused[row * qkv_stride + fused_col]
                        else
                            v_sep.?[row * KV_DIM + v_col];
                        v_out[row * KV_DIM + v_col] = f32ToF16Bits(val);
                    }
                    continue;
                }
                const is_q = work < NUM_HEADS;
                const h: usize = if (is_q) work else work - NUM_HEADS;
                const out_stride: usize = if (is_q) Q_DIM else KV_DIM;
                const norm_w = if (is_q) q_norm else k_norm;
                var raw_head: [HEAD_DIM]f32 = undefined;
                var sq_sum: f32 = 0.0;
                for (0..HEAD_DIM) |d| {
                    const col = h * HEAD_DIM + d;
                    const fused_col = @as(usize, work) * HEAD_DIM + d;
                    const x_raw = if (interleaved)
                        q_or_fused[row * qkv_stride + fused_col]
                    else if (is_q)
                        q_or_fused[row * Q_DIM + col]
                    else
                        k_sep.?[row * KV_DIM + col];
                    raw_head[d] = x_raw;
                    sq_sum += x_raw * x_raw;
                }
                const scale = 1.0 / @sqrt(sq_sum / @as(f32, @floatFromInt(HEAD_DIM)) + EPS_F32);
                var norm_head: [HEAD_DIM]f32 = undefined;
                for (0..HEAD_DIM) |d| {
                    norm_head[d] = (raw_head[d] * scale) * norm_w[d];
                }
                const pos_f: f32 = @floatFromInt(anchor_pos + @as(u32, @intCast(row)));
                for (0..HEAD_DIM) |d| {
                    const col = h * HEAD_DIM + d;
                    const other = norm_head[d ^ 64];
                    const d_mod: f32 = @floatFromInt(d & 63);
                    const inv_freq = std.math.pow(f32, ROPE_THETA_F32, d_mod * (-1.0 / 64.0));
                    const angle = pos_f * inv_freq;
                    const cs = @cos(angle);
                    const sn = @sin(angle);
                    const rotated = if (d < 64)
                        norm_head[d] * cs - other * sn
                    else
                        other * sn + norm_head[d] * cs;
                    if (is_q) {
                        q_out[row * out_stride + col] = f32ToF16Bits(rotated);
                    } else {
                        k_out[row * out_stride + col] = f32ToF16Bits(rotated);
                    }
                }
            }
        }

        fn runSwigluF32(gate_or_fused: []const f32, up_sep: ?[]const f32, out_f32: []f32, count: u32, flags: u32) void {
            const interleaved = (flags & SWIGLU_FLAG_INTERLEAVED) != 0;
            for (0..count) |gid| {
                const row = gid / INTER_SIZE;
                const g_idx = if (interleaved) gid + row * INTER_SIZE else gid;
                const u_idx = if (interleaved) g_idx + INTER_SIZE else gid;
                const g = gate_or_fused[g_idx];
                const u = if (interleaved) gate_or_fused[u_idx] else up_sep.?[u_idx];
                const silu = g / (1.0 + @exp(-g));
                out_f32[gid] = silu * u;
            }
        }

        fn runSwigluF16(gate_or_fused: []const f32, up_sep: ?[]const f32, out_f16: []u16, count: u32, flags: u32) void {
            const interleaved = (flags & SWIGLU_FLAG_INTERLEAVED) != 0;
            for (0..count) |gid| {
                const row = gid / INTER_SIZE;
                const g_idx = if (interleaved) gid + row * INTER_SIZE else gid;
                const u_idx = if (interleaved) g_idx + INTER_SIZE else gid;
                const g = gate_or_fused[g_idx];
                const u = if (interleaved) gate_or_fused[u_idx] else up_sep.?[u_idx];
                const silu = g / (1.0 + @exp(-g));
                out_f16[gid] = f32ToF16Bits(silu * u);
            }
        }
    };

    // 1. CPU parity for block_qkv: interleaved (slots 1 & 2 null) matches separate 0-ULP across all 8 rows x 40
    const q_sep = try a.alloc(f32, BLOCK_ROWS * Q_DIM);
    defer a.free(q_sep);
    const k_sep = try a.alloc(f32, BLOCK_ROWS * KV_DIM);
    defer a.free(k_sep);
    const v_sep = try a.alloc(f32, BLOCK_ROWS * KV_DIM);
    defer a.free(v_sep);
    const qkv_fused = try a.alloc(f32, BLOCK_ROWS * (Q_DIM + 2 * KV_DIM));
    defer a.free(qkv_fused);

    for (0..BLOCK_ROWS) |r| {
        const row_base = r * (Q_DIM + 2 * KV_DIM);
        for (0..Q_DIM) |c| {
            const h: u32 = (@as(u32, @intCast(r * 4099 + c * 31 + 7)) *% 2654435761) >> 16;
            const val = (@as(f32, @floatFromInt(h & 0xFFFF)) / 65535.0 - 0.5) * 4.0;
            q_sep[r * Q_DIM + c] = val;
            qkv_fused[row_base + c] = val;
        }
        for (0..KV_DIM) |c| {
            const hk: u32 = (@as(u32, @intCast(r * 8191 + c * 47 + 13)) *% 747796405) >> 16;
            const kv = (@as(f32, @floatFromInt(hk & 0xFFFF)) / 65535.0 - 0.5) * 3.0;
            k_sep[r * KV_DIM + c] = kv;
            qkv_fused[row_base + Q_DIM + c] = kv;

            const hv: u32 = (@as(u32, @intCast(r * 6151 + c * 59 + 19)) *% 2246822519) >> 16;
            const vv = (@as(f32, @floatFromInt(hv & 0xFFFF)) / 65535.0 - 0.5) * 5.0;
            v_sep[r * KV_DIM + c] = vv;
            qkv_fused[row_base + Q_DIM + KV_DIM + c] = vv;
        }
    }

    var q_norm: [HEAD_DIM]f32 = undefined;
    var k_norm: [HEAD_DIM]f32 = undefined;
    for (0..HEAD_DIM) |d| {
        q_norm[d] = 0.75 + @as(f32, @floatFromInt(d % 17)) * 0.03;
        k_norm[d] = 0.85 + @as(f32, @floatFromInt(d % 13)) * 0.04;
    }

    const q_out_sep = try a.alloc(u16, BLOCK_ROWS * Q_DIM);
    defer a.free(q_out_sep);
    const k_out_sep = try a.alloc(u16, BLOCK_ROWS * KV_DIM);
    defer a.free(k_out_sep);
    const v_out_sep = try a.alloc(u16, BLOCK_ROWS * KV_DIM);
    defer a.free(v_out_sep);

    const q_out_int = try a.alloc(u16, BLOCK_ROWS * Q_DIM);
    defer a.free(q_out_int);
    const k_out_int = try a.alloc(u16, BLOCK_ROWS * KV_DIM);
    defer a.free(k_out_int);
    const v_out_int = try a.alloc(u16, BLOCK_ROWS * KV_DIM);
    defer a.free(v_out_int);

    sim.runBlockQkv(q_sep, k_sep, v_sep, &q_norm, &k_norm, q_out_sep, k_out_sep, v_out_sep, 137, 0);
    sim.runBlockQkv(qkv_fused, null, null, &q_norm, &k_norm, q_out_int, k_out_int, v_out_int, 137, BLOCK_QKV_FLAG_INTERLEAVED);
    try std.testing.expectEqualSlices(u16, q_out_sep, q_out_int);
    try std.testing.expectEqualSlices(u16, k_out_sep, k_out_int);
    try std.testing.expectEqualSlices(u16, v_out_sep, v_out_int);

    // 2. CPU parity for swiglu: all 4 flag combinations match 0-ULP across FP32 and FP16 outputs with slot 1
    const sw_count: u32 = BLOCK_ROWS * INTER_SIZE;
    const g_sep = try a.alloc(f32, sw_count);
    defer a.free(g_sep);
    const u_sep = try a.alloc(f32, sw_count);
    defer a.free(u_sep);
    const gu_fused = try a.alloc(f32, BLOCK_ROWS * (2 * INTER_SIZE));
    defer a.free(gu_fused);

    for (0..BLOCK_ROWS) |r| {
        const f_row = r * (2 * INTER_SIZE);
        for (0..INTER_SIZE) |c| {
            const hg: u32 = (@as(u32, @intCast(r * 131071 + c * 29 + 5)) *% 2654435761) >> 16;
            const gv = (@as(f32, @floatFromInt(hg & 0xFFFF)) / 65535.0 - 0.5) * 6.0;
            g_sep[r * INTER_SIZE + c] = gv;
            gu_fused[f_row + c] = gv;

            const hu: u32 = (@as(u32, @intCast(r * 65537 + c * 43 + 11)) *% 1664525) >> 16;
            const uv = (@as(f32, @floatFromInt(hu & 0xFFFF)) / 65535.0 - 0.5) * 4.0;
            u_sep[r * INTER_SIZE + c] = uv;
            gu_fused[f_row + INTER_SIZE + c] = uv;
        }
    }

    const sw_f32_sep = try a.alloc(f32, sw_count);
    defer a.free(sw_f32_sep);
    const sw_f32_int = try a.alloc(f32, sw_count);
    defer a.free(sw_f32_int);
    const sw_f16_sep = try a.alloc(u16, sw_count);
    defer a.free(sw_f16_sep);
    const sw_f16_int = try a.alloc(u16, sw_count);
    defer a.free(sw_f16_int);

    sim.runSwigluF32(g_sep, u_sep, sw_f32_sep, sw_count, 0);
    sim.runSwigluF32(gu_fused, null, sw_f32_int, sw_count, SWIGLU_FLAG_INTERLEAVED);
    try std.testing.expectEqualSlices(f32, sw_f32_sep, sw_f32_int);

    sim.runSwigluF16(g_sep, u_sep, sw_f16_sep, sw_count, SWIGLU_FLAG_OUT_F16);
    sim.runSwigluF16(gu_fused, null, sw_f16_int, sw_count, SWIGLU_FLAG_OUT_F16 | SWIGLU_FLAG_INTERLEAVED);
    try std.testing.expectEqualSlices(u16, sw_f16_sep, sw_f16_int);

    // Verify interleaved index identity at row boundaries (row * 2 * INTER_SIZE + col == gid + row * INTER_SIZE).
    const check_gids = [_]usize{ 0, 1, INTER_SIZE - 1, INTER_SIZE, INTER_SIZE + 1, 3 * INTER_SIZE + 511, sw_count - 1 };
    for (check_gids) |gid| {
        const row = gid / INTER_SIZE;
        const col = gid % INTER_SIZE;
        try std.testing.expectEqual(row * 2 * INTER_SIZE + col, gid + row * INTER_SIZE);
        try std.testing.expectEqual(row * 2 * INTER_SIZE + INTER_SIZE + col, gid + row * INTER_SIZE + INTER_SIZE);
        try std.testing.expectEqual(sim.f32ToF16Bits(sw_f32_int[gid]), sw_f16_int[gid]);
    }
}

// 14. DFlash2 standalone RMSNorm over [rows, HIDDEN_SIZE] (eps=1e-6, optional F16 out via flag bit 0, optional

test "wave 25 dflash2 spirv modules validate" {
    const a = std.testing.allocator;
    const builders = .{
        buildDflash2ContextKv,
        buildDflash2BlockQkv,
        buildDflash2Attention,
        buildDflash2Swiglu,
        buildDflash2RmsNorm,
        buildDflash2GroupedConv,
        buildDflash2GroupedConvNorm,
        buildDflash2Top16Stage0,
        buildDflash2Top16Stage1,
        buildDflash2ScoreEdges,
        buildDflash2GatherRowsU32,
    };
    const tool = try findSpirvValPath(a);
    defer if (tool) |p| a.free(p);
    inline for (builders) |f| {
        const w = try f(a);
        defer a.free(w);
        try spv.validateModule(w);
        if (tool) |t| {
            try validateWithKhronosSpirvVal(a, t, "dflash2_w26", w);
        }
    }

    // Verify fused grouped_conv_norm CPU math matches separate side-1 grouped_conv + rms_norm across all rows
    const x_in = try a.alloc(f32, BLOCK_ROWS * HIDDEN_SIZE);
    defer a.free(x_in);
    const resid_in = try a.alloc(f32, BLOCK_ROWS * HIDDEN_SIZE);
    defer a.free(resid_in);
    const coef_in = try a.alloc(f32, BLOCK_ROWS * DFLASH2_CONV_PROJ_DIM);
    defer a.free(coef_in);
    const base_in = try a.alloc(f32, 4 * HIDDEN_SIZE);
    defer a.free(base_in);
    const nw_in = try a.alloc(f32, HIDDEN_SIZE);
    defer a.free(nw_in);

    for (x_in, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i *% 37 +% 11) % 1021)) / 510.5) - 1.0;
    for (resid_in, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i *% 53 +% 7) % 997)) / 498.5) - 1.0;
    for (coef_in, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i *% 29 +% 3) % 509)) / 254.5 - 1.0) * 0.25;
    for (base_in, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i *% 41 +% 13) % 701)) / 350.5 - 1.0) * 0.5;
    for (nw_in, 0..) |*v, i| v.* = 0.75 + (@as(f32, @floatFromInt(i % 23)) * 0.02);

    const ref_res = try a.alloc(f32, BLOCK_ROWS * HIDDEN_SIZE);
    defer a.free(ref_res);
    const ref_norm = try a.alloc(f32, BLOCK_ROWS * HIDDEN_SIZE);
    defer a.free(ref_norm);
    for (0..BLOCK_ROWS) |pos| {
        const coef_row0 = pos * DFLASH2_CONV_PROJ_DIM + 2 * DFLASH2_CONV_GROUPS;
        var sq: f32 = 0.0;
        for (0..HIDDEN_SIZE) |ch| {
            const grp = ch >> 4;
            const w0 = base_in[2 * HIDDEN_SIZE + ch] + coef_in[coef_row0 + grp];
            var acc = w0 * x_in[pos * HIDDEN_SIZE + ch];
            if (pos >= 1) {
                const w1 = base_in[3 * HIDDEN_SIZE + ch] + coef_in[coef_row0 + DFLASH2_CONV_GROUPS + grp];
                acc = @mulAdd(f32, w1, x_in[(pos - 1) * HIDDEN_SIZE + ch], acc);
            }
            const nr = acc + resid_in[pos * HIDDEN_SIZE + ch];
            ref_res[pos * HIDDEN_SIZE + ch] = nr;
            sq = @mulAdd(f32, nr, nr, sq);
        }
        const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(HIDDEN_SIZE)) + EPS_F32);
        for (0..HIDDEN_SIZE) |ch| {
            ref_norm[pos * HIDDEN_SIZE + ch] = (ref_res[pos * HIDDEN_SIZE + ch] * inv) * nw_in[ch];
        }
    }

    for ([_]struct { rows: usize, shift: usize }{ .{ .rows = BLOCK_ROWS, .shift = 0 }, .{ .rows = MAX_DRAFT_DEPTH, .shift = 1 } }) |tc| {
        for (0..tc.rows) |out_row| {
            const pos = out_row + tc.shift;
            const coef_row0 = pos * DFLASH2_CONV_PROJ_DIM + 2 * DFLASH2_CONV_GROUPS;
            var lane_vals: [HIDDEN_SIZE]f32 = undefined;
            var sq_total: f32 = 0.0;
            for (0..256) |lid| {
                var sq_lane: f32 = 0.0;
                for (0..9) |n| {
                    const ch = lid + n * 256;
                    const grp = ch >> 4;
                    const w0 = base_in[2 * HIDDEN_SIZE + ch] + coef_in[coef_row0 + grp];
                    var acc = w0 * x_in[pos * HIDDEN_SIZE + ch];
                    if (pos >= 1) {
                        const w1 = base_in[3 * HIDDEN_SIZE + ch] + coef_in[coef_row0 + DFLASH2_CONV_GROUPS + grp];
                        acc = @mulAdd(f32, w1, x_in[(pos - 1) * HIDDEN_SIZE + ch], acc);
                    }
                    const nr = acc + resid_in[pos * HIDDEN_SIZE + ch];
                    lane_vals[ch] = nr;
                    sq_lane = @mulAdd(f32, nr, nr, sq_lane);
                }
                sq_total += sq_lane;
            }
            const inv = 1.0 / @sqrt(sq_total / @as(f32, @floatFromInt(HIDDEN_SIZE)) + EPS_F32);
            for (0..HIDDEN_SIZE) |ch| {
                try std.testing.expectEqual(ref_res[pos * HIDDEN_SIZE + ch], lane_vals[ch]);
                const got = (lane_vals[ch] * inv) * nw_in[ch];
                try std.testing.expect(@abs(got - ref_norm[pos * HIDDEN_SIZE + ch]) < 1e-5);
            }
        }
    }
}
