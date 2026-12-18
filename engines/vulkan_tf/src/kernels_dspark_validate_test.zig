const std = @import("std");
const spv = @import("spv.zig");
const owner = @import("kernels_dspark.zig");
const common = @import("kernels_dspark_common.zig");
const HIDDEN_SIZE = common.HIDDEN_SIZE;
const Q_DIM = common.Q_DIM;
const KV_DIM = common.KV_DIM;
const HEAD_DIM = common.HEAD_DIM;
const INTER_SIZE = common.INTER_SIZE;
const BLOCK_ROWS = common.BLOCK_ROWS;
const RANK = common.RANK;
const RNN_WIDTH = common.RNN_WIDTH;
const UNPADDED_VOCAB = common.UNPADDED_VOCAB;
const MAX_DRAFT_DEPTH = common.MAX_DRAFT_DEPTH;
const NUM_VISITS = common.NUM_VISITS;
const CONV_VISIT_SITE_COLS = common.CONV_VISIT_SITE_COLS;
const VEC_WG_SIZE = common.VEC_WG_SIZE;
const LOGITS_ROWS_PER_WG = common.LOGITS_ROWS_PER_WG;
const LOGITS_STAGE0_GROUPS = common.LOGITS_STAGE0_GROUPS;
const RECURRENT_GROUPS = common.RECURRENT_GROUPS;
const RESID_NORM_FLAG_INIT = common.RESID_NORM_FLAG_INIT;
const RESID_NORM_FLAG_OUT_F16 = common.RESID_NORM_FLAG_OUT_F16;
const BLOCK_QKV_FLAG_INTERLEAVED = common.BLOCK_QKV_FLAG_INTERLEAVED;
const ATTN_FLAG_LOCAL = common.ATTN_FLAG_LOCAL;
const ATTN_FLAG_OUT_F16 = common.ATTN_FLAG_OUT_F16;
const SWIGLU_FLAG_OUT_F16 = common.SWIGLU_FLAG_OUT_F16;
const SWIGLU_FLAG_INTERLEAVED = common.SWIGLU_FLAG_INTERLEAVED;
const FUSE_TAPS_OUT_F16_BIT = common.FUSE_TAPS_OUT_F16_BIT;
const EPS_F32 = common.EPS_F32;
const ATTN_SCALE_F32 = common.ATTN_SCALE_F32;
const REACH_EARLY_EXIT_THRESH_F32 = common.REACH_EARLY_EXIT_THRESH_F32;
const DFLASH2_CONV_GROUPS = common.DFLASH2_CONV_GROUPS;
const DFLASH2_CONV_PROJ_DIM = common.DFLASH2_CONV_PROJ_DIM;
const ceilDiv = common.ceilDiv;
const buildDsparkCaptureTap = owner.buildDsparkCaptureTap;
const buildDsparkConvRollback = owner.buildDsparkConvRollback;
const buildDsparkFuseTaps = owner.buildDsparkFuseTaps;
const buildDsparkContextKv = owner.buildDsparkContextKv;
const buildDflash2ContextKv = owner.buildDflash2ContextKv;
const buildDsparkInitRows = owner.buildDsparkInitRows;
const buildDsparkResidualNorm = owner.buildDsparkResidualNorm;
const buildDsparkBlockQkv = owner.buildDsparkBlockQkv;
const buildDflash2BlockQkv = owner.buildDflash2BlockQkv;
const buildDsparkAttention = owner.buildDsparkAttention;
const buildDflash2Attention = owner.buildDflash2Attention;
const buildDsparkSwiglu = owner.buildDsparkSwiglu;
const buildDflash2Swiglu = owner.buildDflash2Swiglu;
const buildDsparkKappa = owner.buildDsparkKappa;
const buildDsparkRecurrentStep = owner.buildDsparkRecurrentStep;
const buildDsparkLogitsArgmaxStage0 = owner.buildDsparkLogitsArgmaxStage0;
const buildDsparkLogitsArgmaxStage1 = owner.buildDsparkLogitsArgmaxStage1;
const buildDsparkPrepDraft = owner.buildDsparkPrepDraft;
const buildDflash2RmsNorm = owner.buildDflash2RmsNorm;
const buildDflash2GroupedConv = owner.buildDflash2GroupedConv;
const buildDflash2GroupedConvNorm = owner.buildDflash2GroupedConvNorm;
const buildDflash2Top16Stage0 = owner.buildDflash2Top16Stage0;
const buildDflash2Top16Stage1 = owner.buildDflash2Top16Stage1;
const buildDflash2ScoreEdges = owner.buildDflash2ScoreEdges;
const buildDflash2GatherRowsU32 = owner.buildDflash2GatherRowsU32;
const validateWithKhronosSpirvVal = owner.validateWithKhronosSpirvVal;

// Host-side SPIR-V structural, LocalSize, push-constant slot count, and LDS budget validator.
pub fn validateDeepModule(a: std.mem.Allocator, words: []const u32, expect_local: [3]u32, expect_slots: u32) !void {
    try spv.validateModule(words);

    const bound = words[3];
    const type_size = try a.alloc(u32, bound);
    defer a.free(type_size);
    @memset(type_size, 0);

    const const_u32 = try a.alloc(u32, bound);
    defer a.free(const_u32);
    @memset(const_u32, 0);

    const ptr_pointee = try a.alloc(u32, bound);
    defer a.free(ptr_pointee);
    @memset(ptr_pointee, 0);

    var lds_bytes: u64 = 0;
    var found_local: ?[3]u32 = null;
    var push_var_id: u32 = 0;
    var used_slots: u32 = 0;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        const inst = words[pos .. pos + wc];

        switch (op) {
            spv.Op.execution_mode => {
                if (wc >= 6 and inst[2] == spv.ExecutionMode.local_size) {
                    found_local = .{ inst[3], inst[4], inst[5] };
                }
            },
            spv.Op.type_int, spv.Op.type_float => {
                type_size[inst[1]] = inst[2] / 8;
            },
            spv.Op.type_vector => {
                type_size[inst[1]] = type_size[inst[2]] * inst[3];
            },
            spv.Op.type_array => {
                type_size[inst[1]] = type_size[inst[2]] * const_u32[inst[3]];
            },
            spv.Op.type_pointer => {
                ptr_pointee[inst[1]] = inst[3];
            },
            spv.Op.constant => {
                if (wc == 4) const_u32[inst[2]] = inst[3];
            },
            spv.Op.variable => {
                if (inst[3] == spv.StorageClass.workgroup) {
                    const pt = ptr_pointee[inst[1]];
                    lds_bytes += type_size[pt];
                } else if (inst[3] == spv.StorageClass.push_constant) {
                    push_var_id = inst[2];
                }
            },
            spv.Op.access_chain => {
                if (wc == 6 and push_var_id != 0 and inst[3] == push_var_id) {
                    const slot_idx = const_u32[inst[5]];
                    if (slot_idx >= 16) return error.SlotOutOfRange;
                    used_slots |= @as(u32, 1) << @intCast(slot_idx);
                }
            },
            else => {},
        }
        pos += wc;
    }

    if (lds_bytes > 32768) return error.LdsExceeds32KiB;
    const got_local = found_local orelse return error.MissingLocalSize;
    try std.testing.expectEqual(expect_local, got_local);
    const expected_mask: u32 = (@as(u32, 1) << @intCast(expect_slots)) - 1;
    try std.testing.expectEqual(expected_mask, used_slots);
}

const c_io = struct {
    extern "c" fn access(path: [*:0]const u8, mode: c_int) c_int;
};

pub fn findSpirvValPath(a: std.mem.Allocator) !?[]u8 {
    if (@import("builtin").os.tag == .windows) return null;
    if (std.c.getenv("SPIRV_VAL")) |sv| {
        const s = std.mem.span(sv);
        if (s.len > 0 and c_io.access(sv, 1) == 0) return try a.dupe(u8, s);
    }
    const candidates = [_][:0]const u8{
        "/opt/homebrew/bin/spirv-val",
        "/usr/local/bin/spirv-val",
        "/usr/bin/spirv-val",
    };
    for (candidates) |path| {
        if (c_io.access(path.ptr, 1) == 0) return try a.dupe(u8, path);
    }
    if (std.c.getenv("HOME")) |home_env| {
        const full = try std.fmt.allocPrintSentinel(a, "{s}/Library/Android/sdk/ndk/27.1.12297006/shader-tools/darwin-x86_64/spirv-val", .{std.mem.span(home_env)}, 0);
        defer a.free(full);
        if (c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
    }
    if (std.c.getenv("PATH")) |path_env| {
        var it = std.mem.splitScalar(u8, std.mem.span(path_env), ':');
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            const full = try std.fmt.allocPrintSentinel(a, "{s}/spirv-val", .{dir}, 0);
            defer a.free(full);
            if (c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
        }
    }
    return null;
}

test "validate all 14 dspark spirv modules structurally and with khronos spirv-val" {
    const a = std.testing.allocator;
    const tool = try findSpirvValPath(a);
    defer if (tool) |p| a.free(p);

    const specs = .{
        .{ "capture_tap", buildDsparkCaptureTap, [3]u32{ 256, 1, 1 }, @as(u32, 4) },
        .{ "conv_rollback", buildDsparkConvRollback, [3]u32{ 256, 1, 1 }, @as(u32, 4) },
        .{ "fuse_taps", buildDsparkFuseTaps, [3]u32{ 256, 1, 1 }, @as(u32, 6) },
        .{ "context_kv", buildDsparkContextKv, [3]u32{ 128, 1, 1 }, @as(u32, 7) },
        .{ "init_rows", buildDsparkInitRows, [3]u32{ 256, 1, 1 }, @as(u32, 4) },
        .{ "residual_norm", buildDsparkResidualNorm, [3]u32{ 256, 1, 1 }, @as(u32, 6) },
        .{ "block_qkv", buildDsparkBlockQkv, [3]u32{ 128, 1, 1 }, @as(u32, 9) },
        .{ "attention", buildDsparkAttention, [3]u32{ 32, 4, 1 }, @as(u32, 8) },
        .{ "swiglu", buildDsparkSwiglu, [3]u32{ 256, 1, 1 }, @as(u32, 4) },
        .{ "kappa", buildDsparkKappa, [3]u32{ 32, 4, 1 }, @as(u32, 6) },
        .{ "recurrent_step", buildDsparkRecurrentStep, [3]u32{ 32, 8, 1 }, @as(u32, 9) },
        .{ "logits_argmax_stage0", buildDsparkLogitsArgmaxStage0, [3]u32{ 32, 8, 1 }, @as(u32, 7) },
        .{ "logits_argmax_stage1", buildDsparkLogitsArgmaxStage1, [3]u32{ 256, 1, 1 }, @as(u32, 6) },
        .{ "prep_draft", buildDsparkPrepDraft, [3]u32{ 256, 1, 1 }, @as(u32, 5) },
    };

    var validated_count: usize = 0;
    inline for (specs) |spec| {
        const words = try spec[1](a);
        defer a.free(words);
        try validateDeepModule(a, words, spec[2], spec[3]);
        if (tool) |t| {
            try validateWithKhronosSpirvVal(a, t, spec[0], words);
            validated_count += 1;
        }
    }
    if (tool != null) try std.testing.expectEqual(@as(usize, 14), validated_count);
}

test "dspark constants and layout math match reference" {
    try std.testing.expectEqual(@as(u32, 6656), KV_DIM + KV_DIM + HIDDEN_SIZE + HIDDEN_SIZE);
    try std.testing.expectEqual(@as(u32, 19968), 3 * CONV_VISIT_SITE_COLS);
    try std.testing.expectEqual(@as(u32, 1248), ceilDiv(NUM_VISITS * CONV_VISIT_SITE_COLS, VEC_WG_SIZE));
    try std.testing.expectEqual(@as(u32, 9), HIDDEN_SIZE / VEC_WG_SIZE);
    try std.testing.expectEqual(@as(u32, 24), RNN_WIDTH / 32);
    try std.testing.expectEqual(@as(u32, 0), HIDDEN_SIZE % 4);
    try std.testing.expectEqual(@as(u32, 25008), ceilDiv(UNPADDED_VOCAB, LOGITS_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 320), LOGITS_STAGE0_GROUPS);
    try std.testing.expectEqual(@as(u32, 2560), LOGITS_STAGE0_GROUPS * LOGITS_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 16), RECURRENT_GROUPS);
    try std.testing.expectEqual(@as(u32, 16), RANK / RECURRENT_GROUPS);
    try std.testing.expectEqual(@as(u32, 0), RANK % RECURRENT_GROUPS);
    try std.testing.expectEqual(@as(u32, 0x3db504f3), @as(u32, @bitCast(ATTN_SCALE_F32)));
    try std.testing.expectEqual(@as(u32, 1), RESID_NORM_FLAG_INIT);
    try std.testing.expectEqual(@as(u32, 2), RESID_NORM_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 1), BLOCK_QKV_FLAG_INTERLEAVED);
    try std.testing.expectEqual(@as(u32, 1), ATTN_FLAG_LOCAL);
    try std.testing.expectEqual(@as(u32, 2), ATTN_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 1), SWIGLU_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 2), SWIGLU_FLAG_INTERLEAVED);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), FUSE_TAPS_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, 5120), Q_DIM + 2 * KV_DIM);
    try std.testing.expectEqual(@as(u32, 18432), 2 * INTER_SIZE);

    // Verify rotate-half RoPE partner mapping and conv rollback site boundaries.
    for (0..HEAD_DIM) |d| {
        const expected: u32 = if (d < 64) @intCast(d + 64) else @intCast(d - 64);
        try std.testing.expectEqual(expected, @as(u32, @intCast(d)) ^ 64);
    }
    const site_offs = [_]u32{ 0, 1024, 2048, 4352 };
    const site_cs = [_]u32{ 1024, 1024, 2304, 2304 };
    for (0..CONV_VISIT_SITE_COLS) |col_u| {
        const col: u32 = @intCast(col_u);
        const site: usize = if (col < 1024) 0 else if (col < 2048) 1 else if (col < 4352) 2 else 3;
        const off = if (col < 1024) @as(u32, 0) else if (col < 2048) @as(u32, 1024) else if (col < 4352) @as(u32, 2048) else @as(u32, 4352);
        const sc = if (col < 2048) KV_DIM else HIDDEN_SIZE;
        try std.testing.expectEqual(site_offs[site], off);
        try std.testing.expectEqual(site_cs[site], sc);
        try std.testing.expect(col - off < sc);
    }
}

test "online group softmax stat merge matches reference top-1 probability and tie-break" {
    const logits = [_]f32{ 1.0, 2.5, -1.0, 2.5, 0.0, -3.0, 0.5, 1.25, 2.5, -0.5, 1.5 };
    const sentinel: u32 = 0xFFFFFFFF;
    const neg_max: f32 = -3.4028234e38;

    const GroupStat = struct { m: f32, l: f32, bv: f32, bi: u32 };
    var groups: [3]GroupStat = undefined;
    for (0..2) |g| {
        var bv: f32 = neg_max;
        var bi: u32 = sentinel;
        for (0..LOGITS_ROWS_PER_WG) |k| {
            const v = g * LOGITS_ROWS_PER_WG + k;
            if (v >= logits.len) continue;
            const lv = logits[v];
            if (bi == sentinel or lv > bv or (lv == bv and @as(u32, @intCast(v)) < bi)) {
                bv = lv;
                bi = @intCast(v);
            }
        }
        var gl: f32 = 0.0;
        for (0..LOGITS_ROWS_PER_WG) |k| {
            const v = g * LOGITS_ROWS_PER_WG + k;
            if (v >= logits.len) continue;
            gl += @exp(logits[v] - bv);
        }
        groups[g] = .{ .m = bv, .l = gl, .bv = bv, .bi = bi };
    }
    groups[2] = .{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel };

    var acc = GroupStat{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel };
    for (groups) |st| {
        const a_has = acc.l > 0.0;
        const b_has = st.l > 0.0;
        const both = a_has and b_has;
        const max_ab = @max(acc.m, st.m);
        const nm = if (both) max_ab else if (b_has) st.m else acc.m;
        const nl = if (both) acc.l * @exp(acc.m - max_ab) + st.l * @exp(st.m - max_ab) else if (b_has) st.l else acc.l;
        const b_wins = (st.bi != sentinel) and (acc.bi == sentinel or st.bv > acc.bv or (st.bv == acc.bv and st.bi < acc.bi));
        acc = .{
            .m = nm,
            .l = nl,
            .bv = if (b_wins) st.bv else acc.bv,
            .bi = if (b_wins) st.bi else acc.bi,
        };
    }

    var ref_max: f64 = -std.math.inf(f64);
    for (logits) |x| ref_max = @max(ref_max, @as(f64, x));
    var ref_sum: f64 = 0.0;
    for (logits) |x| ref_sum += @exp(@as(f64, x) - ref_max);
    const ref_prob: f32 = @floatCast(1.0 / ref_sum);
    const got_prob = std.math.clamp(@exp(acc.bv - acc.m) / acc.l, @as(f32, 0.0), @as(f32, 1.0));

    try std.testing.expectEqual(@as(u32, 1), acc.bi);
    try std.testing.expectApproxEqAbs(ref_prob, got_prob, 1e-6);
}

test "dspark cumulative-reach early exit spirv contract and markov simulation" {
    const a = std.testing.allocator;
    const thresh_bits: u32 = @bitCast(REACH_EARLY_EXIT_THRESH_F32);
    const one_bits: u32 = @bitCast(@as(f32, 1.0));
    try std.testing.expectEqual(@as(f32, 0.05), REACH_EARLY_EXIT_THRESH_F32);

    const inspect = struct {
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
    };

    const prep_words = try buildDsparkPrepDraft(a);
    defer a.free(prep_words);
    try std.testing.expect(inspect.hasConst(prep_words, one_bits));
    try std.testing.expect(inspect.hasConst(prep_words, thresh_bits));
    try std.testing.expect(inspect.hasOp(prep_words, spv.Op.bitcast));
    try std.testing.expect(inspect.hasOp(prep_words, spv.Op.select));

    const early_builders = .{
        buildDsparkRecurrentStep,
        buildDsparkLogitsArgmaxStage0,
        buildDsparkLogitsArgmaxStage1,
    };
    inline for (early_builders) |buildFn| {
        const words = try buildFn(a);
        defer a.free(words);
        try std.testing.expect(!inspect.hasConst(words, thresh_bits));
        try std.testing.expect(inspect.hasOp(words, spv.Op.u_greater_than));
        try std.testing.expect(inspect.hasOp(words, spv.Op.f_ord_less_than));
    }

    const sim = struct {
        const Out = struct {
            held: [MAX_DRAFT_DEPTH + 1]u32,
            probs: [MAX_DRAFT_DEPTH]f32,
            reach: f32,
            executed_steps: u32,
        };
        fn run(anchor: u32, step_toks: [MAX_DRAFT_DEPTH]u32, step_probs: [MAX_DRAFT_DEPTH]f32, init_reach: f32) Out {
            var out = Out{
                .held = @splat(0xDEAD),
                .probs = @splat(-1.0),
                .reach = init_reach,
                .executed_steps = 0,
            };
            out.held[0] = anchor;
            for (0..MAX_DRAFT_DEPTH) |s| {
                const cur_reach = out.reach;
                if (s > 0 and cur_reach < REACH_EARLY_EXIT_THRESH_F32) {
                    out.held[s + 1] = 0;
                    out.probs[s] = 0.0;
                    continue;
                }
                out.executed_steps += 1;
                out.held[s + 1] = step_toks[s];
                out.probs[s] = step_probs[s];
                const prev_reach = if (s == 0) @as(f32, 1.0) else cur_reach;
                out.reach = prev_reach * step_probs[s];
            }
            return out;
        }
    };

    const toks = [MAX_DRAFT_DEPTH]u32{ 11, 22, 33, 44, 55, 66, 77 };

    const hi = sim.run(9, toks, .{ 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8 }, 1.0);
    try std.testing.expectEqual(@as(u32, 7), hi.executed_steps);
    try std.testing.expectEqualSlices(u32, &.{ 9, 11, 22, 33, 44, 55, 66, 77 }, &hi.held);

    const low0 = sim.run(9, toks, .{ 0.04, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 }, 0.0);
    try std.testing.expectEqual(@as(u32, 1), low0.executed_steps);
    try std.testing.expectEqualSlices(u32, &.{ 9, 11, 0, 0, 0, 0, 0, 0 }, &low0.held);
    try std.testing.expectApproxEqAbs(@as(f32, 0.04), low0.probs[0], 1e-6);
    for (1..MAX_DRAFT_DEPTH) |s| try std.testing.expectEqual(@as(f32, 0.0), low0.probs[s]);

    const mid = sim.run(9, toks, .{ 0.4, 0.3, 0.3, 0.9, 0.9, 0.9, 0.9 }, 1.0);
    try std.testing.expectEqual(@as(u32, 3), mid.executed_steps);
    try std.testing.expectEqualSlices(u32, &.{ 9, 11, 22, 33, 0, 0, 0, 0 }, &mid.held);
    try std.testing.expectApproxEqAbs(@as(f32, 0.036), mid.reach, 1e-6);
    for (3..MAX_DRAFT_DEPTH) |s| try std.testing.expectEqual(@as(f32, 0.0), mid.probs[s]);

    const edge = sim.run(9, toks, .{ 0.05, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9 }, 1.0);
    try std.testing.expectEqual(@as(u32, 2), edge.executed_steps);
    try std.testing.expectEqualSlices(u32, &.{ 9, 11, 22, 0, 0, 0, 0, 0 }, &edge.held);
}

test "persistent 320-wg stage0 spirv lds barriers dont-unroll and zero loop lds" {
    const a = std.testing.allocator;
    const words = try buildDsparkLogitsArgmaxStage0(a);
    defer a.free(words);

    const bound = words[3];
    const type_size = try a.alloc(u32, bound);
    defer a.free(type_size);
    @memset(type_size, 0);

    const const_u32 = try a.alloc(u32, bound);
    defer a.free(const_u32);
    @memset(const_u32, 0);

    const ptr_pointee = try a.alloc(u32, bound);
    defer a.free(ptr_pointee);
    @memset(ptr_pointee, 0);

    const is_wg_ptr = try a.alloc(bool, bound);
    defer a.free(is_wg_ptr);
    @memset(is_wg_ptr, false);

    var lds_bytes: u64 = 0;
    var total_barriers: u32 = 0;
    var dont_unroll_loops: u32 = 0;
    var loop_merge_lbl: u32 = 0;
    var in_vocab_loop = false;
    var loop_barriers: u32 = 0;
    var loop_lds_loads: u32 = 0;
    var has_320 = false;
    var has_2560 = false;

    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        const inst = words[pos .. pos + wc];

        switch (op) {
            spv.Op.type_int, spv.Op.type_float => {
                type_size[inst[1]] = inst[2] / 8;
            },
            spv.Op.type_vector => {
                type_size[inst[1]] = type_size[inst[2]] * inst[3];
            },
            spv.Op.type_array => {
                type_size[inst[1]] = type_size[inst[2]] * const_u32[inst[3]];
            },
            spv.Op.type_pointer => {
                ptr_pointee[inst[1]] = inst[3];
                if (inst[2] == spv.StorageClass.workgroup) is_wg_ptr[inst[1]] = true;
            },
            spv.Op.constant => {
                if (wc == 4) {
                    const_u32[inst[2]] = inst[3];
                    if (inst[3] == LOGITS_STAGE0_GROUPS) has_320 = true;
                    if (inst[3] == LOGITS_STAGE0_GROUPS * LOGITS_ROWS_PER_WG) has_2560 = true;
                }
            },
            spv.Op.variable => {
                if (inst[3] == spv.StorageClass.workgroup) {
                    lds_bytes += type_size[ptr_pointee[inst[1]]];
                    is_wg_ptr[inst[2]] = true;
                }
            },
            spv.Op.access_chain => {
                if (wc >= 4 and is_wg_ptr[inst[1]]) is_wg_ptr[inst[2]] = true;
            },
            spv.Op.loop_merge => {
                if (wc >= 4 and (inst[3] & 0x2) != 0) {
                    dont_unroll_loops += 1;
                    loop_merge_lbl = inst[1];
                    in_vocab_loop = true;
                }
            },
            spv.Op.label => {
                if (in_vocab_loop and inst[1] == loop_merge_lbl) in_vocab_loop = false;
            },
            spv.Op.control_barrier => {
                total_barriers += 1;
                if (in_vocab_loop) loop_barriers += 1;
            },
            spv.Op.load => {
                if (in_vocab_loop and wc >= 4 and is_wg_ptr[inst[3]]) loop_lds_loads += 1;
            },
            else => {},
        }
        pos += wc;
    }

    try std.testing.expectEqual(@as(u64, 1152), lds_bytes);
    try std.testing.expectEqual(@as(u32, 2), total_barriers);
    try std.testing.expectEqual(@as(u32, 1), dont_unroll_loops);
    try std.testing.expectEqual(@as(u32, 0), loop_barriers);
    try std.testing.expectEqual(@as(u32, 0), loop_lds_loads);
    try std.testing.expect(has_320);
    try std.testing.expect(has_2560);
}
