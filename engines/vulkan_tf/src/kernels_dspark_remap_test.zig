const std = @import("std");
const spv = @import("spv.zig");
const owner = @import("kernels_dspark.zig");
const common = @import("kernels_dspark_common.zig");
const RANK = common.RANK;
const MAX_DRAFT_DEPTH = common.MAX_DRAFT_DEPTH;
const VEC_WG_SIZE = common.VEC_WG_SIZE;
const LOGITS_ROWS_PER_WG = common.LOGITS_ROWS_PER_WG;
const REACH_EARLY_EXIT_THRESH_F32 = common.REACH_EARLY_EXIT_THRESH_F32;
const buildDsparkRecurrentStep = owner.buildDsparkRecurrentStep;
const buildDsparkLogitsArgmaxStage0 = owner.buildDsparkLogitsArgmaxStage0;
const buildDsparkLogitsArgmaxStage1 = owner.buildDsparkLogitsArgmaxStage1;
const buildDsparkPrepDraft = owner.buildDsparkPrepDraft;
const validateWithKhronosSpirvVal = owner.validateWithKhronosSpirvVal;

const validate_mod = @import("kernels_dspark_validate_test.zig");
const validateDeepModule = validate_mod.validateDeepModule;
const findSpirvValPath = validate_mod.findSpirvValPath;

test "dspark stage1 slot5 hot-id remap spirv contract and simulation" {
    const a = std.testing.allocator;
    const words = try buildDsparkLogitsArgmaxStage1(a);
    defer a.free(words);

    try validateDeepModule(a, words, .{ 256, 1, 1 }, 6);

    const bound = words[3];
    const const_u32 = try a.alloc(u32, bound);
    defer a.free(const_u32);
    @memset(const_u32, 0);

    var u64_ty_id: u32 = 0;
    var u64_zero_id: u32 = 0;
    var push_var_id: u32 = 0;
    var slot5_ptr_id: u32 = 0;
    var slot5_val_id: u32 = 0;
    var has_slot5_nonzero_cmp = false;

    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        const inst = words[pos .. pos + wc];

        switch (op) {
            spv.Op.type_int => {
                if (wc == 4 and inst[2] == 64 and inst[3] == 0) u64_ty_id = inst[1];
            },
            spv.Op.constant => {
                if (wc == 4) {
                    const_u32[inst[2]] = inst[3];
                } else if (wc == 5 and inst[1] == u64_ty_id and inst[3] == 0 and inst[4] == 0) {
                    u64_zero_id = inst[2];
                }
            },
            spv.Op.variable => {
                if (wc >= 4 and inst[3] == spv.StorageClass.push_constant) push_var_id = inst[2];
            },
            spv.Op.access_chain => {
                if (wc == 6 and push_var_id != 0 and inst[3] == push_var_id and const_u32[inst[5]] == 5) {
                    slot5_ptr_id = inst[2];
                }
            },
            spv.Op.load => {
                if (wc >= 4 and slot5_ptr_id != 0 and inst[3] == slot5_ptr_id) slot5_val_id = inst[2];
            },
            spv.Op.i_not_equal => {
                if (wc == 5 and slot5_val_id != 0 and u64_zero_id != 0) {
                    const cmp_ab = inst[3] == slot5_val_id and inst[4] == u64_zero_id;
                    const cmp_ba = inst[3] == u64_zero_id and inst[4] == slot5_val_id;
                    if (cmp_ab or cmp_ba) has_slot5_nonzero_cmp = true;
                }
            },
            else => {},
        }
        pos += wc;
    }

    try std.testing.expect(slot5_ptr_id != 0);
    try std.testing.expect(slot5_val_id != 0);
    try std.testing.expect(has_slot5_nonzero_cmp);

    const tool = try findSpirvValPath(a);
    defer if (tool) |p| a.free(p);
    if (tool) |t| {
        try validateWithKhronosSpirvVal(a, t, "logits_argmax_stage1_remap", words);
    }

    const sentinel: u32 = 0xFFFFFFFF;
    const neg_max: f32 = -3.4028234e38;
    const Stat = struct { m: f32, l: f32, bv: f32, bi: u32 };
    const State = struct {
        held: [MAX_DRAFT_DEPTH + 1]u32,
        probs: [MAX_DRAFT_DEPTH]f32,
        reach: f32,
    };

    const sim = struct {
        fn mergeStat(x: Stat, y: Stat) Stat {
            const a_has = x.l > 0.0;
            const b_has = y.l > 0.0;
            const both = a_has and b_has;
            const max_ab = @max(x.m, y.m);
            const nm = if (both) max_ab else if (b_has) y.m else x.m;
            const nl = if (both)
                x.l * @exp(x.m - max_ab) + y.l * @exp(y.m - max_ab)
            else if (b_has)
                y.l
            else
                x.l;
            const b_wins = (y.bi != sentinel) and (x.bi == sentinel or y.bv > x.bv or (y.bv == x.bv and y.bi < x.bi));
            return .{
                .m = nm,
                .l = nl,
                .bv = if (b_wins) y.bv else x.bv,
                .bi = if (b_wins) y.bi else x.bi,
            };
        }

        fn runStage1(stats: []const Stat, state: *State, step: u32, hot_ids: ?[]const u32) void {
            const cur_reach = state.reach;
            if (step > 0 and cur_reach < REACH_EARLY_EXIT_THRESH_F32) {
                state.held[step + 1] = 0;
                state.probs[step] = 0.0;
                return;
            }
            var sh: [VEC_WG_SIZE]Stat = undefined;
            for (0..VEC_WG_SIZE) |lid| {
                var acc = Stat{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel };
                var g: usize = lid;
                while (g < stats.len) : (g += VEC_WG_SIZE) {
                    acc = mergeStat(acc, stats[g]);
                }
                sh[lid] = acc;
            }
            inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
                for (0..stride) |lid| {
                    sh[lid] = mergeStat(sh[lid], sh[lid + stride]);
                }
            }
            const fin = sh[0];
            const has_winner = fin.bi != sentinel;
            const final_id: u32 = if (has_winner) fin.bi else 0;
            var mapped_id: u32 = final_id;
            if (has_winner) {
                if (hot_ids) |lut| mapped_id = lut[final_id];
            }
            state.held[step + 1] = mapped_id;

            const prob_ok = has_winner and fin.l > 0.0;
            const prob_out: f32 = if (prob_ok)
                std.math.clamp(@exp(fin.bv - fin.m) / fin.l, @as(f32, 0.0), @as(f32, 1.0))
            else
                0.0;
            state.probs[step] = prob_out;
            const prev_reach: f32 = if (step == 0) 1.0 else cur_reach;
            state.reach = prev_reach * prob_out;
        }
    };

    const hot_ids = [_]u32{ 17, 502, 8888, 77777, 149876, 200057 };
    const win4_stats = [_]Stat{
        .{ .m = 1.0, .l = 1.5, .bv = 1.0, .bi = 1 },
        .{ .m = 3.0, .l = 1.25, .bv = 3.0, .bi = 4 },
        .{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel },
    };

    // Identity mode (hot_ids == null): compact winner 4 passes through unchanged.
    var st_ident = State{ .held = @splat(0xDEAD), .probs = @splat(-1.0), .reach = 1.0 };
    st_ident.held[0] = 42;
    sim.runStage1(&win4_stats, &st_ident, 0, null);
    try std.testing.expectEqual(@as(u32, 4), st_ident.held[1]);
    const expect_prob: f32 = @floatCast(1.0 / (1.25 + 1.5 * @exp(@as(f64, -2.0))));
    try std.testing.expectApproxEqAbs(expect_prob, st_ident.probs[0], 1e-6);
    try std.testing.expectApproxEqAbs(expect_prob, st_ident.reach, 1e-6);

    // Remapped mode (hot_ids != null): compact winner 4 maps to original 149876 with identical prob/reach.
    var st_remap = State{ .held = @splat(0xDEAD), .probs = @splat(-1.0), .reach = 1.0 };
    st_remap.held[0] = 42;
    sim.runStage1(&win4_stats, &st_remap, 0, &hot_ids);
    try std.testing.expectEqual(@as(u32, 149876), st_remap.held[1]);
    try std.testing.expectEqual(st_ident.probs[0], st_remap.probs[0]);
    try std.testing.expectEqual(st_ident.reach, st_remap.reach);

    // Compact winner 0 still remaps via hot_ids[0] when has_winner is true.
    const win0_stats = [_]Stat{
        .{ .m = 2.0, .l = 2.0, .bv = 2.0, .bi = 0 },
    };
    sim.runStage1(&win0_stats, &st_remap, 1, &hot_ids);
    try std.testing.expectEqual(@as(u32, 17), st_remap.held[2]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), st_remap.probs[1], 1e-6);

    // No-winner (sentinel) writes 0 even when hot_ids != null and hot_ids[0] != 0.
    const empty_stats = [_]Stat{
        .{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel },
        .{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel },
    };
    var st_nowin_ident = State{ .held = @splat(0xDEAD), .probs = @splat(-1.0), .reach = 1.0 };
    sim.runStage1(&empty_stats, &st_nowin_ident, 0, null);
    try std.testing.expectEqual(@as(u32, 0), st_nowin_ident.held[1]);
    try std.testing.expectEqual(@as(f32, 0.0), st_nowin_ident.probs[0]);
    try std.testing.expectEqual(@as(f32, 0.0), st_nowin_ident.reach);

    var st_nowin_remap = State{ .held = @splat(0xDEAD), .probs = @splat(-1.0), .reach = 1.0 };
    sim.runStage1(&empty_stats, &st_nowin_remap, 0, &hot_ids);
    try std.testing.expectEqual(@as(u32, 0), st_nowin_remap.held[1]);
    try std.testing.expectEqual(@as(f32, 0.0), st_nowin_remap.probs[0]);
    try std.testing.expectEqual(@as(f32, 0.0), st_nowin_remap.reach);

    // Early-exit (step > 0 and reach < 0.05) writes 0 and skips remapping in both modes.
    const low_prob_stats = [_]Stat{
        .{ .m = 0.0, .l = 25.0, .bv = 0.0, .bi = 5 },
    };
    var st_early_ident = State{ .held = @splat(0xDEAD), .probs = @splat(-1.0), .reach = 1.0 };
    sim.runStage1(&low_prob_stats, &st_early_ident, 0, null);
    try std.testing.expectEqual(@as(u32, 5), st_early_ident.held[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.04), st_early_ident.reach, 1e-6);
    sim.runStage1(&win4_stats, &st_early_ident, 1, null);
    try std.testing.expectEqual(@as(u32, 0), st_early_ident.held[2]);
    try std.testing.expectEqual(@as(f32, 0.0), st_early_ident.probs[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.04), st_early_ident.reach, 1e-6);

    var st_early_remap = State{ .held = @splat(0xDEAD), .probs = @splat(-1.0), .reach = 1.0 };
    sim.runStage1(&low_prob_stats, &st_early_remap, 0, &hot_ids);
    try std.testing.expectEqual(@as(u32, 200057), st_early_remap.held[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.04), st_early_remap.reach, 1e-6);
    sim.runStage1(&win4_stats, &st_early_remap, 1, &hot_ids);
    try std.testing.expectEqual(@as(u32, 0), st_early_remap.held[2]);
    try std.testing.expectEqual(@as(f32, 0.0), st_early_remap.probs[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.04), st_early_remap.reach, 1e-6);
}

test "wave20b dynamic reach_buf[1] early-exit spirv contract and threshold simulation" {
    const a = std.testing.allocator;
    const default_bits: u32 = @bitCast(REACH_EARLY_EXIT_THRESH_F32);

    const prep_words = try buildDsparkPrepDraft(a);
    defer a.free(prep_words);
    try validateDeepModule(a, prep_words, .{ RANK, 1, 1 }, 5);

    const rec_words = try buildDsparkRecurrentStep(a);
    defer a.free(rec_words);
    try validateDeepModule(a, rec_words, .{ 32, 8, 1 }, 9);

    const s0_words = try buildDsparkLogitsArgmaxStage0(a);
    defer a.free(s0_words);
    try validateDeepModule(a, s0_words, .{ 32, LOGITS_ROWS_PER_WG, 1 }, 7);

    const s1_words = try buildDsparkLogitsArgmaxStage1(a);
    defer a.free(s1_words);
    try validateDeepModule(a, s1_words, .{ VEC_WG_SIZE, 1, 1 }, 6);

    // Verify prep_draft writes both reach_buf[0] and reach_buf[1] (offset +4 via addrF32(..., 1)) and Markov
    const hasU64Const4 = struct {
        fn check(words: []const u32) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == spv.Op.constant and wc == 4 and words[pos + 3] == 1) return true;
                pos += wc;
            }
            return false;
        }
    }.check;
    try std.testing.expect(hasU64Const4(prep_words));
    try std.testing.expect(hasU64Const4(rec_words));
    try std.testing.expect(hasU64Const4(s0_words));
    try std.testing.expect(hasU64Const4(s1_words));

    const sim = struct {
        fn prepReachBuf(slot4_hi: u32) [2]f32 {
            const thresh: f32 = if (slot4_hi != 0) @bitCast(slot4_hi) else REACH_EARLY_EXIT_THRESH_F32;
            return .{ 1.0, thresh };
        }
        fn runMarkov(slot4_hi: u32, step_probs: [MAX_DRAFT_DEPTH]f32) struct { executed: u32, out_probs: [MAX_DRAFT_DEPTH]f32, reach_buf: [2]f32 } {
            var reach_buf = prepReachBuf(slot4_hi);
            var out_probs: [MAX_DRAFT_DEPTH]f32 = @splat(-1.0);
            var executed: u32 = 0;
            for (0..MAX_DRAFT_DEPTH) |s| {
                const cur_reach = reach_buf[0];
                const thresh = reach_buf[1];
                if (s > 0 and cur_reach < thresh) {
                    out_probs[s] = 0.0;
                    continue;
                }
                executed += 1;
                out_probs[s] = step_probs[s];
                const prev_reach: f32 = if (s == 0) 1.0 else cur_reach;
                reach_buf[0] = prev_reach * step_probs[s];
            }
            return .{ .executed = executed, .out_probs = out_probs, .reach_buf = reach_buf };
        }
    };

    // Slot 4 hi == 0 keeps exact 0.05 default fallback in reach_buf[1].
    const p_seq = [MAX_DRAFT_DEPTH]f32{ 0.6, 0.5, 0.5, 0.9, 0.9, 0.9, 0.9 };
    const r_def = sim.runMarkov(0, p_seq);
    try std.testing.expectEqual(default_bits, @as(u32, @bitCast(r_def.reach_buf[1])));
    try std.testing.expectEqual(@as(u32, 7), r_def.executed);

    // Dynamic threshold 0.38 exits after step 1 (reach = 0.6 * 0.5 = 0.30 < 0.38) while keeping reach_buf[1]
    const t38_bits: u32 = @bitCast(@as(f32, 0.38));
    const r_38 = sim.runMarkov(t38_bits, p_seq);
    try std.testing.expectEqual(@as(u32, 2), r_38.executed);
    try std.testing.expectEqual(t38_bits, @as(u32, @bitCast(r_38.reach_buf[1])));
    try std.testing.expectApproxEqAbs(@as(f32, 0.30), r_38.reach_buf[0], 1e-6);
    for (2..MAX_DRAFT_DEPTH) |s| try std.testing.expectEqual(@as(f32, 0.0), r_38.out_probs[s]);

    // Dynamic threshold 0.19 exits after step 2 (reach = 0.6 * 0.5 * 0.5 = 0.15 < 0.19).
    const t19_bits: u32 = @bitCast(@as(f32, 0.19));
    const r_19 = sim.runMarkov(t19_bits, p_seq);
    try std.testing.expectEqual(@as(u32, 3), r_19.executed);
    try std.testing.expectEqual(t19_bits, @as(u32, @bitCast(r_19.reach_buf[1])));
    for (3..MAX_DRAFT_DEPTH) |s| try std.testing.expectEqual(@as(f32, 0.0), r_19.out_probs[s]);

    // Exact boundary equality (reach == thresh) does NOT early-exit because comparison is strict fLt.
    const r_eq = sim.runMarkov(t38_bits, .{ 0.38, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 });
    try std.testing.expectEqual(@as(u32, 2), r_eq.executed);
    try std.testing.expectApproxEqAbs(@as(f32, 0.99), r_eq.out_probs[1], 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), r_eq.out_probs[2]);
}
