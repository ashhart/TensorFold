//! Host verification for LBF11 lossless BF16 weight codec and pure-integer Tree-MTP budget planner.

const std = @import("std");
const t = std.testing;
const gpa = t.allocator;
const lbf11 = @import("lbf11_codec.zig");
const mtp = @import("tree_mtp_budget.zig");

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @intCast((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}

test "LBF11: exhaustive 65,536 / 65,536 u16 BF16 bit-pattern bijection (memcmp == 0)" {
    var all: [65536]u16 = undefined;
    for (0..65536) |i| {
        all[i] = @intCast(i);
        const sp = lbf11.splitBf16(all[i]);
        try t.expectEqual(all[i], lbf11.joinBf16(sp.exp, sp.sm));
    }

    for ([_]u32{ 16, 64, 256, 512, 4096 }) |tile_elems| {
        const encoded = try lbf11.encode(gpa, &all, tile_elems);
        defer gpa.free(encoded);
        const view = try lbf11.ContainerView.open(encoded);
        const decoded = try view.decodeAll(gpa);
        defer gpa.free(decoded);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&all), std.mem.sliceAsBytes(decoded));
    }

    var special = [_]u16{
        0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x7F80, 0xFF80,
        0x7F81, 0x7FC0, 0x7FFF, 0xFF81, 0xFFC0, 0xFFFF, 0x3F80, 0xBF80,
    };
    const enc_sp = try lbf11.encode(gpa, &special, 16);
    defer gpa.free(enc_sp);
    const view_sp = try lbf11.ContainerView.open(enc_sp);
    var out_sp: [special.len]u16 = undefined;
    try view_sp.decodeTile(0, &out_sp);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&special), std.mem.sliceAsBytes(&out_sp));
}

test "LBF11: realistic transformer BF16 weights achieve >= 25% net lossless compression and O(1) tile decode" {
    var prng = std.Random.DefaultPrng.init(0x4C42_4631_3100_0001);
    const rnd = prng.random();
    const total = 16384 + 137;
    const weights = try gpa.alloc(u16, total);
    defer gpa.free(weights);
    for (weights) |*w| {
        w.* = f32ToBf16(rnd.floatNorm(f32) * 0.02);
    }

    const encoded = try lbf11.encode(gpa, weights, lbf11.default_tile_elems);
    defer gpa.free(encoded);
    const raw_bytes: u64 = @intCast(weights.len * @sizeOf(u16));
    const bps = lbf11.savingsBps(raw_bytes, encoded.len);
    try t.expect(bps >= 2500);

    const view = try lbf11.ContainerView.open(encoded);
    const decoded = try view.decodeAll(gpa);
    defer gpa.free(decoded);
    try t.expectEqualSlices(u16, weights, decoded);

    for ([_]u32{ view.header.tile_count - 1, 0, view.header.tile_count / 2, 3 }) |ti| {
        const n = try view.tileLen(ti);
        const tile_buf = try gpa.alloc(u16, n);
        defer gpa.free(tile_buf);
        try view.decodeTile(ti, tile_buf);
        const lo: usize = @as(usize, ti) * lbf11.default_tile_elems;
        try t.expectEqualSlices(u16, weights[lo .. lo + n], tile_buf);
    }
}

test "LBF11: exercises all tile modes (raw, const_exp, dict2, dict3, dict4) and empty tensor" {
    const empty = try lbf11.encode(gpa, &.{}, 64);
    defer gpa.free(empty);
    const v_empty = try lbf11.ContainerView.open(empty);
    try t.expectEqual(@as(u32, 0), v_empty.header.tile_count);
    const dec_empty = try v_empty.decodeAll(gpa);
    defer gpa.free(dec_empty);
    try t.expectEqual(@as(usize, 0), dec_empty.len);
    try t.expectError(error.TileOutOfRange, v_empty.tileLen(0));

    var prng = std.Random.DefaultPrng.init(0x4C42_4631_3100_0002);
    const rnd = prng.random();
    const n = 256;
    var modes_seen: [5]bool = @splat(false);

    var cases: [5][n]u16 = undefined;
    for (0..n) |i| {
        cases[0][i] = lbf11.joinBf16(@intCast(i), @truncate(i * 37));
        cases[1][i] = lbf11.joinBf16(120, @truncate(i * 13 + 5));
        cases[2][i] = lbf11.joinBf16(119 + @as(u8, @intCast(i % 3)), @truncate(i * 29));
        cases[3][i] = lbf11.joinBf16(116 + @as(u8, @intCast(i % 7)), @truncate(rnd.int(u8)));
        cases[4][i] = lbf11.joinBf16(110 + @as(u8, @intCast(i % 14)), @truncate(rnd.int(u8)));
    }

    for (cases) |src| {
        const enc = try lbf11.encode(gpa, &src, n);
        defer gpa.free(enc);
        const view = try lbf11.ContainerView.open(enc);
        const tb = try view.tileBytes(0);
        modes_seen[tb[0]] = true;
        var dst: [n]u16 = undefined;
        try view.decodeTile(0, &dst);
        try t.expectEqualSlices(u16, &src, &dst);
    }
    for (modes_seen) |seen| try t.expect(seen);
}

test "LBF11: fail-closed refusals on bit flips, truncation, corrupt header/index/mode/pad bits" {
    var weights: [128]u16 = undefined;
    for (&weights, 0..) |*w, i| w.* = lbf11.joinBf16(118 + @as(u8, @intCast(i % 6)), @truncate(i * 19));

    try t.expectError(error.InvalidTileConfig, lbf11.encode(gpa, &weights, 8));
    try t.expectError(error.InvalidTileConfig, lbf11.encode(gpa, &weights, 20));
    try t.expectError(error.InvalidTileConfig, lbf11.encode(gpa, &weights, 8192));

    const enc = try lbf11.encode(gpa, &weights, 64);
    defer gpa.free(enc);

    for ([_]usize{ 0, 1, 15, lbf11.header_bytes, enc.len - 1 }) |cut| {
        try t.expectError(error.PayloadTooShort, lbf11.ContainerView.open(enc[0..@min(cut, lbf11.header_bytes + 3)]));
    }
    try t.expectError(error.ChecksumMismatch, lbf11.ContainerView.open(enc[0 .. enc.len - 1]));

    for ([_]usize{ 0, 5, 6, 24, lbf11.header_bytes, enc.len / 2, enc.len - 1 }) |pos| {
        const bad = try gpa.dupe(u8, enc);
        defer gpa.free(bad);
        bad[pos] ^= 0x01;
        const res = lbf11.ContainerView.open(bad);
        try t.expect(std.meta.isError(res));
    }

    const resign = struct {
        fn stamp(buf: []u8) void {
            const crc = std.hash.Crc32.hash(buf[0 .. buf.len - 4]);
            std.mem.writeInt(u32, buf[buf.len - 4 ..][0..4], crc, .little);
        }
    }.stamp;

    const bad_mode = try gpa.dupe(u8, enc);
    defer gpa.free(bad_mode);
    const payload_start = lbf11.header_bytes + 3 * 8;
    bad_mode[payload_start] = 99;
    resign(bad_mode);
    const v_mode = try lbf11.ContainerView.open(bad_mode);
    var out64: [64]u16 = undefined;
    try t.expectError(error.InvalidTileMode, v_mode.decodeTile(0, &out64));
    try t.expectError(error.OutputLengthMismatch, v_mode.decodeTile(0, out64[0..32]));

    const bad_idx = try gpa.dupe(u8, enc);
    defer gpa.free(bad_idx);
    std.mem.writeInt(u64, bad_idx[lbf11.header_bytes..][0..8], 1, .little);
    resign(bad_idx);
    try t.expectError(error.CorruptIndex, lbf11.ContainerView.open(bad_idx));

    var pad_src: [49]u16 = undefined;
    for (&pad_src, 0..) |*w, i| w.* = lbf11.joinBf16(118 + @as(u8, @intCast(i % 6)), @truncate(i));
    const enc_pad = try lbf11.encode(gpa, &pad_src, 64);
    defer gpa.free(enc_pad);
    const bad_pad = try gpa.dupe(u8, enc_pad);
    defer gpa.free(bad_pad);
    const p0 = lbf11.header_bytes + 2 * 8;
    const mode0: lbf11.TileMode = @fromBackingInt(@intCast(bad_pad[p0]));
    try t.expectEqual(lbf11.TileMode.dict3_esc, mode0);
    const last_code_byte = p0 + 1 + 7 + 2 + ((49 * 3 + 7) / 8) - 1;
    bad_pad[last_code_byte] |= 0x80;
    resign(bad_pad);
    const v_pad = try lbf11.ContainerView.open(bad_pad);
    var out49: [49]u16 = undefined;
    try t.expectError(error.CorruptTile, v_pad.decodeTile(0, &out49));
}

fn lbf11OomCase(a: std.mem.Allocator) !void {
    var src: [300]u16 = undefined;
    for (&src, 0..) |*w, i| w.* = lbf11.joinBf16(117 + @as(u8, @intCast(i % 7)), @truncate(i * 11));
    const enc = try lbf11.encode(a, &src, 64);
    defer a.free(enc);
    const view = try lbf11.ContainerView.open(enc);
    const dec = try view.decodeAll(a);
    defer a.free(dec);
    try t.expectEqualSlices(u16, &src, dec);
}

test "LBF11: zero leaks across every allocation failure point" {
    try t.checkAllAllocationFailures(gpa, lbf11OomCase, .{});
}

test "Tree-MTP budget: KV-headroom clamp never overshoots capacity and respects max_new and branch slots" {
    const cfg: mtp.BudgetConfig = .{
        .max_nodes = 16,
        .max_depth = 6,
        .max_width = 3,
        .max_branch_slots = 2,
        .verify_row_limit = 32,
        .kv_capacity = 100,
        .reserved_tail_tokens = 4,
    };
    try t.expectEqual(@as(u64, 96), cfg.usableKv());

    const cands = [_]mtp.CandidateNode{
        .{ .parent_idx = -1, .token_id = 10, .score_q16 = 65536 },
        .{ .parent_idx = 0, .token_id = 11, .score_q16 = 60000 },
        .{ .parent_idx = 0, .token_id = 12, .score_q16 = 50000 },
        .{ .parent_idx = 1, .token_id = 13, .score_q16 = 58000 },
        .{ .parent_idx = 1, .token_id = 14, .score_q16 = 45000 },
        .{ .parent_idx = 3, .token_id = 15, .score_q16 = 55000 },
        .{ .parent_idx = 3, .token_id = 16, .score_q16 = 40000 },
        .{ .parent_idx = 5, .token_id = 17, .score_q16 = 52000 },
        .{ .parent_idx = 5, .token_id = 18, .score_q16 = 35000 },
    };

    for (0..96) |kv_used| {
        const plan = try mtp.planTree(cfg, kv_used, 20, &cands);
        try t.expect(plan.kv_peak_during_verify <= cfg.usableKv());
        try t.expect(plan.kv_peak_during_verify <= cfg.kv_capacity);
        try t.expect(plan.node_count >= 1);
        try t.expect(plan.branch_slots_used <= cfg.max_branch_slots);
        try t.expect(plan.max_depth_used + 1 <= 20);
        const meta = try plan.verifyMetadata();
        try t.expectEqual(plan.node_count, meta.rows);
    }

    try t.expectError(error.KvHeadroomExhausted, mtp.planTree(cfg, 96, 20, &cands));
    try t.expectError(error.KvHeadroomExhausted, mtp.planTree(cfg, 100, 20, &cands));
    try t.expectError(error.GenerationBudgetExhausted, mtp.planTree(cfg, 10, 0, &cands));

    const last_slot = try mtp.planTree(cfg, 95, 20, &cands);
    try t.expectEqual(@as(u32, 1), last_slot.node_count);
    try t.expectEqual(@as(u64, 96), last_slot.kv_peak_during_verify);
    try t.expect(last_slot.clamped_by_kv);

    const gen_cap = try mtp.planTree(cfg, 10, 2, &cands);
    try t.expect(gen_cap.max_depth_used <= 1);
    try t.expect(gen_cap.clamped_by_branch_slots == false);

    const slot_cap_plan = try mtp.planTree(cfg, 10, 20, &cands);
    try t.expect(slot_cap_plan.branch_slots_used <= 2);
    try t.expect(slot_cap_plan.clamped_by_branch_slots);
}

test "Tree-MTP budget: longest-match verification path matches serial target decoding bit-for-bit" {
    const cfg: mtp.BudgetConfig = .{
        .max_nodes = 12,
        .max_depth = 5,
        .max_width = 4,
        .kv_capacity = 256,
    };
    const cands = [_]mtp.CandidateNode{
        .{ .parent_idx = -1, .token_id = 1, .score_q16 = 65536 },
        .{ .parent_idx = 0, .token_id = 100, .score_q16 = 60000 },
        .{ .parent_idx = 0, .token_id = 200, .score_q16 = 59000 },
        .{ .parent_idx = 1, .token_id = 101, .score_q16 = 58000 },
        .{ .parent_idx = 2, .token_id = 201, .score_q16 = 57000 },
        .{ .parent_idx = 4, .token_id = 202, .score_q16 = 56000 },
    };
    const plan = try mtp.planTree(cfg, 16, 10, &cands);
    try t.expectEqual(@as(u32, 6), plan.node_count);

    const target_branch2 = [_]u32{ 200, 999, 201, 999, 202, 777 };
    const sel = try mtp.selectVerifiedPath(&plan, &target_branch2);
    try t.expectEqualSlices(u32, &.{ 200, 201, 202, 777 }, sel.committedSlice());
    try t.expectEqual(@as(u32, 3), sel.accepted_drafts);
    try t.expectEqual(@as(u32, 5), sel.last_matched_node);
    try t.expectEqual(@as(u64, 4), sel.kv_slots_to_commit);

    const target_reject_all = [_]u32{ 555, 101, 201, 301, 401, 501 };
    const sel_rej = try mtp.selectVerifiedPath(&plan, &target_reject_all);
    try t.expectEqualSlices(u32, &.{555}, sel_rej.committedSlice());
    try t.expectEqual(@as(u32, 0), sel_rej.accepted_drafts);

    const dup_cands = [_]mtp.CandidateNode{
        .{ .parent_idx = -1, .token_id = 1, .score_q16 = 100 },
        .{ .parent_idx = 0, .token_id = 42, .score_q16 = 90 },
        .{ .parent_idx = 0, .token_id = 42, .score_q16 = 80 },
    };
    try t.expectError(error.DuplicateSiblingToken, mtp.planTree(cfg, 0, 8, &dup_cands));
}

test "Tree-MTP ledger: permutation-invariant session isolation and zero cross-session state bleed" {
    const cfg_a: mtp.BudgetConfig = .{ .max_nodes = 8, .max_depth = 4, .max_width = 3, .kv_capacity = 64 };
    const cfg_b: mtp.BudgetConfig = .{ .max_nodes = 6, .max_depth = 3, .max_width = 2, .kv_capacity = 40, .reserved_tail_tokens = 2 };
    const cands_a = [_]mtp.CandidateNode{
        .{ .parent_idx = -1, .token_id = 5, .score_q16 = 1000 },
        .{ .parent_idx = 0, .token_id = 6, .score_q16 = 900 },
        .{ .parent_idx = 1, .token_id = 7, .score_q16 = 800 },
        .{ .parent_idx = 2, .token_id = 8, .score_q16 = 700 },
    };
    const cands_b = [_]mtp.CandidateNode{
        .{ .parent_idx = -1, .token_id = 50, .score_q16 = 1000 },
        .{ .parent_idx = 0, .token_id = 51, .score_q16 = 900 },
        .{ .parent_idx = 0, .token_id = 52, .score_q16 = 850 },
    };
    const targets_a = [_]u32{ 6, 7, 99, 100 };
    const targets_b = [_]u32{ 52, 60, 61 };

    var reg_seq: mtp.LedgerRegistry = .{};
    defer reg_seq.deinit(gpa);
    try reg_seq.createSession(gpa, 101, cfg_a, 10, 30);
    try reg_seq.createSession(gpa, 202, cfg_b, 20, 15);
    for (0..3) |_| {
        const pa = try reg_seq.planForSession(101, &cands_a);
        _ = try reg_seq.commitRound(101, &pa, &targets_a);
    }
    for (0..3) |_| {
        const pb = try reg_seq.planForSession(202, &cands_b);
        _ = try reg_seq.commitRound(202, &pb, &targets_b);
    }

    var reg_mix: mtp.LedgerRegistry = .{};
    defer reg_mix.deinit(gpa);
    try reg_mix.createSession(gpa, 202, cfg_b, 20, 15);
    try reg_mix.createSession(gpa, 101, cfg_a, 10, 30);
    for (0..3) |_| {
        const pb = try reg_mix.planForSession(202, &cands_b);
        _ = try reg_mix.commitRound(202, &pb, &targets_b);
        const pa = try reg_mix.planForSession(101, &cands_a);
        _ = try reg_mix.commitRound(101, &pa, &targets_a);
    }

    const seq_a = try reg_seq.get(101);
    const mix_a = try reg_mix.get(101);
    const seq_b = try reg_seq.get(202);
    const mix_b = try reg_mix.get(202);
    try t.expectEqual(seq_a, mix_a);
    try t.expectEqual(seq_b, mix_b);
    try t.expectEqual(@as(u64, 6666), seq_a.acceptRateBps());
    try t.expectEqual(@as(u64, 5000), seq_b.acceptRateBps());

    try reg_mix.resetSession(202, 0, 10);
    const after_reset_a = try reg_mix.get(101);
    const after_reset_b = try reg_mix.get(202);
    try t.expectEqual(mix_a, after_reset_a);
    try t.expectEqual(@as(u64, 2), after_reset_b.epoch);
    try t.expectEqual(@as(u64, 0), after_reset_b.rounds);
    try t.expect(reg_mix.removeSession(202));
    try t.expectEqual(mix_a, try reg_mix.get(101));
    try t.expectError(error.UnknownSession, reg_mix.get(202));
}

fn ledgerOomCase(a: std.mem.Allocator) !void {
    const cfg: mtp.BudgetConfig = .{ .max_nodes = 8, .max_depth = 4, .max_width = 2, .kv_capacity = 64 };
    var reg: mtp.LedgerRegistry = .{};
    defer reg.deinit(a);
    for (0..16) |id| {
        try reg.createSession(a, @intCast(id + 1), cfg, 4, 20);
    }
    const cands = [_]mtp.CandidateNode{
        .{ .parent_idx = -1, .token_id = 1, .score_q16 = 100 },
        .{ .parent_idx = 0, .token_id = 2, .score_q16 = 90 },
    };
    const plan = try reg.planForSession(1, &cands);
    const sel = try reg.commitRound(1, &plan, &.{ 2, 3 });
    try t.expectEqualSlices(u32, &.{ 2, 3 }, sel.committedSlice());
}

test "Tree-MTP ledger: zero leaks across every allocation failure point" {
    try t.checkAllAllocationFailures(gpa, ledgerOomCase, .{});
}
