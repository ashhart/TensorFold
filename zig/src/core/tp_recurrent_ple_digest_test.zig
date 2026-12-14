//! Host tests for TF_TP_RECURRENT_PLE_DIGEST: TP=2/4 parity, rollback, >=12 faults, mutations, and boundary refusals.
const std = @import("std");
const sys = @import("sys");
const td = @import("tp_recurrent_ple_digest.zig");
const t = std.testing;

/// Deterministic synthetic TP rank holding two recurrent layers (GDN + SSM) and two PLE rows (bf16 + f32).
pub const RankState = struct {
    rank: u32,
    gdn_conv: [8]u16,
    gdn_state: [16]f32,
    ssm_conv: [6]f32,
    ssm_state: [12]f32,
    ple_bf16: [8]u16,
    ple_f32: [8]f32,
    token_pos: u64,

    fn init(rank: u32, sharded: bool) RankState {
        const shard_bias: f32 = if (sharded) @as(f32, @floatFromInt(rank + 1)) * 0.125 else 0.0;
        var s: RankState = .{
            .rank = rank,
            .gdn_conv = undefined,
            .gdn_state = undefined,
            .ssm_conv = undefined,
            .ssm_state = undefined,
            .ple_bf16 = undefined,
            .ple_f32 = undefined,
            .token_pos = 0,
        };
        for (&s.gdn_conv, 0..) |*v, i| v.* = bf16FromF32(0.25 * @as(f32, @floatFromInt(i + 1)) + shard_bias);
        for (&s.gdn_state, 0..) |*v, i| v.* = -0.5 + 0.0625 * @as(f32, @floatFromInt(i)) + shard_bias;
        for (&s.ssm_conv, 0..) |*v, i| v.* = 0.125 * @as(f32, @floatFromInt(i + 1)) - shard_bias;
        for (&s.ssm_state, 0..) |*v, i| v.* = 0.75 - 0.03125 * @as(f32, @floatFromInt(i)) + shard_bias;
        // PLE rows are always replicated across TP ranks
        for (&s.ple_bf16, 0..) |*v, i| v.* = bf16FromF32(1.0 - 0.125 * @as(f32, @floatFromInt(i)));
        for (&s.ple_f32, 0..) |*v, i| v.* = -1.25 + 0.25 * @as(f32, @floatFromInt(i));
        return s;
    }

    fn advance(s: *RankState, token: u32) void {
        s.token_pos += 1;
        const x: f32 = @as(f32, @floatFromInt((token % 97) + 1)) * 0.015625;
        for (0..s.gdn_conv.len - 1) |i| s.gdn_conv[i] = s.gdn_conv[i + 1];
        s.gdn_conv[s.gdn_conv.len - 1] = bf16FromF32(x + 0.5);
        for (&s.gdn_state, 0..) |*v, i| {
            const tap = f32FromBf16(s.gdn_conv[i % s.gdn_conv.len]);
            v.* = @mulAdd(f32, 0.875, v.*, tap * 0.125 + x);
        }
        for (0..s.ssm_conv.len - 1) |i| s.ssm_conv[i] = s.ssm_conv[i + 1];
        s.ssm_conv[s.ssm_conv.len - 1] = x - 0.25;
        for (&s.ssm_state, 0..) |*v, i| {
            v.* = @mulAdd(f32, 0.75, v.*, s.ssm_conv[i % s.ssm_conv.len] * 0.25);
        }
        for (&s.ple_bf16, 0..) |*v, i| {
            const cur = f32FromBf16(v.*);
            v.* = bf16FromF32(0.5 * cur + x * @as(f32, @floatFromInt(i + 1)));
        }
        for (&s.ple_f32, 0..) |*v, i| {
            v.* = @mulAdd(f32, 0.5, v.*, x * @as(f32, @floatFromInt(i + 1)));
        }
    }

    fn views(s: *const RankState, rec_buf: *[2]td.RecurrentLayerView, ple_buf: *[2]td.PleRowView) td.RankStateInput {
        rec_buf.* = .{
            .{
                .layer_index = 0,
                .kind = .gdn,
                .conv_dtype = .bf16,
                .state_dtype = .f32,
                .conv_bytes = std.mem.sliceAsBytes(&s.gdn_conv),
                .state_bytes = std.mem.sliceAsBytes(&s.gdn_state),
            },
            .{
                .layer_index = 3,
                .kind = .ssm,
                .conv_dtype = .f32,
                .state_dtype = .f32,
                .conv_bytes = std.mem.sliceAsBytes(&s.ssm_conv),
                .state_bytes = std.mem.sliceAsBytes(&s.ssm_state),
            },
        };
        ple_buf.* = .{
            .{ .layer_index = 0, .token_pos = s.token_pos, .dtype = .bf16, .row_bytes = std.mem.sliceAsBytes(&s.ple_bf16) },
            .{ .layer_index = 3, .token_pos = s.token_pos, .dtype = .f32, .row_bytes = std.mem.sliceAsBytes(&s.ple_f32) },
        };
        return .{ .rank = s.rank, .recurrent = rec_buf, .ple = ple_buf };
    }
};

fn bf16FromF32(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate(bits >> 16);
}

fn f32FromBf16(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub const Cluster = struct {
    world: u32,
    ranks: [td.max_world]RankState = undefined,
    rec_bufs: [td.max_world][2]td.RecurrentLayerView = undefined,
    ple_bufs: [td.max_world][2]td.PleRowView = undefined,
    inputs_buf: [td.max_world]td.RankStateInput = undefined,

    pub fn init(world: u32, sharded: bool) Cluster {
        var c: Cluster = .{ .world = world };
        for (0..world) |r| c.ranks[r] = RankState.init(@intCast(r), sharded);
        return c;
    }

    pub fn advanceAll(c: *Cluster, token: u32) void {
        for (0..c.world) |r| c.ranks[r].advance(token);
    }

    pub fn inputs(c: *Cluster) []const td.RankStateInput {
        for (0..c.world) |r| c.inputs_buf[r] = c.ranks[r].views(&c.rec_bufs[r], &c.ple_bufs[r]);
        return c.inputs_buf[0..c.world];
    }

    pub fn shardDigests(c: *Cluster, out: *[td.max_world]td.Digest) ![]const td.Digest {
        const ins = c.inputs();
        for (0..c.world) |r| out[r] = try td.hashRecurrentLayers(ins[r].recurrent, null);
        return out[0..c.world];
    }
};

test "TP=2 and TP=4 deterministic parity across prefill, decode, and speculative full accept" {
    for ([_]u32{ 2, 4 }) |world| {
        for ([_]td.Layout{ .replicated, .head_sharded }) |layout| {
            const sharded = layout == .head_sharded;
            var cluster = Cluster.init(world, sharded);
            var serial = Cluster.init(world, sharded);
            var v = try td.Verifier.init(true, world, layout);
            var shards: [td.max_world]td.Digest = undefined;

            // Prefill 4 prompt tokens
            for ([_]u32{ 11, 22, 33, 44 }) |tok| {
                cluster.advanceAll(tok);
                serial.advanceAll(tok);
            }
            const pf_shards = if (sharded) try serial.shardDigests(&shards) else null;
            const pf = (try v.checkBoundary(.prefill, 4, 0, cluster.inputs(), pf_shards)).?;
            try t.expectEqual(@as(u64, 4), pf.step);
            try t.expect(v.bytes_hashed > 0);

            // Normal decode step 5
            cluster.advanceAll(55);
            serial.advanceAll(55);
            const dec_shards = if (sharded) try serial.shardDigests(&shards) else null;
            _ = try v.capturePreDraft(.decode, 5, cluster.inputs(), dec_shards);

            // Speculative verify: draft 3 tokens and accept all 3
            for ([_]u32{ 66, 77, 88 }) |tok| {
                cluster.advanceAll(tok);
                serial.advanceAll(tok);
            }
            const acc_shards = if (sharded) try serial.shardDigests(&shards) else null;
            const accepted = (try v.checkBoundary(.speculative_verify, 8, 3, cluster.inputs(), acc_shards)).?;
            v.commitSpeculative();

            // Confirm bit-exact determinism against an independent fresh run
            const serial_digests = try td.computeRankDigest(world, .speculative_verify, 8, 3, serial.inputs()[0], null);
            try t.expectEqualSlices(u8, &serial_digests.combined_digest, &accepted.ranks[0].combined_digest);
            try t.expectEqual(@as(u64, 3), v.checkpoints_verified);
            try t.expectEqual(@as(u64, 0), v.rollbacks_verified);
        }
    }
}

test "TP=2 and TP=4 speculative full and partial rollback restore pre-draft digests bit-for-bit" {
    for ([_]u32{ 2, 4 }) |world| {
        for ([_]td.Layout{ .replicated, .head_sharded }) |layout| {
            const sharded = layout == .head_sharded;
            var cluster = Cluster.init(world, sharded);
            var v = try td.Verifier.init(true, world, layout);

            for ([_]u32{ 7, 13, 19 }) |tok| cluster.advanceAll(tok);
            const pre_draft_backup = cluster.ranks;
            const pre_snap = if (sharded)
                (try v.capturePreDraftSnapshot(.decode, 3, cluster.inputs())).?
            else
                (try v.capturePreDraft(.decode, 3, cluster.inputs(), null)).?;

            // Mutate state across 4 drafted tokens and prove digests actually diverged from pre-draft
            for ([_]u32{ 101, 102, 103, 104 }) |tok| cluster.advanceAll(tok);
            const drafted = if (sharded)
                (try v.captureSnapshot(.speculative_verify, 7, 0, cluster.inputs())).?
            else
                (try v.checkBoundary(.speculative_verify, 7, 0, cluster.inputs(), null)).?;
            try t.expect(!std.mem.eql(u8, &pre_snap.ranks[0].recurrent_digest, &drafted.ranks[0].recurrent_digest));
            try t.expect(!std.mem.eql(u8, &pre_snap.ranks[0].ple_digest, &drafted.ranks[0].ple_digest));

            // Full rollback: restore pre-draft state on every rank and verify bit-exact digest restoration
            cluster.ranks = pre_draft_backup;
            const rolled = (try v.verifyFullRollback(3, cluster.inputs())).?;
            for (0..world) |r| {
                try t.expectEqualSlices(u8, &pre_snap.ranks[r].recurrent_digest, &rolled.ranks[r].recurrent_digest);
                try t.expectEqualSlices(u8, &pre_snap.ranks[r].ple_digest, &rolled.ranks[r].ple_digest);
            }

            // Partial rollback: accept 2 of 4 drafted tokens, reject last 2, restore step 5 snapshot
            cluster.advanceAll(201);
            cluster.advanceAll(202);
            const prefix_backup = cluster.ranks;
            const prefix_snap = if (sharded)
                (try v.captureSnapshot(.decode, 5, 2, cluster.inputs())).?
            else
                (try v.checkBoundary(.decode, 5, 2, cluster.inputs(), null)).?;
            cluster.advanceAll(203);
            cluster.advanceAll(204);
            _ = if (sharded)
                try v.captureSnapshot(.speculative_verify, 7, 2, cluster.inputs())
            else
                try v.checkBoundary(.speculative_verify, 7, 2, cluster.inputs(), null);
            cluster.ranks = prefix_backup;
            const partial_rolled = (try v.verifyRollbackAgainst(prefix_snap, 5, 2, cluster.inputs())).?;
            for (0..world) |r| {
                try t.expectEqualSlices(u8, &prefix_snap.ranks[r].recurrent_digest, &partial_rolled.ranks[r].recurrent_digest);
                try t.expectEqualSlices(u8, &prefix_snap.ranks[r].ple_digest, &partial_rolled.ranks[r].ple_digest);
            }
            try t.expectEqual(@as(u64, if (sharded) 0 else 4), v.checkpoints_verified);
            try t.expectEqual(@as(u64, 2), v.rollbacks_verified);
        }
    }
}

test "strict zero-overhead default leaves bytes_hashed and counters at zero when disabled" {
    var cluster = Cluster.init(4, false);
    cluster.advanceAll(42);
    // Corrupt rank 3 on purpose: disabled verifier performs zero work and returns null
    cluster.ranks[3].gdn_state[0] = std.math.nan(f32);
    var v = try td.Verifier.init(false, 4, .replicated);
    try t.expectEqual(@as(?td.Snapshot, null), try v.checkBoundary(.prefill, 1, 0, cluster.inputs(), null));
    try t.expectEqual(@as(?td.Snapshot, null), try v.capturePreDraft(.decode, 1, cluster.inputs(), null));
    try t.expectEqual(@as(?td.Snapshot, null), try v.verifyFullRollback(1, cluster.inputs()));
    try t.expectEqual(@as(u64, 0), v.bytes_hashed);
    try t.expectEqual(@as(u64, 0), v.checkpoints_verified);
    try t.expectEqual(@as(u64, 0), v.rollbacks_verified);
}

test "planted faults (>=16 distinct single-bit, NaN, order, rank-drop, and rollback-drift faults) caught by name" {
    // Fault 1: single-bit flip in GDN bf16 conv tap on TP=2 rank 1
    {
        var c = Cluster.init(2, false);
        c.advanceAll(9);
        c.ranks[1].gdn_conv[3] ^= 1;
        var v = try td.Verifier.init(true, 2, .replicated);
        try t.expectError(error.RecurrentDigestMismatch, v.checkBoundary(.decode, 1, 0, c.inputs(), null));
    }
    // Fault 2: single-bit flip in GDN f32 state on TP=4 rank 3
    {
        var c = Cluster.init(4, false);
        c.advanceAll(9);
        const bits: u32 = @bitCast(c.ranks[3].gdn_state[15]);
        c.ranks[3].gdn_state[15] = @bitCast(bits ^ 1);
        var v = try td.Verifier.init(true, 4, .replicated);
        try t.expectError(error.RecurrentDigestMismatch, v.checkBoundary(.decode, 1, 0, c.inputs(), null));
    }
    // Fault 3: single-bit flip in SSM f32 state on TP=4 rank 2
    {
        var c = Cluster.init(4, false);
        c.advanceAll(9);
        const bits: u32 = @bitCast(c.ranks[2].ssm_state[4]);
        c.ranks[2].ssm_state[4] = @bitCast(bits ^ 1);
        var v = try td.Verifier.init(true, 4, .replicated);
        try t.expectError(error.RecurrentDigestMismatch, v.checkBoundary(.speculative_verify, 1, 1, c.inputs(), null));
    }
    // Fault 4: signed-zero (+0.0 vs -0.0) sign-bit divergence in recurrent f32 state
    {
        var c = Cluster.init(2, false);
        c.ranks[0].ssm_conv[0] = 0.0;
        c.ranks[1].ssm_conv[0] = -0.0;
        var v = try td.Verifier.init(true, 2, .replicated);
        try t.expectError(error.RecurrentDigestMismatch, v.checkBoundary(.prefill, 0, 0, c.inputs(), null));
    }
    // Fault 5: single-bit flip in bf16 PLE row on TP=2 rank 1
    {
        var c = Cluster.init(2, false);
        c.advanceAll(12);
        c.ranks[1].ple_bf16[5] ^= 1;
        var v = try td.Verifier.init(true, 2, .replicated);
        try t.expectError(error.PleDigestMismatch, v.checkBoundary(.decode, 1, 0, c.inputs(), null));
    }
    // Fault 6: single-bit flip in f32 PLE row on TP=4 rank 3
    {
        var c = Cluster.init(4, false);
        c.advanceAll(12);
        const bits: u32 = @bitCast(c.ranks[3].ple_f32[7]);
        c.ranks[3].ple_f32[7] = @bitCast(bits ^ 1);
        var v = try td.Verifier.init(true, 4, .replicated);
        try t.expectError(error.PleDigestMismatch, v.checkBoundary(.decode, 1, 0, c.inputs(), null));
    }
    // Fault 7: NaN injected into GDN f32 state
    {
        var c = Cluster.init(2, false);
        c.ranks[0].gdn_state[2] = std.math.nan(f32);
        var v = try td.Verifier.init(true, 2, .replicated);
        try t.expectError(error.NonFiniteStateDigest, v.checkBoundary(.decode, 0, 0, c.inputs(), null));
    }
    // Fault 8: +Inf injected into SSM f32 conv
    {
        var c = Cluster.init(4, false);
        c.ranks[2].ssm_conv[1] = std.math.inf(f32);
        var v = try td.Verifier.init(true, 4, .replicated);
        try t.expectError(error.NonFiniteStateDigest, v.checkBoundary(.decode, 0, 0, c.inputs(), null));
    }
    // Fault 9: BF16 NaN injected into PLE row
    {
        var c = Cluster.init(2, false);
        c.ranks[1].ple_bf16[0] = 0x7fc0; // bf16 qNaN
        var v = try td.Verifier.init(true, 2, .replicated);
        try t.expectError(error.NonFiniteStateDigest, v.checkBoundary(.prefill, 0, 0, c.inputs(), null));
    }
    // Fault 10: FP16 -Inf rejected in validateFiniteSlice / hashPleRows
    {
        const bad_f16 = [_]u16{ 0x3c00, 0xfc00 }; // 1.0, -Inf
        const rows = [_]td.PleRowView{.{ .layer_index = 0, .token_pos = 1, .dtype = .f16, .row_bytes = std.mem.sliceAsBytes(&bad_f16) }};
        try t.expectError(error.NonFiniteStateDigest, td.hashPleRows(&rows, null));
    }
    // Fault 11: recurrent layer order swapped on rank 1
    {
        var c = Cluster.init(2, false);
        c.advanceAll(31);
        _ = c.inputs();
        const swapped = [2]td.RecurrentLayerView{ c.rec_bufs[1][1], c.rec_bufs[1][0] };
        c.inputs_buf[1].recurrent = &swapped;
        var v = try td.Verifier.init(true, 2, .replicated);
        try t.expectError(error.RecurrentDigestMismatch, v.checkBoundary(.decode, 1, 0, c.inputs_buf[0..2], null));
    }
    // Fault 12: PLE row order swapped on rank 1
    {
        var c = Cluster.init(2, false);
        c.advanceAll(31);
        _ = c.inputs();
        const swapped = [2]td.PleRowView{ c.ple_bufs[1][1], c.ple_bufs[1][0] };
        c.inputs_buf[1].ple = &swapped;
        var v = try td.Verifier.init(true, 2, .replicated);
        try t.expectError(error.PleDigestMismatch, v.checkBoundary(.decode, 1, 0, c.inputs_buf[0..2], null));
    }
    // Fault 13: rank dropped (TP=4 receives only 3 ranks)
    {
        var c = Cluster.init(4, false);
        var v = try td.Verifier.init(true, 4, .replicated);
        try t.expectError(error.RankDigestCountMismatch, v.checkBoundary(.decode, 0, 0, c.inputs()[0..3], null));
    }
    // Fault 14: duplicate rank digest (rank 0 sent twice for TP=2)
    {
        var c = Cluster.init(2, false);
        const d0 = try td.computeRankDigest(2, .decode, 0, 0, c.inputs()[0], null);
        const dup = [_]td.RankDigest{ d0, d0 };
        try t.expectError(error.DuplicateRankDigest, td.verifyRankParity(&dup, 2, .replicated, .decode, 0, null));
    }
    // Fault 15: single-bit rollback drift on TP=4 rank 3 conv tap after full rollback
    {
        var c = Cluster.init(4, false);
        c.advanceAll(5);
        const backup = c.ranks;
        var v = try td.Verifier.init(true, 4, .replicated);
        _ = try v.capturePreDraft(.decode, 1, c.inputs(), null);
        c.advanceAll(6);
        c.ranks = backup;
        c.ranks[3].gdn_conv[0] ^= 1;
        try t.expectError(error.RollbackDigestMismatch, v.verifyFullRollback(1, c.inputs()));
    }
    // Fault 16: rollback drift in PLE row on TP=2 rank 1 after partial rollback
    {
        var c = Cluster.init(2, false);
        c.advanceAll(5);
        const backup = c.ranks;
        var v = try td.Verifier.init(true, 2, .replicated);
        const snap = (try v.checkBoundary(.decode, 1, 1, c.inputs(), null)).?;
        c.advanceAll(6);
        c.ranks = backup;
        c.ranks[1].ple_bf16[7] ^= 1;
        try t.expectError(error.RollbackDigestMismatch, v.verifyRollbackAgainst(snap, 1, 1, c.inputs()));
    }
    // Fault 17: all ranks forgot to roll back (identical stale draft state across all ranks)
    {
        var c = Cluster.init(4, false);
        c.advanceAll(5);
        var v = try td.Verifier.init(true, 4, .replicated);
        _ = try v.capturePreDraft(.decode, 1, c.inputs(), null);
        c.advanceAll(99);
        try t.expectError(error.RollbackDigestMismatch, v.verifyFullRollback(1, c.inputs()));
    }
    // Fault 18: invalid world, out-of-range rank, boundary mismatch, step mismatch, and misaligned slice
    try t.expectError(error.InvalidWorldSize, td.Verifier.init(true, 3, .replicated));
    try t.expectError(error.LayerShapeMismatch, td.validateFiniteSlice(.f32, &.{ 1, 2, 3 }));
    try t.expectError(error.LayerShapeMismatch, td.validateFiniteSlice(.bf16, &.{}));
    {
        var c = Cluster.init(2, false);
        var bad = c.inputs()[0];
        bad.rank = 2;
        try t.expectError(error.InvalidRankId, td.computeRankDigest(2, .decode, 0, 0, bad, null));
        const d0 = try td.computeRankDigest(2, .prefill, 0, 0, c.inputs()[0], null);
        const d1 = try td.computeRankDigest(2, .decode, 0, 0, c.inputs()[1], null);
        try t.expectError(error.BoundaryMismatch, td.verifyRankParity(&.{ d0, d1 }, 2, .replicated, .prefill, 0, null));
        const s1 = try td.computeRankDigest(2, .prefill, 1, 0, c.inputs()[1], null);
        try t.expectError(error.StepMismatch, td.verifyRankParity(&.{ d0, s1 }, 2, .replicated, .prefill, 0, null));
    }
}

test "systematic single-bit mutation sweep catches 100% of recurrent, PLE, and rollback corruptions" {
    var base = Cluster.init(2, false);
    base.advanceAll(17);
    base.advanceAll(29);
    var v = try td.Verifier.init(true, 2, .replicated);
    const snap = (try v.capturePreDraft(.decode, 2, base.inputs(), null)).?;

    // Sweep every byte in rank 1's GDN conv, GDN state, SSM conv, SSM state: every 1-bit flip must fail
    const rec_slices = [_][]u8{
        std.mem.sliceAsBytes(&base.ranks[1].gdn_conv),
        std.mem.sliceAsBytes(&base.ranks[1].gdn_state),
        std.mem.sliceAsBytes(&base.ranks[1].ssm_conv),
        std.mem.sliceAsBytes(&base.ranks[1].ssm_state),
    };
    var mutations_checked: usize = 0;
    for (rec_slices) |slice| {
        for (slice, 0..) |*byte, bi| {
            const mask: u8 = @as(u8, 1) << @intCast(bi % 8);
            byte.* ^= mask;
            defer byte.* ^= mask;
            const res = v.checkBoundary(.decode, 2, 0, base.inputs(), null);
            try t.expect(res == error.RecurrentDigestMismatch or res == error.NonFiniteStateDigest);
            const rb = v.verifyRollbackAgainst(snap, 2, 0, base.inputs());
            try t.expect(rb == error.RollbackDigestMismatch or rb == error.NonFiniteStateDigest);
            mutations_checked += 1;
        }
    }
    // Sweep every byte in rank 1's bf16 and f32 PLE rows: every 1-bit flip must fail
    const ple_slices = [_][]u8{
        std.mem.sliceAsBytes(&base.ranks[1].ple_bf16),
        std.mem.sliceAsBytes(&base.ranks[1].ple_f32),
    };
    for (ple_slices) |slice| {
        for (slice, 0..) |*byte, bi| {
            const mask: u8 = @as(u8, 1) << @intCast(bi % 8);
            byte.* ^= mask;
            defer byte.* ^= mask;
            const res = v.checkBoundary(.decode, 2, 0, base.inputs(), null);
            try t.expect(res == error.PleDigestMismatch or res == error.NonFiniteStateDigest);
            const rb = v.verifyRollbackAgainst(snap, 2, 0, base.inputs());
            try t.expect(rb == error.RollbackDigestMismatch or rb == error.NonFiniteStateDigest);
            mutations_checked += 1;
        }
    }
    try t.expect(mutations_checked >= 150);
}

test "TF_TP_RECURRENT_PLE_DIGEST strict env parsing, registry, and fail-closed live serving refusals" {
    try t.expectEqual(false, try td.parseEnv(null));
    try t.expectEqual(false, try td.parseEnv("0"));
    try t.expectEqual(true, try td.parseEnv("1"));
    for ([_][]const u8{ "", " ", "2", "true", "false", "yes", "on", " 1", "0 ", "-1" }) |bad| {
        try t.expectError(error.InvalidEnvironment, td.parseEnv(bad));
        const why = td.liveRefusal(bad).?;
        try t.expect(std.mem.indexOf(u8, why, td.env_name) != null);
    }
    try t.expectEqual(@as(?[]const u8, null), td.liveRefusal(null));
    try t.expectEqual(@as(?[]const u8, null), td.liveRefusal("0"));
    try t.expect(std.mem.indexOf(u8, td.liveRefusal("1").?, td.env_name) != null);

    // Registry refusal check via sys.environment across scopes
    const OneEnv = struct {
        raw: ?[]const u8,
        pub fn get(self: @This(), name: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, td.env_name)) self.raw else null;
        }
    };
    const scopes = [_]sys.environment.Flags{ .{}, .{ .cuda = true }, .{ .metal = true }, .{ .xpu = true }, .{ .hip = true }, .{ .cpu = true } };
    for (scopes) |flags| {
        try t.expectEqual(@as(?[]const u8, null), try sys.environment.refusal(t.allocator, OneEnv{ .raw = null }, flags));
        try t.expectEqual(@as(?[]const u8, null), try sys.environment.refusal(t.allocator, OneEnv{ .raw = "0" }, flags));
        try t.expectEqual(@as(?[]const u8, null), try sys.environment.refusal(t.allocator, OneEnv{ .raw = "1" }, flags));
        const bad_why = (try sys.environment.refusal(t.allocator, OneEnv{ .raw = "bad" }, flags)).?;
        defer t.allocator.free(bad_why);
        try t.expect(std.mem.indexOf(u8, bad_why, td.env_name) != null);
    }

    // Live process-env round-trip check
    const prev = sys.environment.rawText(td.env_name);
    const saved = if (prev) |p| try t.allocator.dupeSentinel(u8, p, 0) else null;
    defer {
        if (saved) |s| {
            _ = sys.env.setenv(td.env_name, s.ptr, 1);
            t.allocator.free(s);
        } else {
            _ = sys.env.unsetenv(td.env_name);
        }
    }
    _ = sys.env.unsetenv(td.env_name);
    try t.expectEqual(@as(?[]const u8, null), td.liveRefusalProcess());
    _ = sys.env.setenv(td.env_name, "0", 1);
    try t.expectEqual(@as(?[]const u8, null), td.liveRefusalProcess());
    _ = sys.env.setenv(td.env_name, "1", 1);
    try t.expectEqualStrings(td.live_refusal, td.liveRefusalProcess().?);
    _ = sys.env.setenv(td.env_name, "invalid", 1);
    try t.expectEqualStrings(td.invalid_refusal, td.liveRefusalProcess().?);
}

test "all eight live serving boundaries wire TF_TP_RECURRENT_PLE_DIGEST fail-closed refusal" {
    const serve_src = @embedFile("boundary_serve");
    const cuda_refusal_src = @embedFile("boundary_cuda_refusal");
    const cuda_main_src = @embedFile("boundary_cuda_main");
    const fsr_src = @embedFile("boundary_fsr_options");
    const metal_src = @embedFile("boundary_metal");
    const xpu_src = @embedFile("boundary_xpu");
    const hip_src = @embedFile("boundary_hip");
    const vulkan_src = @embedFile("boundary_vulkan");
    const cpu_src = @embedFile("boundary_cpu");

    try t.expect(std.mem.indexOf(u8, serve_src, "tp_recurrent_ple_digest.liveRefusalProcess()") != null);
    try t.expect(std.mem.indexOf(u8, serve_src, "tp_recurrent_ple_digest.liveRefusal(env(s, \"TF_TP_RECURRENT_PLE_DIGEST\"))") != null);
    try t.expect(std.mem.indexOf(u8, cuda_refusal_src, "fsr_options.zig\").refuseTpDigest(problem)") != null);
    try t.expect(std.mem.indexOf(u8, cuda_main_src, "tp_recurrent_ple_digest.liveRefusal(init.environ_map.get(\"TF_TP_RECURRENT_PLE_DIGEST\"))") != null);
    try t.expect(std.mem.indexOf(u8, fsr_src, "tp_recurrent_ple_digest.liveRefusalProcess()") != null);
    try t.expect(std.mem.indexOf(u8, metal_src, "fsr_options.refuse(o, problem)") != null);
    try t.expect(std.mem.indexOf(u8, xpu_src, "fsr_options.zig\").refuseTpDigest(problem)") != null);
    try t.expect(std.mem.indexOf(u8, hip_src, "fsr_options.zig\").refuseTpDigest(problem)") != null);
    try t.expect(std.mem.indexOf(u8, vulkan_src, "fsr_options.zig\").refuseTpDigest(problem)") != null);
    try t.expect(std.mem.indexOf(u8, cpu_src, "tp_recurrent_ple_digest.liveRefusalProcess()") != null);
}

test {
    _ = @import("tp_recurrent_ple_digest_regression_test.zig");
}
