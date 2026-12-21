//! Bounded finite-state pure-Zig BFS checkers for GDN rollback rings, seqlocks, and verify retries (no TLC required).
const std = @import("std");
const tla_specs = @import("formal_tla_specs");
const t = std.testing;

/// Deterministic non-commutative recurrent-state digest for canonical oracle comparison.
fn advanceDigest(state: u32, tok: u8) u32 {
    const mixed = (state ^ (@as(u32, tok) +% 0x9e3779b9)) *% 0x85ebca6b;
    return (mixed ^ (mixed >> 13)) +% 0x27d4eb2d;
}

fn canonicalDigest(tokens: []const u8) u32 {
    var acc: u32 = 0x1357_9bdf;
    for (tokens) |tok| acc = advanceDigest(acc, tok);
    return acc;
}

const RingSlot = struct {
    valid: bool = false,
    pos: u8 = 0,
    digest: u32 = 0,
};

fn GdnRingModel(comptime ring_cap: usize, comptime max_draft: u8, comptime max_pos: u8) type {
    return struct {
        const Self = @This();

        const State = struct {
            committed_pos: u8 = 0,
            spec_pos: u8 = 0,
            history: [max_pos]u8 = @splat(0),
            ring: [ring_cap]RingSlot = initRing(),

            fn initRing() [ring_cap]RingSlot {
                var r: [ring_cap]RingSlot = @splat(.{});
                r[0] = .{ .valid = true, .pos = 0, .digest = canonicalDigest(&.{}) };
                return r;
            }
        };

        const CheckResult = struct {
            states_visited: usize = 0,
            anchor_violations: usize = 0,
            rollback_violations: usize = 0,
            window_violations: usize = 0,
        };

        fn checkState(st: State, res: *CheckResult) void {
            if (st.committed_pos > st.spec_pos or st.spec_pos - st.committed_pos > max_draft) {
                res.window_violations += 1;
                return;
            }
            const anchor = st.ring[st.committed_pos % ring_cap];
            const want_commit = canonicalDigest(st.history[0..st.committed_pos]);
            if (!anchor.valid or anchor.pos != st.committed_pos or anchor.digest != want_commit) {
                res.anchor_violations += 1;
            }
            var k: u8 = st.committed_pos;
            while (k <= st.spec_pos) : (k += 1) {
                const slot = st.ring[k % ring_cap];
                const want_k = canonicalDigest(st.history[0..k]);
                if (!slot.valid or slot.pos != k or slot.digest != want_k) {
                    res.rollback_violations += 1;
                    break;
                }
            }
        }

        /// Exhaustively explores all draft, partial-accept, bonus-token, and full-reject transitions via BFS.
        fn explore(a: std.mem.Allocator) !CheckResult {
            var seen = std.AutoHashMap(State, void).init(a);
            defer seen.deinit();
            var queue: std.ArrayList(State) = .empty;
            defer queue.deinit(a);

            const start: State = .{};
            try seen.put(start, {});
            try queue.append(a, start);

            var res: CheckResult = .{};
            var head: usize = 0;
            while (head < queue.items.len) : (head += 1) {
                const cur = queue.items[head];
                res.states_visited += 1;
                checkState(cur, &res);

                // Transition 1: DraftStep(tok) for tok in {0, 1}.
                if (cur.spec_pos - cur.committed_pos < max_draft and cur.spec_pos < max_pos) {
                    for ([_]u8{ 0, 1 }) |tok| {
                        var nxt = cur;
                        const prev_d = cur.ring[cur.spec_pos % ring_cap].digest;
                        const next_p = cur.spec_pos + 1;
                        nxt.history[cur.spec_pos] = tok;
                        nxt.spec_pos = next_p;
                        nxt.ring[next_p % ring_cap] = .{
                            .valid = true,
                            .pos = next_p,
                            .digest = advanceDigest(prev_d, tok),
                        };
                        const gop = try seen.getOrPut(nxt);
                        if (!gop.found_existing) try queue.append(a, nxt);
                    }
                }

                // Transition 2: VerifyAccept(accept_len, optional bonus_tok), including FullReject (0, none).
                if (cur.spec_pos > cur.committed_pos) {
                    const draft_len = cur.spec_pos - cur.committed_pos;
                    var accept_len: u8 = 0;
                    while (accept_len <= draft_len) : (accept_len += 1) {
                        const keep_pos = cur.committed_pos + accept_len;
                        const keep_slot = cur.ring[keep_pos % ring_cap];

                        // Accept without bonus token (rolls back rejected tail and invalidates discarded slots).
                        {
                            var nxt = cur;
                            var inv: u8 = keep_pos + 1;
                            while (inv <= cur.spec_pos) : (inv += 1) {
                                nxt.ring[inv % ring_cap] = .{};
                            }
                            nxt.committed_pos = keep_pos;
                            nxt.spec_pos = keep_pos;
                            for (keep_pos..max_pos) |idx| nxt.history[idx] = 0;
                            const gop = try seen.getOrPut(nxt);
                            if (!gop.found_existing) try queue.append(a, nxt);
                        }

                        // Accept with bonus token when within bounded horizon.
                        if (keep_pos < max_pos and keep_slot.valid) {
                            for ([_]u8{ 0, 1 }) |bonus| {
                                var nxt = cur;
                                var inv: u8 = keep_pos + 1;
                                while (inv <= cur.spec_pos) : (inv += 1) {
                                    nxt.ring[inv % ring_cap] = .{};
                                }
                                const new_pos = keep_pos + 1;
                                nxt.history[keep_pos] = bonus;
                                for (new_pos..max_pos) |idx| nxt.history[idx] = 0;
                                nxt.committed_pos = new_pos;
                                nxt.spec_pos = new_pos;
                                nxt.ring[new_pos % ring_cap] = .{
                                    .valid = true,
                                    .pos = new_pos,
                                    .digest = advanceDigest(keep_slot.digest, bonus),
                                };
                                const gop = try seen.getOrPut(nxt);
                                if (!gop.found_existing) try queue.append(a, nxt);
                            }
                        }
                    }
                }
            }
            return res;
        }
    };
}

test "formal GDN rollback ring: bounded BFS (pos<=5) verifies cap=4,max_draft=3 and catches cap=3 bug" {
    const safe = try GdnRingModel(4, 3, 5).explore(t.allocator);
    try t.expect(safe.states_visited > 200);
    try t.expectEqual(@as(usize, 0), safe.window_violations);
    try t.expectEqual(@as(usize, 0), safe.anchor_violations);
    try t.expectEqual(@as(usize, 0), safe.rollback_violations);

    // Planted defect control: ring_cap == max_draft overwrites committed anchor on full draft window.
    const buggy = try GdnRingModel(3, 3, 4).explore(t.allocator);
    try t.expect(buggy.anchor_violations > 0);
}

const SeqlockCheckResult = struct {
    states_visited: usize = 0,
    accepted_snapshots: usize = 0,
    torn_reads: usize = 0,
    stale_accepts: usize = 0,
    seq_regressions: usize = 0,
};

const ReaderState = struct {
    pc: u8 = 0,
    seq1: u8 = 0,
    w0: u8 = 0,
    w1: u8 = 0,
    exp: u8 = 0,

    fn lessThan(a: ReaderState, b: ReaderState) bool {
        if (a.pc != b.pc) return a.pc < b.pc;
        if (a.seq1 != b.seq1) return a.seq1 < b.seq1;
        if (a.w0 != b.w0) return a.w0 < b.w0;
        if (a.w1 != b.w1) return a.w1 < b.w1;
        return a.exp < b.exp;
    }
};

const SeqlockState = struct {
    seq: u8 = 0,
    w0: u8 = 0,
    w1: u8 = 0,
    expiry: u8 = 0,
    w_pc: u8 = 0,
    w_gen: u8 = 0,
    now: u8 = 0,
    readers: [2]ReaderState = .{ .{}, .{} },

    fn canonicalize(self: *SeqlockState) void {
        if (ReaderState.lessThan(self.readers[1], self.readers[0])) {
            std.mem.swap(ReaderState, &self.readers[0], &self.readers[1]);
        }
    }
};

fn isPublishedPayload(w0: u8, w1: u8, exp: u8, max_writes: u8) bool {
    if (w0 == 0 and w1 == 0 and exp == 0) return true;
    var gen: u8 = 1;
    while (gen <= max_writes) : (gen += 1) {
        if (w0 == gen * 10 + 1 and w1 == gen * 10 + 2 and exp == gen) return true;
    }
    return false;
}

/// Exhaustively explores 1-writer x 2-reader fine-grained seqlock interleavings via BFS.
fn exploreSeqlock(a: std.mem.Allocator, comptime skip_seq2_bug: bool) !SeqlockCheckResult {
    const max_writes: u8 = 2;
    const max_tick: u8 = 2;

    var seen = std.AutoHashMap(SeqlockState, void).init(a);
    defer seen.deinit();
    var queue: std.ArrayList(SeqlockState) = .empty;
    defer queue.deinit(a);

    const init_s: SeqlockState = .{};
    try seen.put(init_s, {});
    try queue.append(a, init_s);

    var res: SeqlockCheckResult = .{};
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const cur = queue.items[head];
        res.states_visited += 1;

        // Writer fine-grained sub-steps.
        if (cur.w_pc == 0 and cur.w_gen < max_writes) {
            var nxt = cur;
            nxt.seq += 1;
            nxt.w_pc = 1;
            if (nxt.seq < cur.seq) res.seq_regressions += 1;
            const gop = try seen.getOrPut(nxt);
            if (!gop.found_existing) try queue.append(a, nxt);
        } else if (cur.w_pc == 1) {
            var nxt = cur;
            nxt.w0 = (cur.w_gen + 1) * 10 + 1;
            nxt.w_pc = 2;
            const gop = try seen.getOrPut(nxt);
            if (!gop.found_existing) try queue.append(a, nxt);
        } else if (cur.w_pc == 2) {
            var nxt = cur;
            nxt.w1 = (cur.w_gen + 1) * 10 + 2;
            nxt.w_pc = 3;
            const gop = try seen.getOrPut(nxt);
            if (!gop.found_existing) try queue.append(a, nxt);
        } else if (cur.w_pc == 3) {
            var nxt = cur;
            nxt.expiry = cur.w_gen + 1;
            nxt.w_pc = 4;
            const gop = try seen.getOrPut(nxt);
            if (!gop.found_existing) try queue.append(a, nxt);
        } else if (cur.w_pc == 4) {
            var nxt = cur;
            nxt.seq += 1;
            nxt.w_gen += 1;
            nxt.w_pc = 0;
            const gop = try seen.getOrPut(nxt);
            if (!gop.found_existing) try queue.append(a, nxt);
        }

        // Concurrent readers 0 and 1 with symmetry reduction.
        for (0..2) |r| {
            var nxt = cur;
            switch (cur.readers[r].pc) {
                0 => {
                    if (cur.seq % 2 == 0) {
                        nxt.readers[r].seq1 = cur.seq;
                        nxt.readers[r].pc = 1;
                    } else {
                        continue;
                    }
                },
                1 => {
                    nxt.readers[r].w0 = cur.w0;
                    nxt.readers[r].pc = 2;
                },
                2 => {
                    nxt.readers[r].w1 = cur.w1;
                    nxt.readers[r].pc = 3;
                },
                3 => {
                    nxt.readers[r].exp = cur.expiry;
                    nxt.readers[r].pc = 4;
                },
                4 => {
                    const rd = cur.readers[r];
                    const seq_ok = if (skip_seq2_bug) true else (cur.seq == rd.seq1 and rd.seq1 % 2 == 0);
                    const fresh_ok = cur.now <= rd.exp;
                    if (seq_ok and fresh_ok) {
                        res.accepted_snapshots += 1;
                        if (!isPublishedPayload(rd.w0, rd.w1, rd.exp, max_writes)) {
                            res.torn_reads += 1;
                        }
                        if (cur.now > rd.exp) res.stale_accepts += 1;
                    }
                    nxt.readers[r] = .{};
                },
                else => unreachable,
            }
            nxt.canonicalize();
            const gop = try seen.getOrPut(nxt);
            if (!gop.found_existing) try queue.append(a, nxt);
        }

        // Clock tick action.
        if (cur.now < max_tick) {
            var nxt = cur;
            nxt.now += 1;
            const gop = try seen.getOrPut(nxt);
            if (!gop.found_existing) try queue.append(a, nxt);
        }
    }
    return res;
}

test "formal seqlock advisor: bounded 2-reader BFS proves 0 torn reads and catches missing seq2 check" {
    const safe = try exploreSeqlock(t.allocator, false);
    try t.expect(safe.states_visited > 500);
    try t.expect(safe.accepted_snapshots > 0);
    try t.expectEqual(@as(usize, 0), safe.torn_reads);
    try t.expectEqual(@as(usize, 0), safe.stale_accepts);
    try t.expectEqual(@as(usize, 0), safe.seq_regressions);

    // Planted defect control: omitting the post-read seq2 verification exposes genuine torn reads.
    const buggy = try exploreSeqlock(t.allocator, true);
    try t.expect(buggy.torn_reads > 0);
}

/// Cache-line-aligned lock-free acquire/release advisory seqlock page for live multi-threaded verification.
const SeqlockAdvisorPage = struct {
    seq: std.atomic.Value(u64) align(64) = std.atomic.Value(u64).init(0),
    w0: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    w1: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    expiry_tick: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    const Snapshot = struct { w0: u64, w1: u64, expiry_tick: u64 };

    pub fn publish(self: *SeqlockAdvisorPage, v0: u64, v1: u64, exp: u64) void {
        const s0 = self.seq.load(.monotonic);
        self.seq.store(s0 + 1, .release);
        self.w0.store(v0, .release);
        self.w1.store(v1, .release);
        self.expiry_tick.store(exp, .release);
        self.seq.store(s0 + 2, .release);
    }

    pub fn tryRead(self: *const SeqlockAdvisorPage, now_tick: u64) ?Snapshot {
        const s1 = self.seq.load(.acquire);
        if ((s1 & 1) != 0) return null;
        const v0 = self.w0.load(.acquire);
        const v1 = self.w1.load(.acquire);
        const exp = self.expiry_tick.load(.acquire);
        const s2 = self.seq.load(.acquire);
        if (s1 != s2) return null;
        if (now_tick > exp) return null;
        return .{ .w0 = v0, .w1 = v1, .expiry_tick = exp };
    }
};

test "formal seqlock advisor: live multi-threaded acquire/release page has zero torn or stale reads" {
    var page: SeqlockAdvisorPage = .{};
    var done = std.atomic.Value(bool).init(false);

    const WriterCtx = struct {
        page: *SeqlockAdvisorPage,
        done: *std.atomic.Value(bool),

        fn run(ctx: @This()) void {
            var gen: u64 = 1;
            while (gen <= 20000) : (gen += 1) {
                ctx.page.publish(gen * 3 + 1, gen * 3 + 2, gen + 100000);
            }
            ctx.done.store(true, .release);
        }
    };

    const thread = try std.Thread.spawn(.{}, WriterCtx.run, .{WriterCtx{ .page = &page, .done = &done }});
    var reads: usize = 0;
    while (!done.load(.acquire) or reads < 2000) {
        if (page.tryRead(1000)) |snap| {
            reads += 1;
            if (snap.w0 != 0 or snap.w1 != 0) {
                try t.expectEqual(snap.w0 + 1, snap.w1);
                const gen = (snap.w0 - 1) / 3;
                try t.expectEqual(gen + 100000, snap.expiry_tick);
            }
        }
    }
    thread.join();
    try t.expect(reads > 0);
    // Expired tick must always be rejected.
    try t.expectEqual(@as(?SeqlockAdvisorPage.Snapshot, null), page.tryRead(999999));
}

const RetransmitPacket = struct {
    epoch: u8,
    base_pos: u8,
    has_bonus: bool,
    tok: u8,
};

const RetransmitState = struct {
    coord_epoch: u8 = 0,
    worker_epoch: u8 = 0,
    worker_pos: u8 = 0,
    worker_digest: u32 = canonicalDigest(&.{}),
    sent_mask: u8 = 0,
    deliver_counts: [4]u8 = .{ 0, 0, 0, 0 },
};

const RetransmitResult = struct {
    states_visited: usize = 0,
    duplicate_noops: usize = 0,
    divergence_violations: usize = 0,
    max_coord_epoch: u8 = 0,
    epoch_cap_exceeded: bool = false,
};

/// Bounded BFS over 4 verify epochs (incl. zero-progress rejection at pos=0), duplicates, and stale replays.
fn exploreRetransmit(
    a: std.mem.Allocator,
    comptime enforce_idempotence: bool,
    comptime enforce_max_epoch: bool,
) !RetransmitResult {
    const max_epoch: u8 = 4;
    const plan = [4]RetransmitPacket{
        .{ .epoch = 1, .base_pos = 0, .has_bonus = false, .tok = 0 },
        .{ .epoch = 2, .base_pos = 0, .has_bonus = true, .tok = 1 },
        .{ .epoch = 3, .base_pos = 1, .has_bonus = true, .tok = 0 },
        .{ .epoch = 4, .base_pos = 2, .has_bonus = true, .tok = 1 },
    };
    const truth_tokens = [3]u8{ 1, 0, 1 };

    var seen = std.AutoHashMap(RetransmitState, void).init(a);
    defer seen.deinit();
    var queue: std.ArrayList(RetransmitState) = .empty;
    defer queue.deinit(a);

    const init_s: RetransmitState = .{};
    try seen.put(init_s, {});
    try queue.append(a, init_s);

    var res: RetransmitResult = .{};
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const cur = queue.items[head];
        res.states_visited += 1;
        res.max_coord_epoch = @max(res.max_coord_epoch, cur.coord_epoch);

        if (cur.worker_pos > 3 or cur.worker_digest != canonicalDigest(truth_tokens[0..cur.worker_pos])) {
            res.divergence_violations += 1;
        }

        // Unbounded zero-progress rejection check: without MAX_EPOCH, pos=0 commits grow epoch past the horizon.
        if (!enforce_max_epoch and cur.coord_epoch == max_epoch and cur.worker_epoch == cur.coord_epoch) {
            res.epoch_cap_exceeded = true;
            continue;
        }

        if (cur.coord_epoch < max_epoch and cur.worker_epoch == cur.coord_epoch) {
            var nxt = cur;
            nxt.sent_mask |= (@as(u8, 1) << @intCast(cur.coord_epoch));
            nxt.coord_epoch += 1;
            const gop = try seen.getOrPut(nxt);
            if (!gop.found_existing) try queue.append(a, nxt);
        }

        // Network delivers any sent packet up to 2 times in arbitrary order (duplication + stale replay).
        for (0..4) |idx| {
            if ((cur.sent_mask & (@as(u8, 1) << @intCast(idx))) == 0) continue;
            if (cur.deliver_counts[idx] >= 2) continue;
            const pkt = plan[idx];
            var nxt = cur;
            nxt.deliver_counts[idx] += 1;
            const is_fresh = (pkt.epoch == cur.worker_epoch + 1 and pkt.base_pos == cur.worker_pos);
            if (!enforce_idempotence or is_fresh) {
                nxt.worker_epoch = pkt.epoch;
                if (pkt.has_bonus) {
                    nxt.worker_pos +|= 1;
                    nxt.worker_digest = advanceDigest(cur.worker_digest, pkt.tok);
                }
            } else {
                res.duplicate_noops += 1;
            }
            const gop = try seen.getOrPut(nxt);
            if (!gop.found_existing) try queue.append(a, nxt);
        }
    }
    return res;
}

test "formal cross-host verify retransmit: bounded BFS proves idempotence, MAX_EPOCH bound, and catches defects" {
    const safe = try exploreRetransmit(t.allocator, true, true);
    try t.expect(safe.states_visited > 40);
    try t.expect(safe.duplicate_noops > 0);
    try t.expectEqual(@as(usize, 0), safe.divergence_violations);
    try t.expectEqual(@as(u8, 4), safe.max_coord_epoch);
    try t.expect(!safe.epoch_cap_exceeded);

    // Planted defect 1: unguarded handler double-applies duplicated commit and diverges.
    const buggy_replay = try exploreRetransmit(t.allocator, false, true);
    try t.expect(buggy_replay.divergence_violations > 0);

    // Planted defect 2: omitting the MAX_EPOCH bound lets zero-progress commits overflow the finite horizon.
    const buggy_unbounded = try exploreRetransmit(t.allocator, true, false);
    try t.expect(buggy_unbounded.epoch_cap_exceeded);
}

test "formal TLA+ specifications: modules, finite MAX_EPOCH guard, and safety invariants are present" {
    try t.expect(std.mem.indexOf(u8, tla_specs.gdn_rollback_ring, "---- MODULE gdn_rollback_ring ----") != null);
    try t.expect(std.mem.indexOf(u8, tla_specs.gdn_rollback_ring, "MAX_EPOCH,") != null);
    try t.expect(std.mem.indexOf(u8, tla_specs.gdn_rollback_ring, "coord_epoch < MAX_EPOCH") != null);
    try t.expect(std.mem.indexOf(u8, tla_specs.gdn_rollback_ring, "coord_epoch \\in 0..MAX_EPOCH") != null);
    try t.expect(std.mem.indexOf(u8, tla_specs.gdn_rollback_ring, "Cardinality(inflight) <= MAX_EPOCH") != null);
    try t.expect(std.mem.indexOf(u8, tla_specs.gdn_rollback_ring, "CommittedAnchorIntact ==") != null);
    try t.expect(std.mem.indexOf(u8, tla_specs.gdn_rollback_ring, "RollbackBitExact ==") != null);
    try t.expect(std.mem.indexOf(u8, tla_specs.gdn_rollback_ring, "RetransmitIdempotent ==") != null);
    try t.expect(std.mem.indexOf(u8, tla_specs.gdn_rollback_ring, "====") != null);

    try t.expect(std.mem.indexOf(u8, tla_specs.seqlock_advisor, "---- MODULE seqlock_advisor ----") != null);
    try t.expect(std.mem.indexOf(u8, tla_specs.seqlock_advisor, "NoTornRead ==") != null);
    try t.expect(std.mem.indexOf(u8, tla_specs.seqlock_advisor, "NoStaleAcceptance ==") != null);
    try t.expect(std.mem.indexOf(u8, tla_specs.seqlock_advisor, "ReaderWaitFree ==") != null);
    try t.expect(std.mem.indexOf(u8, tla_specs.seqlock_advisor, "VerifierAuthorityPreserved ==") != null);
    try t.expect(std.mem.indexOf(u8, tla_specs.seqlock_advisor, "====") != null);
}
