//! Multi-generational candidate scheduler and outcome recorder for TensorFold Myelin.
const std = @import("std");
const fg = @import("genome.zig");
const bench = @import("bench.zig");
const st = @import("state.zig");
const pol = @import("policy.zig");
const exp = @import("explore.zig");
const rc = @import("receipts.zig");
const Allocator = std.mem.Allocator;

pub const NextJob = struct {
    shape_idx: usize,
    key: fg.ShapeKey,
    genome: fg.Genome,
    origin: pol.JobOrigin,
    donor_id: u32 = 0,
    reset_epoch: u64 = 0,
};

pub const FastIdleNs: i64 = 250_000_000;
pub const ForageIdleNs: i64 = 900_000_000;
pub const ForageCadenceNs: i64 = 350_000_000;

/// Picks the next unvisited candidate across fast convergence (stages 0-2) or continuous idle foraging (stage 3).
pub fn pickNextCandidate(
    state: *st.State,
    cached_entries: []const fg.CacheEntry,
    cached_tried: []bool,
    allow_sk: bool,
    force_step: bool,
    now_ns: i64,
    last_infer_ns: i64,
    last_forage_ns: *i64,
) ?NextJob {
    state.mutex.lockUncancelable(state.io);
    defer state.mutex.unlock(state.io);
    return pickNextCandidateLocked(state, cached_entries, cached_tried, allow_sk, force_step, now_ns, last_infer_ns, last_forage_ns);
}

/// Same as `pickNextCandidate` when the caller already holds `state.mutex`.
pub fn pickNextCandidateLocked(
    state: *st.State,
    cached_entries: []const fg.CacheEntry,
    cached_tried: []bool,
    allow_sk: bool,
    force_step: bool,
    now_ns: i64,
    last_infer_ns: i64,
    last_forage_ns: *i64,
) ?NextJob {
    if (state.paused.load(.acquire) or state.currentMode() == .baseline) return null;
    if (!force_step and last_infer_ns > 0 and now_ns - last_infer_ns < FastIdleNs) return null;

    while (pickBestFastShape(state)) |idx| {
        const s = &state.shapes[idx];
        if (s.stage == 0) {
            s.stage = 1;
            s.cand_cursor = 0;
            for (cached_entries, 0..) |entry, ci| {
                if (!cached_tried[ci] and std.meta.eql(entry.key, s.key) and !s.visited.contains(entry.genome)) {
                    cached_tried[ci] = true;
                    _ = s.visited.insert(entry.genome);
                    s.state = .compiling;
                    return .{ .shape_idx = idx, .key = s.key, .genome = entry.genome, .origin = if (entry.suggestion) .transfer else .cache };
                }
            }
        }
        var cands: [32]fg.Genome = undefined;
        if (s.stage == 1) {
            const n = fg.Genome.stage1Candidates(s.key, s.baseline_genome, s.last_rows, allow_sk, &cands);
            while (s.cand_cursor < n) {
                const cand = cands[s.cand_cursor];
                s.cand_cursor += 1;
                if (s.visited.contains(cand)) continue;
                _ = s.visited.insert(cand);
                s.state = .compiling;
                return .{ .shape_idx = idx, .key = s.key, .genome = cand, .origin = .stage1 };
            }
            s.stage = 2;
            s.cand_cursor = 0;
        }
        if (s.stage == 2) {
            const regime = pol.regimeFor(s.key, s.last_rows);
            const hall = state.hall.slice(regime);
            while (s.transfer_cursor < hall.len) {
                const he = hall[s.transfer_cursor];
                s.transfer_cursor += 1;
                if (he.source_id == s.id or !he.genome.isValid(s.key, allow_sk)) continue;
                if (s.key.phase == .decode and s.last_rows > 1 and he.genome.compact_m1) continue;
                if (s.visited.contains(he.genome)) continue;
                _ = s.visited.insert(he.genome);
                s.state = .compiling;
                return .{ .shape_idx = idx, .key = s.key, .genome = he.genome, .origin = .transfer, .donor_id = he.source_id };
            }
            if (s.promotions > 0) {
                const ru_opt = s.runnerUp();
                var bred_n: usize = 0;
                if (ru_opt) |ru| {
                    var tmp_b: [8]fg.Genome = undefined;
                    bred_n = fg.Genome.crossoverBreed(s.key, s.active_genome, ru, allow_sk, &tmp_b);
                }
                const n = fg.Genome.stage2Mutations(s.key, s.active_genome, ru_opt, s.last_rows, allow_sk, &cands);
                while (s.cand_cursor < n) {
                    const ci = s.cand_cursor;
                    const cand = cands[ci];
                    s.cand_cursor += 1;
                    if (s.visited.contains(cand)) continue;
                    _ = s.visited.insert(cand);
                    s.state = .compiling;
                    return .{ .shape_idx = idx, .key = s.key, .genome = cand, .origin = if (ci < bred_n) .breed else .stage2 };
                }
            }
            s.stage = 3;
            s.state = if (s.promotions > 0) .evolved else .optimal;
        }
    }

    if (state.shape_count == 0) return null;
    if (!state.continuous.load(.acquire)) {
        updateIdleActivityLocked(state, false);
        return null;
    }
    if (!force_step) {
        if (last_infer_ns > 0 and now_ns - last_infer_ns < ForageIdleNs) return null;
        if (last_forage_ns.* > 0 and now_ns - last_forage_ns.* < ForageCadenceNs) return null;
    }

    while (pickBestForageShape(state)) |idx| {
        const s = &state.shapes[idx];
        const regime = pol.regimeFor(s.key, s.last_rows);
        const hall = state.hall.slice(regime);
        var el_buf: [4]fg.Genome = undefined;
        var el_n: usize = 0;
        for (s.elites) |e| if (e.valid) {
            el_buf[el_n] = e.genome;
            el_n += 1;
        };
        if (exp.nextForageCandidate(s.key, s.last_rows, allow_sk, s.active_genome, el_buf[0..el_n], hall, &s.visited, &s.rng_state)) |prop| {
            _ = s.visited.insert(prop.genome);
            s.state = .foraging;
            last_forage_ns.* = now_ns;
            return .{ .shape_idx = idx, .key = s.key, .genome = prop.genome, .origin = prop.origin, .donor_id = prop.donor_id };
        }
        s.stage = 4;
        s.state = .proven;
    }

    state.clearLiveTargetLocked();
    updateIdleActivityLocked(state, true);
    return null;
}

/// Records verification outcome, advances generations on breakthroughs, ripples Hall-of-Fame DNA, and saves cache.
pub fn recordOutcome(
    gpa: Allocator,
    state: *st.State,
    shape_idx: usize,
    key: fg.ShapeKey,
    genome: fg.Genome,
    origin: pol.JobOrigin,
    donor_id: u32,
    source_owned: ?[]u8,
    out: bench.EvalOutcome,
    bench_rows: u32,
    journal_depth: u32,
    promoted: bool,
    lbl: []const u8,
    dna: []const u8,
    mbuf: *[160]u8,
) void {
    state.mutex.lockUncancelable(state.io);
    defer state.mutex.unlock(state.io);
    recordOutcomeLocked(gpa, state, shape_idx, key, genome, origin, donor_id, source_owned, out, bench_rows, journal_depth, promoted, lbl, dna, mbuf);
}

pub fn recordOutcomeLocked(
    gpa: Allocator,
    state: *st.State,
    shape_idx: usize,
    key: fg.ShapeKey,
    genome: fg.Genome,
    origin: pol.JobOrigin,
    donor_id: u32,
    source_owned: ?[]u8,
    out: bench.EvalOutcome,
    bench_rows: u32,
    journal_depth: u32,
    promoted: bool,
    lbl: []const u8,
    dna: []const u8,
    mbuf: *[160]u8,
) void {
    state.clearLiveTargetLocked();
    if (shape_idx >= state.shape_count) return;
    const rec = &state.shapes[shape_idx];
    _ = rec.visited.insert(genome);
    rec.candidates_tested += 1;
    rec.bench_rows = bench_rows;
    rec.compile_ms_last = out.compile_ms;
    state.total_exact_checks += 1;
    if (out.passed_exact) {
        state.total_exact_passes += 1;
        rec.recordElite(genome, out.candidate_us);
    }
    if (rec.baseline_us == 0 and out.baseline_us > 0) {
        rec.baseline_us = out.baseline_us;
        rec.recordElite(rec.baseline_genome, out.baseline_us);
    }
    if (rec.base_max_threads == 0 and out.base_max_threads > 0) {
        rec.base_max_threads = out.base_max_threads;
        rec.base_tgem_bytes = out.base_tgem_bytes;
        if (rec.active_max_threads == 0) {
            rec.active_max_threads = out.base_max_threads;
            rec.active_tgem_bytes = out.base_tgem_bytes;
        }
    }
    if (rec.active_us == 0 and out.baseline_us > 0) rec.active_us = out.baseline_us;

    if (promoted) {
        if (rec.active_source) |old_src| gpa.free(old_src);
        rec.active_source = source_owned;
        rec.code_sha256 = if (source_owned) |src| rc.sha256Hex(src) else @splat('0');
        rec.custom = false;
        rec.custom_label_len = 0;
        rec.witness_calls = 0;
        rec.journal_depth = journal_depth;
        rec.active_genome = genome;
        rec.active_max_threads = out.cand_max_threads;
        rec.active_tgem_bytes = out.cand_tgem_bytes;
        rec.bit_exact = out.bit_exact and genome.bitExact(key);
        rec.checked_rows = out.served_rows;
        rec.served_blocks = @import("widen.zig").wonAt(bench_rows, out.served_rows);
        if (rec.promotions == 0 or out.vs_main) {
            rec.baseline_us = out.baseline_us;
            rec.active_us = out.candidate_us;
            rec.gain_pct = out.gain_pct;
        } else {
            const prev = @max(0.0, rec.gain_pct);
            const comp = 100.0 - (100.0 - prev) * (100.0 - out.gain_pct) / 100.0;
            rec.gain_pct = comp;
            rec.active_us = rec.baseline_us * (1.0 - comp / 100.0);
        }
        rec.promotions += 1;
        if (rec.stage >= 2) {
            rec.generation += 1;
            if (rec.generation > state.max_generation) state.max_generation = rec.generation;
            rec.stage = 2;
            rec.cand_cursor = 0;
            rec.transfer_cursor = 0;
        }
        rec.recordLineage(.{
            .gen = rec.generation,
            .origin = origin,
            .genome = genome,
            .us = rec.active_us,
            .gain_pct = rec.gain_pct,
            .donor_id = donor_id,
        });
        rec.state = .evolved;
        state.total_promoted += 1;
        if (origin == .cache) state.policy.cache_hits += 1;
        if (origin == .transfer) state.total_transfers += 1;
        if (origin == .breed) state.total_breeds += 1;
        if (origin == .forage) state.total_forage_wins += 1;

        const regime = pol.regimeFor(rec.key, bench_rows);
        state.hall.record(regime, genome, rec.gain_pct, rec.id);
        for (state.shapes[0..state.shape_count]) |*sib| {
            if (sib.id != rec.id and sib.stage >= 3 and pol.regimeFor(sib.key, sib.last_rows) == regime and !sib.visited.contains(genome)) {
                sib.stage = 2;
                sib.cand_cursor = 999;
                sib.transfer_cursor = 0;
            }
        }
        const kind: st.EventKind = switch (origin) {
            .cache => .cached,
            .transfer => .transfer,
            .breed => .breed,
            .forage => .forage,
            else => .promoted,
        };
        const msg = std.fmt.bufPrint(mbuf, "{s} {s} (Gen {d}): {s} ({d:.1} -> {d:.1} us, +{d:.1}%, {s})", .{
            origin.verb(),
            rec.role(),
            rec.generation,
            dna,
            out.baseline_us,
            out.candidate_us,
            out.gain_pct,
            if (rec.bit_exact) "0-ULP" else "SK-gated",
        }) catch "Hot-swapped kernel";
        state.setActivityLocked(msg);
        rec.tx_id = state.ledger.append(gpa, state.io, .{
            .ts_ms = st.nowMs(state.io),
            .action = .promote,
            .target_kind = .matmul,
            .target_id = rec.id,
            .target_name = rec.role(),
            .origin = @tagName(origin),
            .dna = dna,
            .code_sha256 = rec.code_sha256,
            .compile_ms = out.compile_ms,
            .baseline_us = out.baseline_us,
            .candidate_us = out.candidate_us,
            .gain_pct = out.gain_pct,
            .bit_exact = rec.bit_exact,
            .tgem_bytes = out.cand_tgem_bytes,
            .occ = out.cand_max_threads,
            .note = msg,
        });
        state.pushEventDonorLocked(kind, rec.id, donor_id, lbl, dna, out.compile_ms, out.baseline_us, out.candidate_us, out.gain_pct, rec.bit_exact, msg);
        state.saveCacheLocked();
    } else {
        state.total_rejected += 1;
        rec.state = if (rec.stage >= 4) .proven else if (rec.promotions > 0) .evolved else if (rec.stage >= 3) .optimal else .discovered;
        const msg = if (!out.passed_exact)
            std.fmt.bufPrint(mbuf, "Rejected {s} ({s}): exactness gate failed (max err {d:.4})", .{ rec.role(), dna, out.max_abs_err }) catch "Rejected exactness"
        else
            std.fmt.bufPrint(mbuf, "Kept incumbent for {s}: {s} measured {d:.1} vs {d:.1} us", .{ rec.role(), dna, out.candidate_us, out.baseline_us }) catch "Kept incumbent";
        state.pushEventDonorLocked(.rejected, rec.id, donor_id, lbl, dna, out.compile_ms, out.baseline_us, out.candidate_us, out.gain_pct, out.bit_exact, msg);
    }
}

fn pickBestFastShape(state: *const st.State) ?usize {
    var best_idx: ?usize = null;
    var best_score: f64 = -1;
    for (state.shapes[0..state.shape_count], 0..) |*s, i| {
        if (s.stage >= 3) continue;
        const bonus: f64 = if (s.stage == 0) 1000.0 else if (s.stage == 1) 10.0 else 1.0;
        const score = s.heat() * bonus;
        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }
    return best_idx;
}

fn pickBestForageShape(state: *const st.State) ?usize {
    var best_idx: ?usize = null;
    var best_score: f64 = -1;
    for (state.shapes[0..state.shape_count], 0..) |*s, i| {
        if (s.stage != 3) continue;
        const sp = @as(f64, @floatFromInt(@max(s.space_size, 1)));
        const ex = @as(f64, @floatFromInt(s.visited.count));
        const ratio = @min(1.0, ex / sp);
        const score = s.heat() / (1.0 + ratio * 6.0);
        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }
    return best_idx;
}

fn updateIdleActivityLocked(state: *st.State, all_proven: bool) void {
    var ev_n: u32 = 0;
    for (state.shapes[0..state.shape_count]) |s| if (s.promotions > 0) {
        ev_n += 1;
    };
    var abuf: [140]u8 = undefined;
    const msg = if (all_proven)
        std.fmt.bufPrint(&abuf, "Proven optimal (Gen {d}): {d}/{d} pathways exhausted reachable DNA", .{ state.max_generation, ev_n, state.shape_count }) catch "Proven optimal"
    else
        std.fmt.bufPrint(&abuf, "Converged (Gen {d}): {d}/{d} pathways myelinated (Continuous paused)", .{ state.max_generation, ev_n, state.shape_count }) catch "Converged";
    state.setActivityLocked(msg);
}
