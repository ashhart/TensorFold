//! Day-0 autotuner engine-thread verification, background compilation, and lifecycle reset helpers.
const std = @import("std");
const mtl = @import("metal");
const bench = @import("bench.zig");
const st = @import("state.zig");
const pol = @import("policy.zig");
const sb = @import("sandbox.zig");
const open = @import("open_kernels.zig");
const day0_cg = @import("day0_codegen.zig");
const day0_tuner_mod = @import("day0_tuner.zig");

pub fn logCachedOnInit(f: anytype, chip_name: []const u8) void {
    const day0_cached = f.day0_tuner.cacheCount(f.io);
    if (day0_cached == 0) return;
    var dbuf: [160]u8 = undefined;
    const dmsg = std.fmt.bufPrint(&dbuf, "Loaded {d} cached Day-0 hardware schedules for {s}", .{ day0_cached, chip_name }) catch "Loaded Day-0 hardware cache";
    f.state.pushEventLocked(.cached, 0, "day0_cache", "WARM", 0, 0, 0, 0, true, dmsg);
    std.log.info("myelin day0: {s}", .{dmsg});
}

pub fn applyRollbackOnEngineThread(f: anytype, shape_id: u32, residency: ?mtl.ResidencySet.Follow) void {
    const idx = shape_id - 1;
    f.state.mutex.lockUncancelable(f.io);
    defer f.state.mutex.unlock(f.io);
    if (f.slotByShapeIdx(idx)) |sl| {
        sl.journal.clear(f.gpa, residency);
        if (sl.evolved) |*p| {
            if (residency) |r| mtl.resident.fields.apply(p, r, false);
            p.deinit();
            sl.evolved = null;
        }
        sl.widen = .{ .peak_rows = .init(sl.widen.peak_rows.load(.monotonic)) };
        sl.witness_calls.store(0, .monotonic);
    }
    if (idx < f.state.shape_count) {
        const s = &f.state.shapes[idx];
        if (s.active_source) |src| f.gpa.free(src);
        s.active_source = null;
        s.code_sha256 = @splat('0');
        s.custom = false;
        s.custom_label_len = 0;
        s.witness_calls = 0;
        s.checked_rows = 0;
        s.served_blocks = 0;
        s.journal_depth = 0;
        s.tx_id = 0;
        s.active_genome = s.baseline_genome;
        s.active_us = s.baseline_us;
        s.active_max_threads = s.base_max_threads;
        s.active_tgem_bytes = s.base_tgem_bytes;
        s.gain_pct = 0;
        s.promotions = 0;
        s.lineage_len = 0;
        s.stage = 4;
        s.state = .optimal;
        var mbuf: [160]u8 = undefined;
        const msg = std.fmt.bufPrint(&mbuf, "Surgically reverted {s} (#{d}) to static baseline kernel", .{ s.role(), s.id }) catch "Reverted pathway";
        f.state.setActivityLocked(msg);
        f.state.pushEventLocked(.reset, s.id, s.role(), "BASELINE", 0, s.baseline_us, s.baseline_us, 0, true, msg);
        f.state.saveCacheLocked();
    }
}

pub fn applyResetOnEngineThread(f: anytype, residency: ?mtl.ResidencySet.Follow) void {
    f.bg_mutex.lockUncancelable(f.io);
    _ = f.reset_epoch.fetchAdd(1, .acq_rel);
    if (f.ready_slot) |*rc| rc.compiled.deinit(f.gpa);
    f.ready_slot = null;
    if (f.ready_day0) |*rd| rd.deinit(f.gpa);
    f.ready_day0 = null;
    f.bg_mutex.unlock(f.io);
    f.tx.resetOpenTargets(f.gpa, f.io);
    f.tuner.reset();
    const clear_disk = f.reset_clear_disk.swap(false, .acq_rel);
    f.day0_tuner.reset(f.io, clear_disk);
    f.state.mutex.lockUncancelable(f.io);
    for (f.slots[0..f.slot_count]) |*sl| {
        sl.journal.clear(f.gpa, residency);
        if (sl.evolved) |*p| {
            if (residency) |r| mtl.resident.fields.apply(p, r, false);
            p.deinit();
            sl.evolved = null;
        }
        sl.widen = .{ .peak_rows = .init(sl.widen.peak_rows.load(.monotonic)) };
        sl.witness_calls.store(0, .monotonic);
    }
    if (clear_disk) f.cached_count = 0;
    @memset(&f.cached_tried, false);
    f.state.resetLocked(clear_disk);
    f.state.mutex.unlock(f.io);
    f.bg_mutex.lockUncancelable(f.io);
    _ = f.reset_epoch.fetchAdd(1, .acq_rel);
    if (f.ready_slot) |*rc| rc.compiled.deinit(f.gpa);
    f.ready_slot = null;
    if (f.ready_day0) |*rd| rd.deinit(f.gpa);
    f.ready_day0 = null;
    f.bg_mutex.unlock(f.io);
    f.signalBg();
}

fn putBackReadyDay0(f: anytype, ready: day0_tuner_mod.ReadyDay0Candidate) void {
    var r = ready;
    f.bg_mutex.lockUncancelable(f.io);
    if (f.ready_day0 == null and r.reset_epoch == f.reset_epoch.load(.acquire)) {
        f.ready_day0 = r;
    } else {
        r.deinit(f.gpa);
    }
    f.bg_mutex.unlock(f.io);
}

fn formatDay0Label(key: open.OpenKey, buf: []u8) []const u8 {
    const ck = day0_tuner_mod.canonicalKey(key);
    return if (ck.bits > 0)
        std.fmt.bufPrint(buf, "{s} {d}x{d} q{d}g{d}", .{ ck.kind.name(), ck.n, ck.k, ck.bits, ck.group }) catch ck.kind.name()
    else if (ck.n > 1)
        std.fmt.bufPrint(buf, "{s} {d}x{d}", .{ ck.kind.name(), ck.n, ck.k }) catch ck.kind.name()
    else
        std.fmt.bufPrint(buf, "{s} {d}", .{ ck.kind.name(), ck.k }) catch ck.kind.name();
}

pub fn stepOnEngineThread(f: anytype, yield_hook: ?bench.YieldHook) bool {
    const ready_val = blk: {
        f.bg_mutex.lockUncancelable(f.io);
        defer f.bg_mutex.unlock(f.io);
        const r = f.ready_day0;
        f.ready_day0 = null;
        break :blk r;
    } orelse return false;
    var ready = ready_val;

    if (ready.reset_epoch != f.reset_epoch.load(.acquire)) {
        ready.deinit(f.gpa);
        f.signalBg();
        return true;
    }
    if (bench.YieldHook.shouldYield(yield_hook)) {
        putBackReadyDay0(f, ready);
        return false;
    }

    const TargetSnap = struct {
        baseline: mtl.Pipeline,
        incumbent: mtl.Pipeline,
        incumbent_launch: open.LaunchSpec,
        had_active: bool,
    };
    const snap_opt: ?TargetSnap = blk: {
        f.tx.open_mutex.lockUncancelable(f.io);
        defer f.tx.open_mutex.unlock(f.io);
        if (ready.target_idx >= f.tx.open_count) break :blk null;
        const ot = &f.tx.open_targets[ready.target_idx];
        if (ot.id != ready.target_id or !std.meta.eql(ot.key, ready.key) or !ot.has_baseline or ot.custom) break :blk null;
        break :blk .{
            .baseline = ot.baseline_pipe,
            .incumbent = ot.active_pipe orelse ot.baseline_pipe,
            .incumbent_launch = ot.active_launch,
            .had_active = ot.active_pipe != null,
        };
    };
    const snap = snap_opt orelse {
        ready.deinit(f.gpa);
        f.signalBg();
        return true;
    };

    var dbuf: [48]u8 = undefined;
    var lbuf: [64]u8 = undefined;
    var abuf: [140]u8 = undefined;
    const dna = ready.genome.formatDna(ready.key.kind, &dbuf);
    const lbl = formatDay0Label(ready.key, &lbuf);
    f.state.setActivity(std.fmt.bufPrint(&abuf, "Verifying 0-ULP & A-B-B-A on {s} ({s})...", .{ lbl, dna }) catch "Verifying Day-0 candidate...");

    const outcome = open.verifyAndBenchOpen(
        f.device,
        f.queue,
        ready.key,
        snap.baseline,
        snap.incumbent,
        snap.incumbent_launch,
        ready.compiled.pipe,
        ready.compiled.launch,
    ) catch {
        ready.deinit(f.gpa);
        f.force_step.store(false, .release);
        f.signalBg();
        return true;
    };

    if (ready.reset_epoch != f.reset_epoch.load(.acquire) or f.reset_pending.load(.acquire)) {
        ready.deinit(f.gpa);
        f.signalBg();
        return true;
    }
    const min_gain: f64 = if (ready.origin == .cache and !snap.had_active) 0.0 else 0.5;
    const promoted = outcome.passed_exact and outcome.gain_pct >= min_gain;

    var mbuf: [160]u8 = undefined;
    var installed = false;
    var total_gain_pct: f64 = outcome.gain_pct;
    var base_ref_us: f64 = outcome.baseline_us;

    f.tx.open_mutex.lockUncancelable(f.io);
    if (ready.target_idx < f.tx.open_count) {
        const ot = &f.tx.open_targets[ready.target_idx];
        if (ot.id == ready.target_id and std.meta.eql(ot.key, ready.key) and !ot.custom) {
            if (ot.baseline_us == 0 and outcome.baseline_us > 0) {
                ot.baseline_us = outcome.baseline_us;
                if (ot.active_us == 0) ot.active_us = outcome.baseline_us;
            }
            if (promoted) {
                ot.pushJournal(f.gpa, .{
                    .pipe = ot.active_pipe,
                    .source = ot.active_source,
                    .launch = ot.active_launch,
                    .verified_rows = ot.active_verified_rows,
                    .code_sha256 = ot.active_sha256,
                    .tx_id = ot.tx_id,
                    .us = ot.active_us,
                    .gain_pct = ot.gain_pct,
                    .tgem = ot.active_tgem,
                    .occ = ot.active_occ,
                    .custom = ot.custom,
                    .label_buf = ot.label_buf,
                    .label_len = ot.label_len,
                });
                ot.active_pipe = ready.compiled.pipe;
                ot.active_launch = ready.compiled.launch;
                ot.active_verified_rows = outcome.verified_rows;
                ot.active_source = ready.compiled.source_owned;
                ot.active_sha256 = ready.compiled.code_sha256;
                ot.witness_calls.store(0, .monotonic);
                ot.active_us = outcome.candidate_us;
                base_ref_us = if (ot.baseline_us > 0) ot.baseline_us else outcome.baseline_us;
                const raw_total_gain = if (base_ref_us > 0) (base_ref_us - outcome.candidate_us) / base_ref_us * 100.0 else outcome.gain_pct;
                total_gain_pct = @max(raw_total_gain, outcome.gain_pct);
                if (ot.baseline_us > 0 and outcome.candidate_us > ot.baseline_us) {
                    base_ref_us = outcome.baseline_us;
                    ot.baseline_us = outcome.baseline_us;
                }
                ot.gain_pct = total_gain_pct;
                ot.active_tgem = outcome.cand_tgem;
                ot.active_occ = outcome.cand_occ;
                ot.bit_exact = true;
                ot.custom = false;
                pol.copyTrunc(&ot.label_buf, &ot.label_len, dna);
                installed = true;
            }
        }
    }
    f.state.mutex.lockUncancelable(f.io);
    f.state.clearLiveTargetLocked();
    f.state.total_exact_checks += 1;
    if (outcome.passed_exact) f.state.total_exact_passes += 1;
    if (installed) {
        f.state.total_promoted += 1;
        if (ready.origin == .cache) f.state.policy.cache_hits += 1;
        if (ready.origin == .transfer) f.state.total_transfers += 1;
        if (ready.origin == .mutate) f.state.total_forage_wins += 1;
        const msg = std.fmt.bufPrint(&mbuf, "{s} {s}: {s} ({d:.1} -> {d:.1} us, +{d:.1}%, 0-ULP)", .{
            ready.origin.verb(), lbl, dna, outcome.baseline_us, outcome.candidate_us, outcome.gain_pct,
        }) catch "Promoted Day-0 kernel";
        const tx_id = f.state.ledger.append(f.gpa, f.io, .{
            .ts_ms = st.nowMs(f.io),
            .action = .promote,
            .target_kind = .open,
            .target_id = ready.target_id,
            .target_name = ready.key.kind.name(),
            .origin = @tagName(ready.origin),
            .dna = dna,
            .code_sha256 = ready.compiled.code_sha256,
            .compile_ms = ready.compiled.compile_ms,
            .baseline_us = outcome.baseline_us,
            .candidate_us = outcome.candidate_us,
            .gain_pct = outcome.gain_pct,
            .bit_exact = true,
            .tgem_bytes = outcome.cand_tgem,
            .occ = outcome.cand_occ,
            .note = msg,
        });
        if (ready.target_idx < f.tx.open_count) f.tx.open_targets[ready.target_idx].tx_id = tx_id;
        const ev_kind: st.EventKind = switch (ready.origin) {
            .cache => .cached,
            .transfer => .transfer,
            .mutate => .forage,
            .sweep => .promoted,
        };
        f.state.setActivityLocked(msg);
        f.state.pushEventLocked(ev_kind, 0, lbl, dna, ready.compiled.compile_ms, outcome.baseline_us, outcome.candidate_us, outcome.gain_pct, true, msg);
        std.log.info("myelin day0: {s}", .{msg});
    } else {
        f.state.total_rejected += 1;
        const msg = if (!outcome.passed_exact)
            std.fmt.bufPrint(&mbuf, "Rejected Day-0 {s} ({s}): 0-ULP gate failed (max err {d:.4})", .{ lbl, dna, outcome.max_abs_err }) catch "Rejected Day-0 exactness"
        else
            std.fmt.bufPrint(&mbuf, "Kept incumbent for Day-0 {s}: {s} measured {d:.1} vs {d:.1} us", .{ lbl, dna, outcome.candidate_us, outcome.baseline_us }) catch "Kept Day-0 incumbent";
        f.state.pushEventLocked(.rejected, 0, lbl, dna, ready.compiled.compile_ms, outcome.baseline_us, outcome.candidate_us, outcome.gain_pct, outcome.bit_exact, msg);
    }
    f.state.mutex.unlock(f.io);
    f.tx.open_mutex.unlock(f.io);

    if (installed) {
        f.day0_tuner.recordPromotion(f.gpa, f.io, ready.target_idx, ready.key, ready.genome, base_ref_us, outcome.candidate_us, total_gain_pct, true);
    } else {
        ready.deinit(f.gpa);
    }
    f.force_step.store(false, .release);
    f.signalBg();
    return true;
}

pub fn pickNextJob(f: anytype) ?day0_tuner_mod.NextDay0Job {
    if (f.tx.hasPending(f.io)) return null;
    const epoch = f.reset_epoch.load(.acquire);
    var snaps: [open.max_open_kernels]day0_tuner_mod.TargetSnapshot = undefined;
    var snap_len: usize = 0;
    f.tx.open_mutex.lockUncancelable(f.io);
    for (f.tx.open_targets[0..f.tx.open_count], 0..) |*ot, idx| {
        snaps[snap_len] = .{
            .idx = idx,
            .id = ot.id,
            .key = ot.key,
            .calls = ot.calls.load(.monotonic),
            .has_baseline = ot.has_baseline,
            .evolved = ot.active_pipe != null,
            .custom = ot.custom,
        };
        snap_len += 1;
    }
    f.tx.open_mutex.unlock(f.io);
    if (snap_len == 0) return null;
    const now_ns: i64 = @intCast(std.Io.Clock.awake.now(f.io).toNanoseconds());
    var job = f.day0_tuner.pickNextJob(
        f.io,
        snaps[0..snap_len],
        f.has_tensor_units,
        f.state.continuous.load(.acquire),
        f.state.paused.load(.acquire),
        f.state.currentMode() == .baseline,
        f.force_step.load(.acquire),
        now_ns,
        f.last_infer_ns.load(.acquire),
    ) orelse return null;
    job.reset_epoch = epoch;
    return job;
}

pub fn compileJob(f: anytype, job: day0_tuner_mod.NextDay0Job) void {
    var dbuf: [48]u8 = undefined;
    var lbuf: [64]u8 = undefined;
    var abuf: [140]u8 = undefined;
    const dna = job.genome.formatDna(job.key.kind, &dbuf);
    const lbl = formatDay0Label(job.key, &lbuf);
    const live_origin: pol.JobOrigin = switch (job.origin) {
        .cache => .cache,
        .transfer => .transfer,
        .sweep => .stage1,
        .mutate => .forage,
    };
    f.state.setLiveTarget(0, dna, live_origin);
    f.state.setActivity(std.fmt.bufPrint(&abuf, "{s} {s} for {s}...", .{ job.origin.compilePrefix(), dna, lbl }) catch "Synthesizing Day-0 Metal...");

    const src = day0_cg.emit(f.gpa, job.key, job.genome, f.has_tensor_units) catch {
        f.state.mutex.lockUncancelable(f.io);
        f.state.clearLiveTargetLocked();
        f.state.mutex.unlock(f.io);
        return;
    };
    defer f.gpa.free(src);

    var err_buf: [sb.compiler_log_cap]u8 = @splat(0);
    var err_len: usize = 0;
    var compile_ms: f64 = 0;
    const compiled = open.compileOpenKernel(f.gpa, f.io, f.device, job.key.kind, src, &err_buf, &err_len, &compile_ms) catch {
        const log_txt = if (err_len > 0) err_buf[0..err_len] else "Metal compiler rejected Day-0 candidate";
        std.log.warn("myelin day0: compile failed for {s} ({s}): {s}", .{ lbl, dna, log_txt });
        f.state.mutex.lockUncancelable(f.io);
        f.state.clearLiveTargetLocked();
        f.state.mutex.unlock(f.io);
        return;
    };

    if (job.reset_epoch != f.reset_epoch.load(.acquire)) {
        var tmp: day0_tuner_mod.ReadyDay0Candidate = .{
            .target_idx = job.target_idx,
            .target_id = job.target_id,
            .key = job.key,
            .genome = job.genome,
            .origin = job.origin,
            .reset_epoch = job.reset_epoch,
            .compiled = compiled,
        };
        tmp.deinit(f.gpa);
        return;
    }

    var mbuf: [160]u8 = undefined;
    f.state.mutex.lockUncancelable(f.io);
    if (job.reset_epoch == f.reset_epoch.load(.acquire)) {
        f.state.total_compiled += 1;
        const msg = std.fmt.bufPrint(&mbuf, "Compiled Day-0 {s} ({s}) in {d:.1} ms ({s})", .{ lbl, dna, compiled.compile_ms, @tagName(job.origin) }) catch "Compiled Day-0 candidate";
        f.state.pushEventLocked(.compiled, 0, lbl, dna, compiled.compile_ms, 0, 0, 0, true, msg);
    }
    f.state.mutex.unlock(f.io);

    f.bg_mutex.lockUncancelable(f.io);
    if (f.stopping.load(.acquire) or f.ready_day0 != null or job.reset_epoch != f.reset_epoch.load(.acquire)) {
        f.bg_mutex.unlock(f.io);
        var tmp: day0_tuner_mod.ReadyDay0Candidate = .{
            .target_idx = job.target_idx,
            .target_id = job.target_id,
            .key = job.key,
            .genome = job.genome,
            .origin = job.origin,
            .reset_epoch = job.reset_epoch,
            .compiled = compiled,
        };
        tmp.deinit(f.gpa);
    } else {
        f.ready_day0 = .{
            .target_idx = job.target_idx,
            .target_id = job.target_id,
            .key = job.key,
            .genome = job.genome,
            .origin = job.origin,
            .reset_epoch = job.reset_epoch,
            .compiled = compiled,
        };
        f.bg_mutex.unlock(f.io);
        f.notifyEngine();
    }
}
