//! Background Myelin runtime: off-thread Metal compiler, crossover/transfer learner, and live hot-swapper.
const std = @import("std");
const mtl = @import("metal");
const lane = @import("../lane_projection.zig");
const fg = @import("genome.zig");
const bench = @import("bench.zig");
const st = @import("state.zig");
const pol = @import("policy.zig");
const exp = @import("explore.zig");
const sched = @import("scheduler.zig");
const js = @import("json.zig");
const sb = @import("sandbox.zig");
const open = @import("open_kernels.zig");
const day0_tuner_mod = @import("day0_tuner.zig");
const rt_day0 = @import("runtime_day0.zig");
const tx_mod = @import("tx.zig");
const bg = @import("block_graph.zig");
const hive_mod = @import("hive.zig");
const widen = @import("widen.zig");
const Allocator = std.mem.Allocator;

pub const WakeFn = struct {
    ctx: *anyopaque,
    call: *const fn (*anyopaque) void,
};

/// Exact only: the search never changes split-K, which reorders a projection's sums (genome.bitExact).
const allow_sk = false;

pub const Options = struct {
    chip_name: []const u8,
    model_name: []const u8,
    model_dir: []const u8 = "",
    cache_path: ?[]u8 = null,
    wake_engine: ?WakeFn = null,
};

const JobOrigin = pol.JobOrigin;

pub const EngineSlot = struct {
    key: fg.ShapeKey = .{ .n = 0, .k = 0 },
    shape_idx: usize = 0,
    baseline: lane.Projection = undefined,
    has_baseline: bool = false,
    evolved: ?lane.Projection = null,
    journal: sb.JournalStack = .{},
    witness_calls: std.atomic.Value(u64) = .init(0),
    local_calls: u64 = 0,
    synced_calls: u64 = 0,
    last_rows: u32 = 1,
    widen: widen.Slot = .{},
};

pub const ReadyCandidate = struct {
    shape_idx: usize,
    key: fg.ShapeKey,
    genome: fg.Genome,
    origin: JobOrigin,
    donor_id: u32 = 0,
    reset_epoch: u64 = 0,
    compiled: bench.Compiled,
};

pub const Myelin = struct {
    gpa: Allocator,
    io: std.Io,
    device: mtl.Device,
    queue: mtl.Queue,
    state: st.State,
    wake_engine: ?WakeFn = null,
    slots: [st.max_shapes]EngineSlot = @splat(.{}),
    slot_count: usize = 0,
    weights: pol.WeightPools = .{},
    scratch: pol.Scratch = .{},
    tuner: pol.CommitTuner = .{},
    decode_round_ticks: u64 = 0,
    round_start_ns: i96 = 0,
    last_infer_ns: std.atomic.Value(i64) = .init(0),
    last_forage_ns: i64 = 0,
    cached_entries: [st.cache_capacity]fg.CacheEntry = undefined,
    cached_count: usize = 0,
    cached_tried: [st.cache_capacity]bool = @splat(false),
    bg_mutex: std.Io.Mutex = .init,
    bg_wake: std.Io.Condition = .init,
    bg_thread: ?std.Thread = null,
    ready_slot: ?ReadyCandidate = null,
    ready_day0: ?day0_tuner_mod.ReadyDay0Candidate = null,
    has_tensor_units: bool = false,
    day0_tuner: day0_tuner_mod.Day0Tuner = .{},
    stopping: std.atomic.Value(bool) = .init(false),
    force_step: std.atomic.Value(bool) = .init(false),
    reset_pending: std.atomic.Value(bool) = .init(false),
    reset_clear_disk: std.atomic.Value(bool) = .init(false),
    reset_epoch: std.atomic.Value(u64) = .init(0),
    rollback_shape_id: std.atomic.Value(u32) = .init(0),
    tx: tx_mod.TxBridge = .{},

    pub fn init(gpa: Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, opts: Options) !*Myelin {
        const f = try gpa.create(Myelin);
        errdefer gpa.destroy(f);
        const tensor_units = if (comptime @hasDecl(mtl.Device, "tensorUnits")) device.tensorUnits() else false;
        f.* = .{
            .gpa = gpa,
            .io = io,
            .device = device,
            .queue = queue,
            .state = st.State.init(gpa, io, opts.chip_name, opts.model_name, allow_sk, opts.cache_path),
            .wake_engine = opts.wake_engine,
            .has_tensor_units = tensor_units,
            .day0_tuner = day0_tuner_mod.Day0Tuner.init(gpa, io, opts.cache_path, opts.chip_name, opts.model_dir),
        };
        rt_day0.logCachedOnInit(f, opts.chip_name);
        if (opts.model_dir.len > 0) {
            f.state.block_graph = bg.buildFromCheckpoint(gpa, io, opts.model_dir) catch .{};
        }
        var cached_pol: ?fg.PolicyCache = null;
        f.cached_count = f.state.loadCache(&f.cached_entries, &cached_pol);
        if (cached_pol) |p| {
            f.tuner.active_every = p.commit_every;
            f.tuner.done = true;
            f.state.policy.commit_every = p.commit_every;
            f.state.policy.commit_gain_pct = p.gain_pct;
            f.state.policy.commit_tested = pol.commit_candidates.len;
            var mbuf: [160]u8 = undefined;
            const msg = std.fmt.bufPrint(&mbuf, "Restored cached commit_every={d} (+{d:.1}% decode wall)", .{ p.commit_every, p.gain_pct }) catch "Restored cached policy";
            f.state.pushEventLocked(.cached, 0, "policy", "CACHED", 0, 0, 0, p.gain_pct, true, msg);
        }
        return f;
    }

    pub fn start(f: *Myelin) !void {
        if (f.bg_thread != null) return;
        f.bg_thread = try std.Thread.spawn(.{ .stack_size = 8 << 20 }, bgMain, .{f});
    }

    pub fn deinit(f: *Myelin, residency: ?mtl.ResidencySet.Follow) void {
        f.stopping.store(true, .release);
        f.signalBg();
        if (f.bg_thread) |t| t.join();
        f.bg_thread = null;
        if (f.ready_slot) |*rc| rc.compiled.deinit(f.gpa);
        f.ready_slot = null;
        if (f.ready_day0) |*rd| rd.deinit(f.gpa);
        f.ready_day0 = null;
        f.day0_tuner.deinit(f.gpa);
        for (f.slots[0..f.slot_count]) |*sl| {
            sl.journal.clear(f.gpa, residency);
            if (sl.evolved) |*p| {
                if (residency) |r| mtl.resident.fields.apply(p, r, false);
                p.deinit();
                sl.evolved = null;
            }
        }
        f.tx.deinit(f.gpa);
        f.scratch.deinit();
        f.state.deinit();
        f.gpa.destroy(f);
    }

    pub fn registerWeight(f: *Myelin, n: u32, k: u32, bits: u8, group: u16, w: lane.Ref, sb_ref: lane.Ref) void {
        f.weights.register(n, k, bits, group, w, sb_ref);
    }

    /// Records a weight read on the engine thread and returns the active (myelinated or baseline) projection.
    pub fn observeAndDispatch(f: *Myelin, key: fg.ShapeKey, rows: u32, long_prompt: bool, wt: bench.WeightSet, baseline: *const lane.Projection) *const lane.Projection {
        const sl = f.findOrRegisterSlot(key, rows, long_prompt, wt, baseline) orelse return baseline;
        return widen.serve(sl, rows, baseline, f.state.currentMode() == .baseline);
    }

    pub fn observeAndDispatchOpen(f: *Myelin, kind: open.OpenKind, k: u32, n: u32, xs: bool, src: []const u8, baseline: mtl.Pipeline, rows: u32) open.OpenDispatch {
        return tx_mod.observeAndDispatchOpen(f, kind, k, n, xs, src, baseline, rows);
    }

    pub fn observeAndDispatchDay0(f: *Myelin, kind: open.OpenKind, k: u32, n: u32, bits: u8, group: u16, src: []const u8, baseline: mtl.Pipeline, rows: u32) open.OpenDispatch {
        return tx_mod.observeAndDispatchDay0(f, kind, k, n, bits, group, src, baseline, rows);
    }

    pub fn renderStatusJson(f: *Myelin, a: Allocator) ![]u8 {
        tx_mod.flushWitnessCounts(f);
        f.tx.open_mutex.lockUncancelable(f.io);
        defer f.tx.open_mutex.unlock(f.io);
        return js.renderStatusJsonWithOpen(&f.state, f.tx.open_targets[0..f.tx.open_count], a);
    }

    pub fn installCustom(f: *Myelin, spec: sb.CustomSpec, a: Allocator) ![]u8 {
        return tx_mod.installCustom(f, spec, a);
    }

    pub fn uninstallTarget(f: *Myelin, shape_id: u32, open_id: u32, a: Allocator) ![]u8 {
        return tx_mod.uninstallTarget(f, shape_id, open_id, a);
    }

    pub fn checkTarget(f: *Myelin, shape_id: u32, open_id: u32, a: Allocator) ![]u8 {
        return tx_mod.checkTarget(f, shape_id, open_id, a);
    }

    pub fn sourceOpenJson(f: *Myelin, a: Allocator, open_id: u32) !?[]u8 {
        return tx_mod.sourceOpenJson(f, a, open_id);
    }

    pub fn receiptsJson(f: *Myelin, a: Allocator) ![]u8 {
        f.state.mutex.lockUncancelable(f.io);
        defer f.state.mutex.unlock(f.io);
        return f.state.ledger.renderJson(a);
    }

    pub fn requestProfile(f: *Myelin) void {
        f.state.profile_requested.store(true, .release);
    }

    pub fn graphJson(f: *Myelin, a: Allocator) ![]u8 {
        return hive_mod.graphJson(f, a);
    }
    pub fn inspectGraphDirJson(f: *Myelin, a: Allocator, dir: []const u8) ![]u8 {
        return hive_mod.inspectGraphDirJson(f, a, dir);
    }
    pub fn runFusionJson(f: *Myelin, a: Allocator, pass_name: []const u8, width: u32) ![]u8 {
        return hive_mod.runFusionJson(f, a, pass_name, width);
    }
    pub fn exportPckgJson(f: *Myelin, a: Allocator, shape_id: u32, open_id: u32) !?[]u8 {
        return hive_mod.exportPckgJson(f, a, shape_id, open_id);
    }

    pub fn commitEvery(f: *const Myelin) u32 {
        if (f.state.currentMode() == .baseline) return 4;
        return f.tuner.current();
    }

    pub fn beginRound(f: *Myelin) u32 {
        const now = std.Io.Clock.awake.now(f.io).toNanoseconds();
        f.round_start_ns = now;
        f.last_infer_ns.store(@intCast(now), .release);
        return f.commitEvery();
    }

    pub fn endRound(f: *Myelin, rows: u32, is_prompt: bool, gpu_s: f64) void {
        _ = gpu_s;
        const now = std.Io.Clock.awake.now(f.io).toNanoseconds();
        f.last_infer_ns.store(@intCast(now), .release);
        const wall_ns: i64 = @intCast(@max(0, now - f.round_start_ns));
        if (wall_ns <= 0 or rows == 0) return;
        const tps = @as(f64, @floatFromInt(rows)) / (@as(f64, @floatFromInt(wall_ns)) / 1e9);
        if (is_prompt) return f.state.recordSpeed(0, tps);
        f.decode_round_ticks += 1;
        if (f.decode_round_ticks <= 2 or f.decode_round_ticks % 2 == 0) f.state.recordSpeed(tps, 0);
        if (rows == 1 and f.state.currentMode() == .myelin and !f.tuner.done) {
            var gain: f64 = 0;
            if (f.tuner.record(@floatFromInt(wall_ns), &gain)) {
                const chosen = f.tuner.active_every;
                f.state.mutex.lockUncancelable(f.io);
                f.state.policy.commit_every = chosen;
                f.state.policy.commit_gain_pct = gain;
                f.state.policy.commit_tested = pol.commit_candidates.len;
                var mbuf: [160]u8 = undefined;
                var dbuf: [48]u8 = undefined;
                const dna = std.fmt.bufPrint(&dbuf, "CB={d}", .{chosen}) catch "CB";
                const msg = if (chosen != 4)
                    std.fmt.bufPrint(&mbuf, "Auto-tuned command buffer cadence: commit_every 4 -> {d} (+{d:.1}% decode wall, 0-ULP)", .{ chosen, gain }) catch "Tuned commit_every"
                else
                    std.fmt.bufPrint(&mbuf, "Verified command buffer cadence: commit_every=4 optimal on this workload", .{}) catch "Verified commit_every";
                f.state.pushEventLocked(.policy, 0, "decode_policy", dna, 0, 0, 0, gain, true, msg);
                f.state.saveCacheLocked();
                f.state.mutex.unlock(f.io);
                std.log.info("myelin: {s}", .{msg});
            }
        }
    }

    pub fn hasEngineWork(f: *Myelin) bool {
        if (f.reset_pending.load(.acquire) or f.rollback_shape_id.load(.acquire) > 0 or f.tx.hasPending(f.io) or widen.due(f)) return true;
        f.bg_mutex.lockUncancelable(f.io);
        defer f.bg_mutex.unlock(f.io);
        return f.ready_slot != null or f.ready_day0 != null;
    }

    /// Runs one non-disruptive verify + hot-swap step on the engine thread; yields immediately to requests.
    pub fn stepEngineThread(f: *Myelin, yield_hook: ?bench.YieldHook, residency: ?mtl.ResidencySet.Follow) bool {
        if (f.reset_pending.swap(false, .acq_rel)) {
            rt_day0.applyResetOnEngineThread(f, residency);
            return true;
        }
        const rb = f.rollback_shape_id.swap(0, .acq_rel);
        if (rb > 0) {
            rt_day0.applyRollbackOnEngineThread(f, rb, residency);
            return true;
        }
        f.flushSlotCounts();
        if (tx_mod.stepTxOnEngineThread(f, residency)) return true;
        if (widen.step(f, yield_hook)) |stepped| return stepped;
        const ready = blk: {
            f.bg_mutex.lockUncancelable(f.io);
            defer f.bg_mutex.unlock(f.io);
            const r = f.ready_slot;
            f.ready_slot = null;
            break :blk r;
        } orelse return rt_day0.stepOnEngineThread(f, yield_hook);

        if (ready.reset_epoch != f.reset_epoch.load(.acquire)) return f.dropCompiled(ready.compiled);
        if (bench.YieldHook.shouldYield(yield_hook)) {
            f.putBackReady(ready);
            return false;
        }
        const sl = f.slotByShapeIdx(ready.shape_idx) orelse return f.dropCompiled(ready.compiled);
        const wts = f.weights.lookup(ready.key);
        if (!sl.has_baseline or wts.len == 0) return f.dropCompiled(ready.compiled);

        const rows = pol.computeRows(ready.key, sl.last_rows, sl.baseline.max_rows);
        const elem_bytes: usize = if (ready.key.output_f32) 4 else 2;
        const stride = f.scratch.ensure(f.device, ready.key.k, ready.key.n, elem_bytes, @max(rows.test_rows, rows.bench_rows)) catch return f.dropCompiled(ready.compiled);
        const xs_opt: ?lane.Sums = if (ready.key.external_sums) .{ .ref = .{ .buf = f.scratch.xs.?, .off = 0 }, .stride = stride } else null;
        f.setShapeState(ready.shape_idx, .benchmarking);
        var abuf: [140]u8 = undefined;
        var dbuf0: [48]u8 = undefined;
        f.state.setActivity(std.fmt.bufPrint(&abuf, "Verifying 0-ULP gate & A-B-B-A on {s} ({s}, r={d})...", .{ pol.inferRole(ready.key), ready.genome.formatDna(&dbuf0), rows.bench_rows }) catch "Verifying candidate...");

        const incumbent = widen.statusQuo(sl, rows, ready.compiled.projection.max_rows);
        const outcome = bench.verifyAndBench(f.queue, ready.key, sl.baseline, incumbent, ready.genome, ready.compiled.projection, ready.compiled.compile_ms, wts, f.scratch.x.?, xs_opt, f.scratch.y_ref.?, f.scratch.y_cand.?, rows.test_rows, rows.bench_rows, yield_hook) catch {
            f.setShapeState(ready.shape_idx, if (sl.evolved != null) .evolved else .discovered);
            return f.dropCompiled(ready.compiled);
        };
        if (outcome.yielded) {
            f.putBackReady(ready);
            f.setShapeState(ready.shape_idx, if (sl.evolved != null) .evolved else .discovered);
            return false;
        }

        if (ready.reset_epoch != f.reset_epoch.load(.acquire) or f.reset_pending.load(.acquire)) {
            return f.dropCompiled(ready.compiled);
        }
        const min_gain: f64 = if (ready.origin == .cache) 0.5 else if (sl.evolved != null or ready.key.phase == .prefill) 1.5 else 1.0;
        const promoted = outcome.passed_exact and outcome.gain_pct >= min_gain;
        var lbuf: [64]u8 = undefined;
        var dbuf: [48]u8 = undefined;
        var mbuf: [160]u8 = undefined;
        const lbl = ready.key.formatLabel(&lbuf);
        const dna = ready.genome.formatDna(&dbuf);

        if (promoted) {
            var proj = ready.compiled.projection;
            proj.max_rows = @min(proj.max_rows, outcome.served_rows); // main's kernel past the rows it was checked at
            if (residency) |r| mtl.resident.fields.apply(&proj, r, true);
            f.state.mutex.lockUncancelable(f.io);
            if (ready.reset_epoch != f.reset_epoch.load(.acquire)) {
                f.state.mutex.unlock(f.io);
                if (residency) |r| mtl.resident.fields.apply(&proj, r, false);
                return f.dropCompiled(ready.compiled);
            }
            tx_mod.pushMatmulJournalLocked(f, sl, ready.shape_idx, residency);
            widen.install(sl, proj, ready.compiled.projection.max_rows, widen.wonAt(rows.bench_rows, outcome.served_rows));
            sl.witness_calls.store(0, .monotonic);
            sched.recordOutcomeLocked(f.gpa, &f.state, ready.shape_idx, ready.key, ready.genome, ready.origin, ready.donor_id, ready.compiled.source, outcome, rows.bench_rows, @intCast(sl.journal.len), true, lbl, dna, &mbuf);
            f.state.mutex.unlock(f.io);
            std.log.info("myelin: hot-swapped {s} -> {s} ({d:.1} -> {d:.1} us, +{d:.1}%, {s})", .{ lbl, dna, outcome.baseline_us, outcome.candidate_us, outcome.gain_pct, if (outcome.bit_exact and ready.genome.bitExact(ready.key)) "0-ULP" else "SK-gated" });
        } else {
            var tmp = ready.compiled;
            tmp.deinit(f.gpa);
            sched.recordOutcome(f.gpa, &f.state, ready.shape_idx, ready.key, ready.genome, ready.origin, ready.donor_id, null, outcome, rows.bench_rows, @intCast(sl.journal.len), false, lbl, dna, &mbuf);
        }
        f.force_step.store(false, .release);
        f.signalBg();
        return true;
    }

    pub fn setMode(f: *Myelin, mode: st.Mode) void {
        f.state.setMode(mode);
        f.signalBg();
    }

    pub fn setContinuous(f: *Myelin, enabled: bool) void {
        f.state.setContinuous(enabled);
        f.signalBg();
    }

    pub fn triggerStep(f: *Myelin) void {
        f.force_step.store(true, .release);
        f.state.mutex.lockUncancelable(f.io);
        for (f.state.shapes[0..f.state.shape_count]) |*s| if (s.stage >= 3) {
            if (s.stage == 4 and s.visited.count < s.space_size) s.stage = 3;
            if (s.stage == 3) {
                s.cand_cursor = 0;
                s.transfer_cursor = 0;
            }
        };
        f.state.setActivityLocked("Running triggered multi-generation & forage pass...");
        f.state.mutex.unlock(f.io);
        f.day0_tuner.reopenForStep(f.io);
        f.signalBg();
        f.notifyEngine();
    }

    pub fn requestReset(f: *Myelin, clear_disk: bool) void {
        f.reset_clear_disk.store(clear_disk, .release);
        f.reset_pending.store(true, .release);
        f.notifyEngine();
    }

    pub fn requestRollback(f: *Myelin, shape_id: u32) void {
        if (shape_id == 0) return;
        f.rollback_shape_id.store(shape_id, .release);
        f.notifyEngine();
    }

    fn dropCompiled(f: *Myelin, compiled: bench.Compiled) bool {
        var tmp = compiled;
        tmp.deinit(f.gpa);
        f.signalBg();
        return true;
    }

    fn findOrRegisterSlot(f: *Myelin, key: fg.ShapeKey, rows: u32, long_prompt: bool, wt: bench.WeightSet, baseline: *const lane.Projection) ?*EngineSlot {
        for (f.slots[0..f.slot_count]) |*sl| {
            if (!std.meta.eql(sl.key, key)) continue;
            sl.local_calls += 1;
            sl.last_rows = if (key.phase == .prefill) @max(sl.last_rows, rows) else rows;
            if (sl.local_calls - sl.synced_calls >= 32) f.syncOneSlot(sl, sl.last_rows);
            return sl;
        }
        f.weights.register(key.n, key.k, key.bits, key.group, wt.w, wt.sb);
        f.state.mutex.lockUncancelable(f.io);
        var is_new = false;
        const idx = f.state.findOrAddLocked(key, rows, long_prompt, &is_new);
        const sl_opt: ?*EngineSlot = blk: {
            const shape_idx = idx orelse break :blk null;
            if (f.slot_count >= st.max_shapes) break :blk null;
            const s_idx = f.slot_count;
            f.slots[s_idx] = .{ .key = key, .shape_idx = shape_idx, .baseline = baseline.*, .has_baseline = true, .local_calls = 1, .synced_calls = 1, .last_rows = rows };
            f.slot_count = s_idx + 1;
            break :blk &f.slots[s_idx];
        };
        f.state.mutex.unlock(f.io);
        if (is_new) f.signalBg();
        return sl_opt;
    }

    fn syncOneSlot(f: *Myelin, sl: *EngineSlot, rows: u32) void {
        const delta = sl.local_calls - sl.synced_calls;
        if (delta == 0) return;
        sl.synced_calls = sl.local_calls;
        f.state.mutex.lockUncancelable(f.io);
        var reopened = false;
        if (sl.shape_idx < f.state.shape_count) {
            const s = &f.state.shapes[sl.shape_idx];
            const prev_m1 = s.last_rows <= 1;
            s.calls += delta;
            s.total_rows += delta * rows;
            s.last_rows = rows;
            widen.publishLocked(s, sl);
            s.space_size = exp.countReachable(s.key, rows, allow_sk);
            const regime_flip = s.key.phase == .decode and (prev_m1 != (rows <= 1));
            if (s.stage >= 3 and (regime_flip or (s.bench_rows > 0 and pol.computeRows(s.key, rows, sl.baseline.max_rows).bench_rows >= s.bench_rows * 3))) {
                s.stage = 1;
                s.cand_cursor = 0;
                s.transfer_cursor = 0;
                s.state = .discovered;
                reopened = true;
            }
        }
        f.state.mutex.unlock(f.io);
        if (reopened) f.signalBg();
    }

    fn flushSlotCounts(f: *Myelin) void {
        for (f.slots[0..f.slot_count]) |*sl| if (sl.local_calls > sl.synced_calls) f.syncOneSlot(sl, sl.last_rows);
    }

    pub fn slotByShapeIdx(f: *Myelin, shape_idx: usize) ?*EngineSlot {
        for (f.slots[0..f.slot_count]) |*sl| if (sl.shape_idx == shape_idx) return sl;
        return null;
    }

    fn putBackReady(f: *Myelin, ready: ReadyCandidate) void {
        f.bg_mutex.lockUncancelable(f.io);
        if (f.ready_slot == null and ready.reset_epoch == f.reset_epoch.load(.acquire)) {
            f.ready_slot = ready;
        } else {
            var tmp = ready.compiled;
            tmp.deinit(f.gpa);
        }
        f.bg_mutex.unlock(f.io);
    }

    fn setShapeState(f: *Myelin, shape_idx: usize, sstate: st.ShapeState) void {
        f.state.mutex.lockUncancelable(f.io);
        if (shape_idx < f.state.shape_count) f.state.shapes[shape_idx].state = sstate;
        f.state.mutex.unlock(f.io);
    }

    fn pickNextCandidate(f: *Myelin) ?sched.NextJob {
        const now_ns: i64 = @intCast(std.Io.Clock.awake.now(f.io).toNanoseconds());
        f.state.mutex.lockUncancelable(f.io);
        defer f.state.mutex.unlock(f.io);
        const epoch = f.reset_epoch.load(.acquire);
        var job = sched.pickNextCandidateLocked(
            &f.state,
            f.cached_entries[0..f.cached_count],
            f.cached_tried[0..f.cached_count],
            allow_sk,
            f.force_step.load(.acquire),
            now_ns,
            f.last_infer_ns.load(.acquire),
            &f.last_forage_ns,
        ) orelse return null;
        job.reset_epoch = epoch;
        return job;
    }

    fn bgMain(f: *Myelin) void {
        while (!f.stopping.load(.acquire)) {
            const has_ready = blk: {
                f.bg_mutex.lockUncancelable(f.io);
                defer f.bg_mutex.unlock(f.io);
                if (f.ready_slot != null or f.ready_day0 != null) {
                    f.bg_wake.waitTimeout(f.io, &f.bg_mutex, .{ .duration = .{ .raw = .fromMilliseconds(100), .clock = .awake } }) catch {};
                    break :blk true;
                }
                break :blk false;
            };
            if (has_ready or f.stopping.load(.acquire)) continue;
            if (f.pickNextCandidate()) |job| {
                var abuf: [140]u8 = undefined;
                var dbuf0: [48]u8 = undefined;
                const dna0 = job.genome.formatDna(&dbuf0);
                f.state.setLiveTarget(@intCast(job.shape_idx + 1), dna0, job.origin);
                f.state.setActivity(std.fmt.bufPrint(&abuf, "{s} {s} for {s}...", .{ job.origin.compilePrefix(), dna0, pol.inferRole(job.key) }) catch "Synthesizing Metal 4...");
                const compiled = bench.compileCandidate(f.gpa, f.io, f.device, job.key, job.genome) catch {
                    f.setShapeState(job.shape_idx, .discovered);
                    continue;
                };
                if (job.reset_epoch != f.reset_epoch.load(.acquire)) {
                    var tmp = compiled;
                    tmp.deinit(f.gpa);
                    continue;
                }
                var lbuf: [64]u8 = undefined;
                var dbuf: [48]u8 = undefined;
                var mbuf: [160]u8 = undefined;
                const lbl = job.key.formatLabel(&lbuf);
                const dna = job.genome.formatDna(&dbuf);
                f.state.mutex.lockUncancelable(f.io);
                if (job.reset_epoch == f.reset_epoch.load(.acquire)) {
                    f.state.total_compiled += 1;
                    const sid = if (job.shape_idx < f.state.shape_count) f.state.shapes[job.shape_idx].id else 0;
                    const msg = std.fmt.bufPrint(&mbuf, "Compiled Metal 4 candidate {s} in {d:.1} ms ({s})", .{ dna, compiled.compile_ms, @tagName(job.origin) }) catch "Compiled candidate";
                    f.state.pushEventDonorLocked(.compiled, sid, job.donor_id, lbl, dna, compiled.compile_ms, 0, 0, 0, job.genome.bitExact(job.key), msg);
                }
                f.state.mutex.unlock(f.io);

                f.bg_mutex.lockUncancelable(f.io);
                if (f.stopping.load(.acquire) or f.ready_slot != null or job.reset_epoch != f.reset_epoch.load(.acquire)) {
                    f.bg_mutex.unlock(f.io);
                    var tmp = compiled;
                    tmp.deinit(f.gpa);
                } else {
                    f.ready_slot = .{ .shape_idx = job.shape_idx, .key = job.key, .genome = job.genome, .origin = job.origin, .donor_id = job.donor_id, .reset_epoch = job.reset_epoch, .compiled = compiled };
                    f.bg_mutex.unlock(f.io);
                    f.notifyEngine();
                }
                continue;
            }
            if (rt_day0.pickNextJob(f)) |djob| {
                rt_day0.compileJob(f, djob);
                continue;
            }
            f.bg_mutex.lockUncancelable(f.io);
            if (!f.stopping.load(.acquire)) {
                f.bg_wake.waitTimeout(f.io, &f.bg_mutex, .{ .duration = .{ .raw = .fromMilliseconds(150), .clock = .awake } }) catch {};
            }
            f.bg_mutex.unlock(f.io);
        }
    }

    pub fn signalBg(f: *Myelin) void {
        f.bg_mutex.lockUncancelable(f.io);
        f.bg_wake.signal(f.io);
        f.bg_mutex.unlock(f.io);
    }
    pub fn notifyEngine(f: *Myelin) void {
        if (f.wake_engine) |w| w.call(w.ctx);
    }
};
