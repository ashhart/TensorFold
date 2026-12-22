//! Autonomous Day-0 CUDA autotuner: idle-gated live 0-ULP NVRTC evolution, hot-swap slots, undo, chip cache.
const std = @import("std");
const Driver = @import("../driver.zig").Driver;
const Function = @import("../module.zig").Function;
const Stream = @import("../stream.zig").Stream;
const nvrtc = @import("nvrtc.zig");
const sandbox = @import("sandbox.zig");
const cg = @import("day0_cuda_codegen.zig");
const ver = @import("day0_cuda_verify.zig");
const cache_mod = @import("day0_cuda_cache.zig");
const inst = @import("day0_cuda_install.zig");
const Allocator = std.mem.Allocator;

pub const max_targets = 64;
pub const max_tested_per_target = 48;
pub const fast_idle_ns: i64 = 250_000_000;
pub const mutate_idle_ns: i64 = 900_000_000;
pub const mutate_cadence_ns: i64 = 350_000_000;

pub const CandidateOrigin = enum(u8) {
    cache = 0,
    transfer = 1,
    sweep = 2,
    mutate = 3,

    pub fn verb(o: CandidateOrigin) []const u8 {
        return switch (o) {
            .cache => "Cache hot-swap",
            .transfer => "Cross-model transfer",
            .sweep => "Auto-tuned",
            .mutate => "Evolved",
        };
    }
};

pub const SuggestedCandidate = struct {
    genome: cg.CudaGenome,
    origin: CandidateOrigin,
};

pub const StepOutcome = struct {
    target_idx: usize,
    key: cg.OpenKey,
    origin: CandidateOrigin,
    genome: cg.CudaGenome,
    promoted: bool,
    eval: sandbox.EvalOutcome,
};

pub const DispatchChoice = struct {
    func: Function,
    launch: cg.Day0LaunchSpec,
};

const TargetSlot = struct {
    active: bool = false,
    key: cg.OpenKey = .{ .kind = .day0_gemv, .k = 0, .n = 0 },
    name_buf: [64]u8 = @splat(0),
    name_len: usize = 0,
    slot: sandbox.CuKernelSlot = undefined,
    active_spec: cg.Day0LaunchSpec = .{},
    spec_journal: [sandbox.max_journal_depth]cg.Day0LaunchSpec = @splat(.{}),
    tested: [max_tested_per_target]cg.CudaGenome = undefined,
    tested_len: usize = 0,
    best_genome: ?cg.CudaGenome = null,
    base_us: f64 = 0,
    best_us: f64 = 0,
    gain_pct: f64 = 0,
    promotions: u32 = 0,
    calls: u64 = 0,
    sweep_done: bool = false,

    /// Mirrors evaluateTarget's journal push so an install's undo restores the prior launch spec too.
    fn pushSpecJournal(t: *TargetSlot) void {
        const j_idx = if (t.slot.journal_len == sandbox.max_journal_depth) blk: {
            for (0..sandbox.max_journal_depth - 1) |i| t.spec_journal[i] = t.spec_journal[i + 1];
            break :blk sandbox.max_journal_depth - 1;
        } else t.slot.journal_len;
        t.spec_journal[j_idx] = t.active_spec;
    }

    fn hasTested(self: *const TargetSlot, g: cg.CudaGenome) bool {
        for (self.tested[0..self.tested_len]) |t| if (t.eql(g)) return true;
        return false;
    }

    fn markTested(self: *TargetSlot, g: cg.CudaGenome) void {
        if (self.hasTested(g)) return;
        if (self.tested_len < max_tested_per_target) {
            self.tested[self.tested_len] = g;
            self.tested_len += 1;
        }
    }
};

pub const Day0CudaTuner = struct {
    gpa: Allocator,
    io: std.Io,
    sm: u32,
    chip_name: []u8,
    arch_name: []u8,
    max_smem_optin: u32,
    cache_enabled: bool,
    cache: cache_mod.ScheduleCache = .{},
    targets: [max_targets]TargetSlot = @splat(.{}),
    target_count: usize = 0,
    cursor: usize = 0,
    rng: u64 = 0x517cc1b727220a95,
    last_infer_ns: i64 = 0,
    last_mutate_ns: i64 = 0,
    slot_mutex: std.Io.Mutex = .init,
    total_evals: u64 = 0,
    total_promotions: u64 = 0,
    total_rejects: u64 = 0,
    cache_hits: u64 = 0,
    transfer_hits: u64 = 0,

    pub fn init(
        gpa: Allocator,
        io: std.Io,
        sm: u32,
        chip_name: []const u8,
        arch_name: []const u8,
        model_id: []const u8,
        max_smem_optin: u32,
        cache_dir_override: ?[]const u8,
        cache_enabled: bool,
    ) !Day0CudaTuner {
        var self: Day0CudaTuner = .{
            .gpa = gpa,
            .io = io,
            .sm = sm,
            .chip_name = try gpa.dupe(u8, chip_name),
            .arch_name = try gpa.dupe(u8, arch_name),
            .max_smem_optin = max_smem_optin,
            .cache_enabled = cache_enabled,
        };
        errdefer {
            gpa.free(self.chip_name);
            gpa.free(self.arch_name);
        }
        if (cache_enabled) {
            if (try cache_mod.defaultCachePath(gpa, cache_dir_override, sm, chip_name, model_id)) |cp| {
                self.cache.path = cp;
                self.cache.load(gpa, io, cp);
            }
        }
        return self;
    }

    pub fn deinit(self: *Day0CudaTuner) void {
        for (self.targets[0..self.target_count]) |*t| {
            if (t.active) t.slot.deinit(self.gpa);
        }
        self.cache.deinit(self.gpa);
        self.gpa.free(self.chip_name);
        self.gpa.free(self.arch_name);
    }

    pub fn registerTarget(self: *Day0CudaTuner, raw_key: cg.OpenKey, base_func: Function) ?usize {
        const key = cache_mod.canonicalKey(raw_key);
        for (self.targets[0..self.target_count], 0..) |*t, i| {
            if (t.active and t.key.eql(key)) return i;
        }
        if (self.target_count >= max_targets) return null;
        const idx = self.target_count;
        self.target_count += 1;
        var t = &self.targets[idx];
        t.* = .{ .active = true, .key = key };
        const nm = key.formatName(&t.name_buf);
        t.name_len = nm.len;
        t.slot = .{ .name = t.name_buf[0..t.name_len], .entry = key.kind.entry(), .base_func = base_func };
        t.active_spec = defaultLaunchSpec(key.kind);
        return idx;
    }

    pub fn defaultLaunchSpec(kind: cg.OpenKind) cg.Day0LaunchSpec {
        return .{ .base = .{}, .cols_per_warp = 1, .tile_m = if (kind == .day0_qmm) 4 else 32, .tile_n = 32, .tile_k = 16 };
    }

    /// Registers `raw_key` and dispatches its active kernel, falling back directly to `base_func` on table full.
    pub fn resolveDispatch(self: *Day0CudaTuner, raw_key: cg.OpenKey, base_func: Function) DispatchChoice {
        if (self.registerTarget(raw_key, base_func)) |slot| return self.dispatch(slot);
        return .{ .func = base_func, .launch = defaultLaunchSpec(raw_key.kind) };
    }

    pub fn noteInfer(self: *Day0CudaTuner, now_ns: i64) void {
        self.last_infer_ns = now_ns;
    }

    /// Returns the active kernel and launch spec for `slot_idx`, incrementing the call counter.
    pub fn dispatch(self: *Day0CudaTuner, slot_idx: usize) DispatchChoice {
        if (slot_idx >= self.target_count or !self.targets[slot_idx].active) unreachable;
        var t = &self.targets[slot_idx];
        t.calls += 1;
        const cur = t.slot.current();
        const spec = if (t.slot.active_func != null) t.active_spec else cg.Day0LaunchSpec{
            .base = cur.launch,
            .cols_per_warp = 1,
            .tile_m = if (t.key.kind == .day0_qmm) 4 else 32,
            .tile_n = 32,
            .tile_k = 16,
        };
        return .{ .func = cur.func, .launch = spec };
    }

    /// Selects the next untried candidate for `slot_idx`: exact cache -> nearest transfer -> sweep -> mutate.
    pub fn suggestNextCandidate(self: *Day0CudaTuner, slot_idx: usize) ?SuggestedCandidate {
        if (slot_idx >= self.target_count) return null;
        const t = &self.targets[slot_idx];
        if (!t.active or t.tested_len >= max_tested_per_target) return null;

        if (self.cache.findExact(t.key)) |hit| {
            const g = cg.normalizeGenome(t.key, hit.genome);
            if (!t.hasTested(g)) return .{ .genome = g, .origin = .cache };
        }
        var donors: [3]cg.CudaGenome = undefined;
        const nd = self.cache.findNearestTransfers(t.key, &donors);
        for (donors[0..nd]) |dg| {
            if (!t.hasTested(dg)) return .{ .genome = dg, .origin = .transfer };
        }
        if (!t.sweep_done) {
            var sweep: [8]cg.CudaGenome = undefined;
            const ns = cg.curatedSweep(t.key, self.sm, &sweep);
            for (sweep[0..ns]) |sg| {
                if (!t.hasTested(sg)) return .{ .genome = sg, .origin = .sweep };
            }
            self.targets[slot_idx].sweep_done = true;
        }
        const parent = t.best_genome orelse cg.defaultGenome(t.key.kind, self.sm);
        for (0..8) |_| {
            const m = cg.mutateGenome(t.key, parent, &self.rng);
            if (!t.hasTested(m)) return .{ .genome = m, .origin = .mutate };
        }
        return null;
    }

    /// True when serving has been idle long enough to safely run a bounded 0-ULP verification step.
    pub fn shouldStep(self: *const Day0CudaTuner, now_ns: i64) bool {
        if (self.target_count == 0) return false;
        const idle = now_ns - self.last_infer_ns;
        if (idle < fast_idle_ns) return false;
        for (self.targets[0..self.target_count]) |*t| {
            if (t.active and !t.sweep_done) return true;
        }
        return idle >= mutate_idle_ns and (now_ns - self.last_mutate_ns) >= mutate_cadence_ns;
    }

    /// Runs one bounded compile + 0-ULP verify + A-B-B-A bench step for the next pending target.
    pub fn stepOne(
        self: *Day0CudaTuner,
        d: *const Driver,
        nv: *const nvrtc.Nvrtc,
        stream: Stream,
        bases: ver.BaselineSet,
        reps: usize,
        now_ns: i64,
    ) !?StepOutcome {
        if (self.target_count == 0) return null;
        for (0..self.target_count) |off| {
            const idx = (self.cursor + off) % self.target_count;
            const sug = self.suggestNextCandidate(idx) orelse continue;
            self.cursor = (idx + 1) % self.target_count;
            if (sug.origin == .mutate) self.last_mutate_ns = now_ns;
            return try self.evaluateTarget(idx, sug, d, nv, stream, bases, reps);
        }
        return null;
    }

    pub fn evaluateTarget(
        self: *Day0CudaTuner,
        slot_idx: usize,
        sug: SuggestedCandidate,
        d: *const Driver,
        nv: *const nvrtc.Nvrtc,
        stream: Stream,
        bases: ver.BaselineSet,
        reps: usize,
    ) !StepOutcome {
        var t = &self.targets[slot_idx];
        t.markTested(sug.genome);
        self.total_evals += 1;

        var err_buf: [512]u8 = undefined;
        var err_len: usize = 0;
        var compiled = cg.compileGenome(self.gpa, d, nv, t.key, sug.genome, self.max_smem_optin, &err_buf, &err_len) catch {
            self.total_rejects += 1;
            return .{ .target_idx = slot_idx, .key = t.key, .origin = sug.origin, .genome = sug.genome, .promoted = false, .eval = .{} };
        };
        errdefer compiled.deinit(self.gpa);

        const eval = try ver.verifyOpenCandidate(self.gpa, d, stream, bases, t.key, compiled.func, compiled.launch, reps);
        if (!eval.passed_exact or !eval.bit_exact) {
            compiled.deinit(self.gpa);
            self.total_rejects += 1;
            return .{ .target_idx = slot_idx, .key = t.key, .origin = sug.origin, .genome = sug.genome, .promoted = false, .eval = eval };
        }
        if (t.base_us == 0) t.base_us = eval.baseline_us;
        const min_gain: f64 = if (sug.origin == .cache or sug.origin == .transfer) 0.5 else 1.5;
        const beats_best = eval.gain_pct >= min_gain and (t.best_us == 0 or eval.candidate_us < t.best_us * 0.99);
        if (!beats_best) {
            compiled.deinit(self.gpa);
            return .{ .target_idx = slot_idx, .key = t.key, .origin = sug.origin, .genome = sug.genome, .promoted = false, .eval = eval };
        }

        self.slot_mutex.lockUncancelable(self.io);
        TargetSlot.pushSpecJournal(t);

        t.slot.commitVerified(self.gpa, compiled.mod, compiled.func, compiled.launch.base, compiled.source, compiled.sha256, eval, .{});
        t.active_spec = compiled.launch;
        t.best_genome = compiled.genome;
        t.best_us = eval.candidate_us;
        t.gain_pct = eval.gain_pct;
        t.promotions += 1;
        self.total_promotions += 1;
        if (sug.origin == .cache) self.cache_hits += 1;
        if (sug.origin == .transfer) self.transfer_hits += 1;
        self.slot_mutex.unlock(self.io);

        if (self.cache_enabled) {
            const changed = self.cache.upsert(.{
                .kind = t.key.kind,
                .k = t.key.k,
                .n = t.key.n,
                .bits = t.key.bits,
                .group = t.key.group,
                .genome = compiled.genome,
                .base_us = t.base_us,
                .best_us = eval.candidate_us,
                .gain_pct = eval.gain_pct,
                .bit_exact = true,
            });
            if (changed) _ = self.cache.saveAtomic(self.gpa, self.io);
        }
        return .{ .target_idx = slot_idx, .key = t.key, .origin = sug.origin, .genome = compiled.genome, .promoted = true, .eval = eval };
    }

    /// Instant <1ms rollback of the active kernel slot without recompiling.
    pub fn undo(self: *Day0CudaTuner, slot_idx: usize) bool {
        self.slot_mutex.lockUncancelable(self.io);
        defer self.slot_mutex.unlock(self.io);
        if (slot_idx >= self.target_count or !self.targets[slot_idx].active) return false;
        var t = &self.targets[slot_idx];
        if (!t.slot.undo(self.gpa)) return false;
        t.active_spec = t.spec_journal[t.slot.journal_len];
        t.best_us = t.slot.active_us;
        t.gain_pct = t.slot.gain_pct;
        return true;
    }

    /// POST /v1/myelin/install on `slot_idx`: NVRTC compile, 0-ULP verify, A-B-B-A bench, hot-swap.
    pub fn installCustom(
        self: *Day0CudaTuner,
        slot_idx: usize,
        source: []const u8,
        label: []const u8,
        force: bool,
        tx_id: u64,
        d: *const Driver,
        nv: *const nvrtc.Nvrtc,
        stream: Stream,
        bases: ver.BaselineSet,
        reps: usize,
    ) inst.InstallResult {
        const t0 = std.Io.Clock.awake.now(self.io).toNanoseconds();
        var res: inst.InstallResult = .{ .open_id = @intCast(slot_idx + 1) };
        if (slot_idx >= self.target_count or !self.targets[slot_idx].active) {
            res.outcome = .not_found;
            res.setLog("open_id not found");
            return res;
        }
        var t = &self.targets[slot_idx];
        res.setTarget(t.name_buf[0..t.name_len]);
        res.setLabel(label);
        self.total_evals += 1;

        const c0 = std.Io.Clock.awake.now(self.io).toNanoseconds();
        var loaded = sandbox.compileAndLoadCuda(self.gpa, d, nv, self.sm, t.slot.entry, source, self.max_smem_optin, &res.log_buf, &res.log_len) catch |e| {
            res.outcome = switch (e) {
                error.ValidationFailed, error.InvalidLaunchSpec => .validation_error,
                error.OutOfMemory => .gpu_error,
                else => .compile_error,
            };
            res.compile_ms = elapsedMs(self.io, c0);
            res.total_ms = elapsedMs(self.io, t0);
            if (res.log_len == 0) res.setLog(@errorName(e));
            self.total_rejects += 1;
            return res;
        };
        res.compile_ms = elapsedMs(self.io, c0);
        var committed = false;
        defer if (!committed) loaded.mod.unload();

        const day0_spec = cg.parseDay0LaunchSpec(source);
        const eval = ver.verifyOpenCandidate(self.gpa, d, stream, bases, t.key, loaded.func, day0_spec, reps) catch |e| {
            res.outcome = if (e == error.MissingBaseline) .not_found else .gpu_error;
            res.total_ms = elapsedMs(self.io, t0);
            res.setLog(if (e == error.MissingBaseline) "no baseline kernel for this open target" else "GPU faulted during 0-ULP verification; live kernel untouched");
            self.total_rejects += 1;
            return res;
        };
        res.passed_exact = eval.passed_exact;
        res.bit_exact = eval.bit_exact;
        res.max_abs_err = eval.max_abs_err;
        res.baseline_us = eval.baseline_us;
        res.candidate_us = eval.candidate_us;
        res.gain_pct = eval.gain_pct;
        res.smem_bytes = eval.smem_bytes;
        res.max_threads = loaded.max_threads;
        res.code_sha256 = sandbox.sha256Hex(source);
        res.journal_depth = @intCast(t.slot.journal_len);
        res.outcome = inst.installOutcome(eval.passed_exact and eval.bit_exact, eval.gain_pct, force);
        switch (res.outcome) {
            .installed => {},
            .exactness_failed => {
                res.ok = false;
                res.total_ms = elapsedMs(self.io, t0);
                res.setLog("0-ULP GPU memcmp failed; live kernel untouched");
                self.total_rejects += 1;
                return res;
            },
            .slower_than_incumbent => {
                res.ok = true;
                res.total_ms = elapsedMs(self.io, t0);
                res.setLog("0-ULP exact open kernel did not beat incumbent");
                self.total_rejects += 1;
                return res;
            },
            else => unreachable,
        }

        const owned_src = self.gpa.dupe(u8, source) catch {
            res.outcome = .gpu_error;
            res.total_ms = elapsedMs(self.io, t0);
            res.setLog("scratch allocation failed");
            return res;
        };
        self.slot_mutex.lockUncancelable(self.io);
        TargetSlot.pushSpecJournal(t);
        t.slot.commitVerified(self.gpa, loaded.mod, loaded.func, loaded.launch, owned_src, res.code_sha256, eval, .{ .custom = true, .label = label, .tx_id = tx_id });
        committed = true;
        t.active_spec = day0_spec;
        t.best_us = eval.candidate_us;
        t.gain_pct = eval.gain_pct;
        t.promotions += 1;
        self.total_promotions += 1;
        res.journal_depth = @intCast(t.slot.journal_len);
        self.slot_mutex.unlock(self.io);

        res.ok = true;
        res.installed = true;
        res.total_ms = elapsedMs(self.io, t0);
        return res;
    }

    /// GET /v1/myelin/check?open_id=N snapshot under slot_mutex (server thread safe).
    pub fn checkOpen(self: *Day0CudaTuner, open_id: u32) ?inst.CheckResult {
        if (open_id == 0) return null;
        self.slot_mutex.lockUncancelable(self.io);
        defer self.slot_mutex.unlock(self.io);
        const idx = open_id - 1;
        if (idx >= self.target_count) return null;
        const t = &self.targets[idx];
        if (!t.active) return null;
        var res: inst.CheckResult = .{
            .found = true,
            .open_id = open_id,
            .custom = t.slot.custom,
            .evolved = t.slot.active_func != null,
            .witness_calls = t.slot.witness_calls.load(.monotonic),
            .calls = t.calls,
            .journal_depth = @intCast(t.slot.journal_len),
            .baseline_us = t.slot.baseline_us,
            .active_us = t.slot.active_us,
            .gain_pct = t.slot.gain_pct,
            .smem_bytes = t.slot.active_launch.smem_bytes,
            .tx_id = t.slot.tx_id,
        };
        const n = @min(res.target_buf.len, t.name_len);
        @memcpy(res.target_buf[0..n], t.name_buf[0..n]);
        res.target_len = @intCast(n);
        const lbl = t.slot.label();
        const dl = @min(res.dna_buf.len, lbl.len);
        @memcpy(res.dna_buf[0..dl], lbl[0..dl]);
        res.dna_len = @intCast(dl);
        res.code_sha256 = t.slot.active_sha256;
        return res;
    }

    /// GET /v1/myelin/source?open_id=N under slot_mutex (server thread safe).
    pub fn openSourceJson(self: *Day0CudaTuner, a: Allocator, open_id: u32) !?[]u8 {
        if (open_id == 0) return null;
        self.slot_mutex.lockUncancelable(self.io);
        defer self.slot_mutex.unlock(self.io);
        const idx = open_id - 1;
        if (idx >= self.target_count) return null;
        const t = &self.targets[idx];
        if (!t.active) return null;
        const json = try inst.renderOpenSourceJson(a, open_id, t.key, &t.slot, t.calls);
        return json;
    }

    pub fn renderPckgJson(self: *Day0CudaTuner, a: Allocator, open_id: u32) ![]u8 {
        if (open_id == 0) return error.InvalidSlot;
        self.slot_mutex.lockUncancelable(self.io);
        defer self.slot_mutex.unlock(self.io);
        const idx = open_id - 1;
        if (idx >= self.target_count or !self.targets[idx].active) return error.InvalidSlot;
        return sandbox.renderCudaPckgJson(a, self.chip_name, self.sm, self.arch_name, &self.targets[idx].slot);
    }

    fn elapsedMs(io: std.Io, t0: i96) f64 {
        return @as(f64, @floatFromInt(@max(0, std.Io.Clock.awake.now(io).toNanoseconds() - t0))) / 1e6;
    }

    fn writeJsonStr(o: anytype, s: []const u8) !void {
        try o.writeByte('"');
        for (s) |ch| switch (ch) {
            '"' => try o.writeAll("\\\""),
            '\\' => try o.writeAll("\\\\"),
            '\n' => try o.writeAll("\\n"),
            '\r' => try o.writeAll("\\r"),
            '\t' => try o.writeAll("\\t"),
            0x00...0x08, 0x0b, 0x0c, 0x0e...0x1f => try o.print("\\u{x:0>4}", .{ch}),
            else => try o.writeByte(ch),
        };
        try o.writeByte('"');
    }

    pub fn renderStatusJson(self: *Day0CudaTuner, a: Allocator) ![]u8 {
        self.slot_mutex.lockUncancelable(self.io);
        defer self.slot_mutex.unlock(self.io);
        var w: std.Io.Writer.Allocating = .init(a);
        errdefer w.deinit();
        const o = &w.writer;
        try o.writeAll("{\"enabled\":true,\"backend\":\"cuda\",\"mode\":\"day0\",\"chip\":");
        try writeJsonStr(o, self.chip_name);
        try o.print(",\"sm\":{d},\"arch\":", .{self.sm});
        try writeJsonStr(o, self.arch_name);
        try o.print(
            ",\"targets\":{d},\"cache_entries\":{d},\"evals\":{d},\"promotions\":{d},\"rejects\":{d},\"slots\":[",
            .{ self.target_count, self.cache.count, self.total_evals, self.total_promotions, self.total_rejects },
        );
        for (self.targets[0..self.target_count], 0..) |*t, i| {
            if (i > 0) try o.writeByte(',');
            try o.print("{{\"open_id\":{d},\"name\":", .{i + 1});
            try writeJsonStr(o, t.name_buf[0..t.name_len]);
            try o.writeAll(",\"label\":");
            try writeJsonStr(o, t.slot.label());
            try o.print(
                ",\"kind\":\"{s}\",\"k\":{d},\"n\":{d},\"active\":{},\"custom\":{},\"base_us\":{d:.2},\"best_us\":{d:.2},\"gain_pct\":{d:.2},\"calls\":{d},\"witness_calls\":{d}}}",
                .{
                    t.key.kind.name(),
                    t.key.k,
                    t.key.n,
                    t.slot.active_func != null,
                    t.slot.custom,
                    t.base_us,
                    t.best_us,
                    t.gain_pct,
                    t.calls,
                    t.slot.witness_calls.load(.monotonic),
                },
            );
        }
        try o.writeAll("]}");
        return w.toOwnedSlice();
    }
};
