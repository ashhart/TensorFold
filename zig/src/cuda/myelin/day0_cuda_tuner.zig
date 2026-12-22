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
    compile_failed: bool = false,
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
            return .{ .target_idx = slot_idx, .key = t.key, .origin = sug.origin, .genome = sug.genome, .promoted = false, .compile_failed = true, .eval = .{} };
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

        const j_idx = if (t.slot.journal_len == sandbox.max_journal_depth) blk: {
            for (0..sandbox.max_journal_depth - 1) |i| t.spec_journal[i] = t.spec_journal[i + 1];
            break :blk sandbox.max_journal_depth - 1;
        } else t.slot.journal_len;
        t.spec_journal[j_idx] = t.active_spec;

        t.slot.commitVerified(self.gpa, compiled.mod, compiled.func, compiled.launch.base, compiled.source, compiled.sha256, eval);
        t.active_spec = compiled.launch;
        t.best_genome = compiled.genome;
        t.best_us = eval.candidate_us;
        t.gain_pct = eval.gain_pct;
        t.promotions += 1;
        self.total_promotions += 1;
        if (sug.origin == .cache) self.cache_hits += 1;
        if (sug.origin == .transfer) self.transfer_hits += 1;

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
        if (slot_idx >= self.target_count or !self.targets[slot_idx].active) return false;
        var t = &self.targets[slot_idx];
        if (!t.slot.undo(self.gpa)) return false;
        t.active_spec = t.spec_journal[t.slot.journal_len];
        t.best_us = t.slot.active_us;
        t.gain_pct = t.slot.gain_pct;
        return true;
    }

    pub fn openIndex(self: *const Day0CudaTuner, shape_id: u32, open_id: u32) ?usize {
        if (shape_id != 0 or open_id == 0 or open_id > self.target_count) return null;
        return if (self.targets[open_id - 1].active) open_id - 1 else null;
    }

    pub fn renderPckgJson(self: *const Day0CudaTuner, a: Allocator, slot_idx: usize) ![]u8 {
        if (slot_idx >= self.target_count or !self.targets[slot_idx].active) return error.InvalidSlot;
        const t = &self.targets[slot_idx];
        return sandbox.renderCudaPckgJson(a, self.chip_name, self.sm, self.arch_name, &t.slot, .{
            .open_id = slot_idx + 1,
            .role = t.key.kind.name(),
            .k = t.key.k,
            .n = t.key.n,
        });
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

    pub fn renderStatusJson(self: *const Day0CudaTuner, a: Allocator) ![]u8 {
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
            try o.writeAll("{\"name\":");
            try writeJsonStr(o, t.name_buf[0..t.name_len]);
            try o.print(
                ",\"kind\":\"{s}\",\"k\":{d},\"n\":{d},\"active\":{},\"base_us\":{d:.2},\"best_us\":{d:.2},\"gain_pct\":{d:.2},\"calls\":{d},\"witness_calls\":{d}}}",
                .{
                    t.key.kind.name(),
                    t.key.k,
                    t.key.n,
                    t.slot.active_func != null,
                    t.base_us,
                    t.best_us,
                    t.gain_pct,
                    t.calls,
                    t.slot.witness_calls.load(.monotonic),
                },
            );
        }
        try o.writeAll("],\"open_kernels\":[");
        for (self.targets[0..self.target_count], 0..) |*t, i| {
            if (i > 0) try o.writeByte(',');
            const evolved = t.slot.verified();
            try std.json.Stringify.value(.{
                .id = i + 1,
                .kind = t.key.kind.name(),
                .entry = t.slot.entry,
                .k = t.key.k,
                .n = t.key.n,
                .xs = false,
                .evolved = evolved,
                .bit_exact = evolved,
                .active_label = if (evolved) @as([]const u8, &t.slot.active_sha256) else "baseline",
                .gain_pct = t.slot.gain_pct,
                .witness_calls = t.slot.witness_calls.load(.monotonic),
                .journal_depth = t.slot.journal_len,
            }, .{}, o);
        }
        try o.writeAll("]}");
        return w.toOwnedSlice();
    }
};

pub fn testTuner() !Day0CudaTuner {
    const a = std.testing.allocator;
    const chip = try a.dupe(u8, "NVIDIA GB10");
    errdefer a.free(chip);
    return .{
        .gpa = a,
        .io = std.testing.io,
        .sm = 120,
        .chip_name = chip,
        .arch_name = try a.dupe(u8, "arch\"x"),
        .max_smem_optin = 98304,
        .cache_enabled = false,
    };
}

test "day0 cuda: Hive open IDs and proof match the exported live target" {
    const a = std.testing.allocator;
    var tuner = try testTuner();
    defer tuner.deinit();
    var drv: Driver = undefined;
    const f: Function = .{ .d = &drv, .handle = @ptrFromInt(1) };
    const key: cg.OpenKey = .{ .kind = .day0_gemv, .k = 2048, .n = 4096 };
    const first = tuner.registerTarget(key, f).?;
    const last = tuner.registerTarget(.{ .kind = .day0_attn, .k = 128, .n = 32 }, f).?;
    try std.testing.expectEqual(first, tuner.openIndex(0, 1).?);
    try std.testing.expectEqual(last, tuner.openIndex(0, 2).?);
    try std.testing.expect(tuner.openIndex(1, 1) == null);
    try std.testing.expect(tuner.openIndex(0, 0) == null);
    try std.testing.expect(tuner.openIndex(0, 3) == null);

    const slot = &tuner.targets[first].slot;
    slot.active_source = try cg.emitSource(a, key, cg.defaultGenome(key.kind, tuner.sm));
    slot.active_sha256 = sandbox.sha256Hex(slot.active_source.?);
    slot.active_func = f;

    const status = try tuner.renderStatusJson(a);
    defer a.free(status);
    const Row = struct { id: u32, kind: []const u8, k: u32, n: u32, xs: bool, evolved: bool, bit_exact: bool, active_label: []const u8 };
    const live = try std.json.parseFromSlice(struct { slots: []struct { active: bool }, open_kernels: []Row }, a, status, .{ .ignore_unknown_fields = true });
    defer live.deinit();
    const rows = live.value.open_kernels;
    try std.testing.expectEqual(2, rows.len);
    try std.testing.expectEqual(1, rows[first].id);
    try std.testing.expectEqual(2, rows[last].id);
    try std.testing.expect(live.value.slots[first].active and rows[first].evolved and rows[first].bit_exact);
    try std.testing.expect(!live.value.slots[last].active and !rows[last].evolved and !rows[last].bit_exact);
    try std.testing.expectEqualStrings(&slot.active_sha256, rows[first].active_label);

    const pckg = try tuner.renderPckgJson(a, first);
    defer a.free(pckg);
    const Package = struct {
        target: struct { open_id: u32, arch: []const u8, kind: []const u8, role: []const u8, k: u32, n: u32, xs: bool },
        payload: struct { source: []const u8, code_sha256: []const u8 },
        proof: struct { bit_exact: bool },
    };
    const parsed = try std.json.parseFromSlice(Package, a, pckg, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const target = parsed.value.target;
    try std.testing.expectEqual(rows[first].id, target.open_id);
    try std.testing.expectEqualStrings("arch\"x", target.arch);
    try std.testing.expectEqualStrings("open", target.kind);
    try std.testing.expectEqualStrings(rows[first].kind, target.role);
    try std.testing.expectEqual(rows[first].k, target.k);
    try std.testing.expectEqual(rows[first].n, target.n);
    try std.testing.expectEqual(rows[first].xs, target.xs);
    try std.testing.expect(parsed.value.proof.bit_exact);
    try std.testing.expectEqualStrings(slot.active_source.?, parsed.value.payload.source);
    try std.testing.expectEqualStrings(&slot.active_sha256, parsed.value.payload.code_sha256);
}
