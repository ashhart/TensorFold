//! Thread-safe Myelin telemetry, roofline table, Hall of Fame, event ring, speed curve, and disk cache.
const std = @import("std");
const fg = @import("genome.zig");
const pol = @import("policy.zig");
const exp = @import("explore.zig");
const js = @import("json.zig");
const rc = @import("receipts.zig");
const open = @import("open_kernels.zig");
const bg = @import("block_graph.zig");
const Allocator = std.mem.Allocator;

pub const max_shapes = 48;
pub const cache_capacity = max_shapes + @import("transfer.zig").cap;
pub const max_events = 128;
pub const max_speed_points = 120;
pub const max_prefill_points = 48;

pub const Mode = enum(u8) { myelin = 0, baseline = 1 };
pub const ShapeState = enum(u8) { discovered = 0, compiling = 1, benchmarking = 2, evolved = 3, optimal = 4, foraging = 5, proven = 6 };
pub const EventKind = enum(u8) {
    discovered = 0,
    compiled = 1,
    promoted = 2,
    rejected = 3,
    cached = 4,
    policy = 5,
    mode_change = 6,
    reset = 7,
    transfer = 8,
    breed = 9,
    forage = 10,
};

pub const EliteEntry = struct {
    genome: fg.Genome = .{},
    us: f64 = 1e18,
    valid: bool = false,
};

pub const LineageStep = struct {
    gen: u16 = 1,
    origin: pol.JobOrigin = .stage1,
    genome: fg.Genome = .{},
    us: f64 = 0,
    gain_pct: f64 = 0,
    donor_id: u32 = 0,
};

pub const ShapeRecord = struct {
    id: u32 = 0,
    key: fg.ShapeKey = .{ .n = 0, .k = 0 },
    role_buf: [24]u8 = @splat(0),
    role_len: u8 = 0,
    calls: u64 = 0,
    total_rows: u64 = 0,
    last_rows: u32 = 1,
    bench_rows: u32 = 0,
    /// The variant in place: rows checked, and block counts served (bit b: b + 1 blocks); the slot's widest dispatch.
    checked_rows: u32 = 0,
    served_blocks: u8 = 0,
    peak_rows: u32 = 0,
    weight_bytes: u64 = 0,
    baseline_genome: fg.Genome = .{},
    active_genome: fg.Genome = .{},
    elites: [4]EliteEntry = @splat(.{}),
    lineage: [8]LineageStep = @splat(.{}),
    lineage_len: u8 = 0,
    baseline_us: f64 = 0,
    active_us: f64 = 0,
    roofline_us: f64 = 0,
    gain_pct: f64 = 0,
    base_max_threads: u32 = 0,
    base_tgem_bytes: u32 = 0,
    active_max_threads: u32 = 0,
    active_tgem_bytes: u32 = 0,
    bit_exact: bool = true,
    state: ShapeState = .discovered,
    stage: u8 = 0,
    generation: u16 = 1,
    space_size: u16 = 0,
    visited: exp.VisitedSet = .{},
    rng_state: u64 = 0,
    cand_cursor: u16 = 0,
    transfer_cursor: u8 = 0,
    candidates_tested: u32 = 0,
    promotions: u32 = 0,
    compile_ms_last: f64 = 0,
    active_source: ?[]u8 = null,
    code_sha256: [64]u8 = @splat('0'),
    tx_id: u64 = 0,
    witness_calls: u64 = 0,
    journal_depth: u32 = 0,
    custom: bool = false,
    custom_label_buf: [48]u8 = @splat(0),
    custom_label_len: u8 = 0,

    pub fn customLabel(self: *const ShapeRecord) []const u8 {
        return self.custom_label_buf[0..self.custom_label_len];
    }

    pub fn role(self: *const ShapeRecord) []const u8 {
        return self.role_buf[0..self.role_len];
    }

    pub fn setRole(self: *ShapeRecord, name: []const u8) void {
        pol.copyTrunc(&self.role_buf, &self.role_len, name);
    }

    pub fn recordElite(self: *ShapeRecord, g: fg.Genome, us: f64) void {
        if (us <= 0) return;
        for (&self.elites) |*e| {
            if (e.valid and e.genome.eql(g)) {
                if (us < e.us) e.us = us;
                self.sortElites();
                return;
            }
        }
        var worst: usize = 0;
        for (0..self.elites.len) |i| {
            if (!self.elites[i].valid) {
                self.elites[i] = .{ .genome = g, .us = us, .valid = true };
                self.sortElites();
                return;
            }
            if (self.elites[i].us > self.elites[worst].us) worst = i;
        }
        if (us < self.elites[worst].us) {
            self.elites[worst] = .{ .genome = g, .us = us, .valid = true };
            self.sortElites();
        }
    }

    fn sortElites(self: *ShapeRecord) void {
        for (0..self.elites.len) |i| {
            var j = i + 1;
            while (j < self.elites.len) : (j += 1) {
                if (self.elites[j].valid and (!self.elites[i].valid or self.elites[j].us < self.elites[i].us)) {
                    const tmp = self.elites[i];
                    self.elites[i] = self.elites[j];
                    self.elites[j] = tmp;
                }
            }
        }
    }

    pub fn runnerUp(self: *const ShapeRecord) ?fg.Genome {
        for (self.elites) |e| if (e.valid and !e.genome.eql(self.active_genome)) return e.genome;
        return null;
    }

    pub fn recordLineage(self: *ShapeRecord, step: LineageStep) void {
        if (self.lineage_len < self.lineage.len) {
            self.lineage[self.lineage_len] = step;
            self.lineage_len += 1;
        } else {
            self.lineage[self.lineage.len - 1] = step;
        }
    }

    pub fn heat(self: *const ShapeRecord) f64 {
        const calls_f: f64 = @floatFromInt(@max(self.calls, 1));
        const bytes_f: f64 = @floatFromInt(@max(self.weight_bytes, 1));
        const phase_w: f64 = if (self.key.phase == .prefill) 1.5 else 1.0;
        return calls_f * (bytes_f / 1e6) * phase_w;
    }
};

pub const Event = struct {
    seq: u64 = 0,
    ts_ms: i64 = 0,
    kind: EventKind = .discovered,
    shape_id: u32 = 0,
    donor_id: u32 = 0,
    label_buf: [64]u8 = @splat(0),
    label_len: u8 = 0,
    dna_buf: [48]u8 = @splat(0),
    dna_len: u8 = 0,
    compile_ms: f64 = 0,
    baseline_us: f64 = 0,
    candidate_us: f64 = 0,
    gain_pct: f64 = 0,
    bit_exact: bool = true,
    msg_buf: [160]u8 = @splat(0),
    msg_len: u8 = 0,

    pub fn label(e: *const Event) []const u8 {
        return e.label_buf[0..e.label_len];
    }
    pub fn dna(e: *const Event) []const u8 {
        return e.dna_buf[0..e.dna_len];
    }
    pub fn msg(e: *const Event) []const u8 {
        return e.msg_buf[0..e.msg_len];
    }
};

pub const SpeedPoint = struct {
    ts_ms: i64 = 0,
    decode_tps: f64 = 0,
    prefill_tps: f64 = 0,
    evolved_shapes: u32 = 0,
    mode: Mode = .myelin,
};

pub const PolicyState = struct {
    commit_every: u32 = 4,
    commit_baseline: u32 = 4,
    commit_gain_pct: f64 = 0,
    commit_tested: u32 = 0,
    allow_sk: bool = false,
    chip_gbs: f64 = 614.0,
    chip_tflops: f64 = 48.0,
    chip_buf: [64]u8 = @splat(0),
    chip_len: u8 = 0,
    model_buf: [96]u8 = @splat(0),
    model_len: u8 = 0,
    cache_hits: u32 = 0,

    pub fn chip(p: *const PolicyState) []const u8 {
        return p.chip_buf[0..p.chip_len];
    }
    pub fn model(p: *const PolicyState) []const u8 {
        return p.model_buf[0..p.model_len];
    }
};

pub const State = struct {
    gpa: Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    started_ms: i64 = 0,
    mode: std.atomic.Value(u8) = .init(@backingInt(Mode.myelin)),
    continuous: std.atomic.Value(bool) = .init(true),
    paused: std.atomic.Value(bool) = .init(false),
    shapes: [max_shapes]ShapeRecord = @splat(.{}),
    shape_count: usize = 0,
    hall: pol.HallOfFame = .{},
    events: [max_events]Event = @splat(.{}),
    event_head: usize = 0,
    event_count: usize = 0,
    next_seq: u64 = 1,
    speed: [max_speed_points]SpeedPoint = @splat(.{}),
    speed_head: usize = 0,
    speed_count: usize = 0,
    prefill_speed: [max_prefill_points]SpeedPoint = @splat(.{}),
    prefill_head: usize = 0,
    prefill_count: usize = 0,
    policy: PolicyState = .{},
    hive: @import("hive_sync.zig").StatusView = .{},
    total_compiled: u64 = 0,
    total_promoted: u64 = 0,
    total_rejected: u64 = 0,
    total_transfers: u64 = 0,
    total_breeds: u64 = 0,
    total_forage_wins: u64 = 0,
    max_generation: u16 = 1,
    total_exact_checks: u64 = 0,
    total_exact_passes: u64 = 0,
    baseline_decode_tps: f64 = 0,
    latest_decode_tps: f64 = 0,
    peak_decode_tps: f64 = 0,
    baseline_prefill_tps: f64 = 0,
    latest_prefill_tps: f64 = 0,
    peak_prefill_tps: f64 = 0,
    activity_buf: [140]u8 = @splat(0),
    activity_len: u8 = 0,
    live_shape_id: u32 = 0,
    live_dna_buf: [48]u8 = @splat(0),
    live_dna_len: u8 = 0,
    live_origin: pol.JobOrigin = .stage1,
    cache_path: ?[]u8 = null,
    ledger: rc.Ledger = .{},
    model_profile: open.ModelProfile = .{},
    block_graph: bg.BlockGraph = .{},
    profile_requested: std.atomic.Value(bool) = .init(false),

    pub fn init(gpa: Allocator, io: std.Io, chip_name: []const u8, model_name: []const u8, allow_sk: bool, cache_path: ?[]u8) State {
        var st: State = .{ .gpa = gpa, .io = io, .started_ms = nowMs(io), .cache_path = cache_path };
        st.ledger.setPathFromCache(gpa, cache_path);
        st.policy.allow_sk = allow_sk;
        st.policy.chip_gbs = pol.estimateBandwidthGbs(chip_name);
        st.policy.chip_tflops = pol.estimateComputeTflops(chip_name);
        pol.copyTrunc(&st.policy.chip_buf, &st.policy.chip_len, chip_name);
        pol.copyTrunc(&st.policy.model_buf, &st.policy.model_len, model_name);
        pol.copyTrunc(&st.activity_buf, &st.activity_len, "Listening for live GPU weight reads...");
        return st;
    }

    pub fn deinit(st: *State) void {
        st.mutex.lockUncancelable(st.io);
        defer st.mutex.unlock(st.io);
        for (st.shapes[0..st.shape_count]) |*s| {
            if (s.active_source) |src| st.gpa.free(src);
            s.active_source = null;
        }
        st.ledger.deinit(st.gpa);
        if (st.cache_path) |p| st.gpa.free(p);
        st.cache_path = null;
    }

    pub fn currentMode(st: *const State) Mode {
        return @fromBackingInt(@intCast(st.mode.load(.acquire)));
    }

    pub fn setActivity(st: *State, msg: []const u8) void {
        st.mutex.lockUncancelable(st.io);
        pol.copyTrunc(&st.activity_buf, &st.activity_len, msg);
        st.mutex.unlock(st.io);
    }

    pub fn setActivityLocked(st: *State, msg: []const u8) void {
        pol.copyTrunc(&st.activity_buf, &st.activity_len, msg);
    }

    pub fn setLiveTarget(st: *State, shape_id: u32, dna: []const u8, origin: pol.JobOrigin) void {
        st.mutex.lockUncancelable(st.io);
        st.live_shape_id = shape_id;
        pol.copyTrunc(&st.live_dna_buf, &st.live_dna_len, dna);
        st.live_origin = origin;
        st.mutex.unlock(st.io);
    }

    pub fn clearLiveTargetLocked(st: *State) void {
        st.live_shape_id = 0;
        st.live_dna_len = 0;
    }

    pub fn setMode(st: *State, m: Mode) void {
        st.mode.store(@backingInt(m), .release);
        st.mutex.lockUncancelable(st.io);
        defer st.mutex.unlock(st.io);
        const msg = if (m == .myelin) "Switched live dispatch to myelinated Metal 4 kernels" else "Switched live dispatch to static Baseline kernels for A/B";
        st.setActivityLocked(msg);
        st.pushEventLocked(.mode_change, 0, "runtime", if (m == .myelin) "MYELIN" else "BASELINE", 0, 0, 0, 0, true, msg);
    }

    pub fn setContinuous(st: *State, enabled: bool) void {
        st.continuous.store(enabled, .release);
        st.mutex.lockUncancelable(st.io);
        defer st.mutex.unlock(st.io);
        const msg = if (enabled) "Continuous multi-generation evolution enabled (foraging while idle)" else "Continuous foraging paused after fast convergence";
        st.setActivityLocked(msg);
        st.pushEventLocked(.mode_change, 0, "runtime", if (enabled) "CONTINUOUS" else "CONVERGED", 0, 0, 0, 0, true, msg);
    }

    pub fn findOrAddLocked(st: *State, key: fg.ShapeKey, rows: u32, long_prompt: bool, is_new: *bool) ?usize {
        for (st.shapes[0..st.shape_count], 0..) |*s, i| {
            if (std.meta.eql(s.key, key)) {
                s.calls += 1;
                s.total_rows += rows;
                s.last_rows = rows;
                is_new.* = false;
                return i;
            }
        }
        if (st.shape_count >= max_shapes) {
            is_new.* = false;
            return null;
        }
        const idx = st.shape_count;
        st.shape_count += 1;
        const wb = key.weightBytes();
        const roof_us = @as(f64, @floatFromInt(wb)) / (st.policy.chip_gbs * 1e3);
        const base_g = fg.Genome.baseline(long_prompt and key.phase == .prefill);
        const id: u32 = @intCast(idx + 1);
        var rec: ShapeRecord = .{
            .id = id,
            .key = key,
            .calls = 1,
            .total_rows = rows,
            .last_rows = rows,
            .weight_bytes = wb,
            .baseline_genome = base_g,
            .active_genome = base_g,
            .roofline_us = roof_us,
            .state = .discovered,
            .space_size = exp.countReachable(key, rows, st.policy.allow_sk),
            .rng_state = (@as(u64, id) *% 0x9e3779b97f4a7c15) ^ 0x517cc1b727220a95,
        };
        _ = rec.visited.insert(base_g);
        rec.setRole(pol.inferRole(key));
        st.shapes[idx] = rec;
        is_new.* = true;
        var lbuf: [64]u8 = undefined;
        var dbuf: [48]u8 = undefined;
        var mbuf: [160]u8 = undefined;
        const msg = std.fmt.bufPrint(&mbuf, "Discovered hot {s} weight read ({d}x{d}, {d:.1} MB, roofline {d:.1} us)", .{ rec.role(), key.n, key.k, @as(f64, @floatFromInt(wb)) / 1e6, roof_us }) catch "Discovered shape";
        st.pushEventLocked(.discovered, rec.id, key.formatLabel(&lbuf), base_g.formatDna(&dbuf), 0, 0, 0, 0, true, msg);
        return idx;
    }

    pub fn pushEventLocked(st: *State, kind: EventKind, shape_id: u32, lbl: []const u8, dna: []const u8, compile_ms: f64, base_us: f64, cand_us: f64, gain_pct: f64, bit_exact: bool, msg: []const u8) void {
        st.pushEventDonorLocked(kind, shape_id, 0, lbl, dna, compile_ms, base_us, cand_us, gain_pct, bit_exact, msg);
    }

    pub fn pushEventDonorLocked(st: *State, kind: EventKind, shape_id: u32, donor_id: u32, lbl: []const u8, dna: []const u8, compile_ms: f64, base_us: f64, cand_us: f64, gain_pct: f64, bit_exact: bool, msg: []const u8) void {
        var ev: Event = .{
            .seq = st.next_seq,
            .ts_ms = nowMs(st.io),
            .kind = kind,
            .shape_id = shape_id,
            .donor_id = donor_id,
            .compile_ms = compile_ms,
            .baseline_us = base_us,
            .candidate_us = cand_us,
            .gain_pct = gain_pct,
            .bit_exact = bit_exact,
        };
        st.next_seq += 1;
        pol.copyTrunc(&ev.label_buf, &ev.label_len, lbl);
        pol.copyTrunc(&ev.dna_buf, &ev.dna_len, dna);
        pol.copyTrunc(&ev.msg_buf, &ev.msg_len, msg);
        st.events[st.event_head] = ev;
        st.event_head = (st.event_head + 1) % max_events;
        if (st.event_count < max_events) st.event_count += 1;
    }

    pub fn recordSpeed(st: *State, decode_tps: f64, prefill_tps: f64) void {
        st.mutex.lockUncancelable(st.io);
        defer st.mutex.unlock(st.io);
        if (decode_tps > 0) {
            if (st.baseline_decode_tps == 0) st.baseline_decode_tps = decode_tps;
            st.latest_decode_tps = decode_tps;
            if (decode_tps > st.peak_decode_tps) st.peak_decode_tps = decode_tps;
        }
        if (prefill_tps > 0) {
            if (st.baseline_prefill_tps == 0) st.baseline_prefill_tps = prefill_tps;
            st.latest_prefill_tps = prefill_tps;
            if (prefill_tps > st.peak_prefill_tps) st.peak_prefill_tps = prefill_tps;
        }
        var evolved: u32 = 0;
        for (st.shapes[0..st.shape_count]) |s| if (s.promotions > 0) {
            evolved += 1;
        };
        const pt: SpeedPoint = .{
            .ts_ms = nowMs(st.io),
            .decode_tps = decode_tps,
            .prefill_tps = prefill_tps,
            .evolved_shapes = evolved,
            .mode = st.currentMode(),
        };
        if (prefill_tps > 0) {
            st.prefill_speed[st.prefill_head] = pt;
            st.prefill_head = (st.prefill_head + 1) % max_prefill_points;
            if (st.prefill_count < max_prefill_points) st.prefill_count += 1;
        }
        if (decode_tps > 0) {
            st.speed[st.speed_head] = pt;
            st.speed_head = (st.speed_head + 1) % max_speed_points;
            if (st.speed_count < max_speed_points) st.speed_count += 1;
        }
    }

    pub fn saveCacheLocked(st: *State) void {
        const path = st.cache_path orelse return;
        if (std.fs.path.dirname(path)) |dir| {
            std.Io.Dir.cwd().createDirPath(st.io, dir) catch {};
        }
        var out: std.Io.Writer.Allocating = .init(st.gpa);
        defer out.deinit();
        if (st.policy.commit_every != st.policy.commit_baseline) {
            fg.writePolicyLine(&out.writer, .{ .commit_every = st.policy.commit_every, .gain_pct = st.policy.commit_gain_pct }) catch {};
        }
        for (st.shapes[0..st.shape_count]) |s| {
            if (s.promotions == 0 and s.active_genome.eql(s.baseline_genome)) continue;
            fg.writeCacheLine(&out.writer, .{
                .key = s.key,
                .genome = s.active_genome,
                .baseline_us = s.baseline_us,
                .evolved_us = s.active_us,
                .gain_pct = s.gain_pct,
                .bit_exact = s.bit_exact,
            }) catch continue;
        }
        std.Io.Dir.cwd().writeFile(st.io, .{ .sub_path = path, .data = out.written() }) catch {};
    }

    pub fn loadCache(st: *State, out: []fg.CacheEntry, policy_out: *?fg.PolicyCache) usize {
        policy_out.* = null;
        const path = st.cache_path orelse return 0;
        const suggestions = @import("transfer.zig");
        const data = std.Io.Dir.cwd().readFileAlloc(st.io, path, st.gpa, .limited(2 << 20)) catch |err| switch (err) {
            error.FileNotFound => return suggestions.load(st.gpa, st.io, path, out, 0),
            else => return 0,
        };
        defer st.gpa.free(data);
        var count: usize = 0;
        var lines = std.mem.splitScalar(u8, data, '\n');
        while (lines.next()) |line| {
            if (fg.parsePolicyLine(line)) |p| {
                policy_out.* = p;
                continue;
            }
            if (count >= @min(max_shapes, out.len)) continue;
            if (fg.parseCacheLine(line)) |entry| {
                if (entry.genome.isValid(entry.key, st.policy.allow_sk)) {
                    out[count] = entry;
                    count += 1;
                }
            }
        }
        return suggestions.load(st.gpa, st.io, path, out, count);
    }

    pub fn deleteCacheFile(st: *State) void {
        const path = st.cache_path orelse return;
        std.Io.Dir.cwd().deleteFile(st.io, path) catch {};
    }

    /// Renders full JSON telemetry for GET /v1/myelin/status.
    pub fn renderStatusJson(st: *State, a: Allocator) ![]u8 {
        return js.renderStatusJson(st, a);
    }

    pub fn copySourceJson(st: *State, a: Allocator, shape_id: u32) !?[]u8 {
        return js.copySourceJson(st, a, shape_id);
    }

    pub fn resetLocked(st: *State, clear_disk: bool) void {
        for (st.shapes[0..st.shape_count]) |*s| {
            if (s.active_source) |src| st.gpa.free(src);
            s.active_source = null;
            s.active_genome = s.baseline_genome;
            s.elites = @splat(.{});
            s.lineage_len = 0;
            s.active_us = s.baseline_us;
            s.active_max_threads = s.base_max_threads;
            s.active_tgem_bytes = s.base_tgem_bytes;
            s.gain_pct = 0;
            s.bit_exact = true;
            s.state = .discovered;
            s.stage = 0;
            s.generation = 1;
            s.visited.reset();
            _ = s.visited.insert(s.baseline_genome);
            s.space_size = exp.countReachable(s.key, s.last_rows, st.policy.allow_sk);
            s.cand_cursor = 0;
            s.transfer_cursor = 0;
            s.candidates_tested = 0;
            s.promotions = 0;
            s.code_sha256 = @splat('0');
            s.tx_id = 0;
            s.witness_calls = 0;
            s.journal_depth = 0;
            s.custom = false;
            s.custom_label_len = 0;
        }
        st.hall.reset();
        st.policy.commit_every = st.policy.commit_baseline;
        st.policy.commit_gain_pct = 0;
        st.policy.commit_tested = 0;
        st.policy.cache_hits = 0;
        st.total_compiled = 0;
        st.total_promoted = 0;
        st.total_rejected = 0;
        st.total_transfers = 0;
        st.total_breeds = 0;
        st.total_forage_wins = 0;
        st.max_generation = 1;
        st.total_exact_checks = 0;
        st.total_exact_passes = 0;
        if (clear_disk) st.deleteCacheFile();
        const msg = if (clear_disk) "Reset all myelinated kernels and cleared disk cache" else "Reset all myelinated kernels back to baseline";
        st.setActivityLocked(msg);
        st.pushEventLocked(.reset, 0, "runtime", "BASELINE", 0, 0, 0, 0, true, msg);
    }

    pub fn eventsSince(st: *State, after_seq: u64, out: []Event) usize {
        st.mutex.lockUncancelable(st.io);
        defer st.mutex.unlock(st.io);
        var n: usize = 0;
        const ev_start = if (st.event_count < max_events) 0 else st.event_head;
        for (0..st.event_count) |k| {
            const ev = st.events[(ev_start + k) % max_events];
            if (ev.seq > after_seq and n < out.len) {
                out[n] = ev;
                n += 1;
            }
        }
        return n;
    }

    pub fn renderEventsSse(st: *State, a: Allocator, after_seq: u64, last_seq: *u64) Allocator.Error![]u8 {
        return js.renderEventsSse(st, a, after_seq, last_seq);
    }
};

pub fn nowMs(io: std.Io) i64 {
    return @intCast(@divTrunc(std.Io.Clock.real.now(io).toNanoseconds(), std.time.ns_per_ms));
}
