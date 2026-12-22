//! Autonomous Day-0 Metal kernel autotuner: hardware cache, nearest-shape transfer, and evolution.
const std = @import("std");
const platform = @import("sys");
const open = @import("open_kernels.zig");
const cg = @import("day0_codegen.zig");
const sweep = @import("day0_tuner_sweep.zig");
const Allocator = std.mem.Allocator;

pub const CandidateOrigin = sweep.CandidateOrigin;
pub const SuggestedCandidate = sweep.SuggestedCandidate;
const targetHeat = sweep.targetHeat;
const pushUnique = sweep.pushUnique;
const appendCuratedSweep = sweep.appendCuratedSweep;
const appendMutations = sweep.appendMutations;

pub const max_cache_entries = 256;
pub const max_tested_per_target = 64;

pub const fast_idle_ns: i64 = 250_000_000;
pub const mutate_idle_ns: i64 = 900_000_000;
pub const mutate_cadence_ns: i64 = 350_000_000;

pub const CacheEntry = struct {
    kind: open.OpenKind,
    k: u32,
    n: u32,
    bits: u8 = 0,
    group: u16 = 0,
    genome: cg.Day0Genome,
    base_us: f64 = 0,
    best_us: f64 = 0,
    gain_pct: f64 = 0,
    bit_exact: bool = true,
};

pub const TargetSnapshot = struct {
    idx: usize,
    id: u32,
    key: open.OpenKey,
    calls: u64,
    has_baseline: bool,
    evolved: bool,
    custom: bool,
};

pub const NextDay0Job = struct {
    target_idx: usize,
    target_id: u32,
    key: open.OpenKey,
    genome: cg.Day0Genome,
    origin: CandidateOrigin,
    reset_epoch: u64 = 0,
};

pub const ReadyDay0Candidate = struct {
    target_idx: usize,
    target_id: u32,
    key: open.OpenKey,
    genome: cg.Day0Genome,
    origin: CandidateOrigin,
    reset_epoch: u64 = 0,
    compiled: open.OpenCompileResult,

    pub fn deinit(r: *ReadyDay0Candidate, gpa: Allocator) void {
        r.compiled.pipe.deinit();
        gpa.free(r.compiled.source_owned);
    }
};

const TargetState = struct {
    initialized: bool = false,
    key: open.OpenKey = .{ .kind = .day0_gemv, .k = 0, .n = 0, .xs = false },
    tested: [max_tested_per_target]cg.Day0Genome = undefined,
    tested_len: usize = 0,
    best_genome: ?cg.Day0Genome = null,
    base_us: f64 = 0,
    best_us: f64 = 0,
    promotions: u32 = 0,
    sweep_done: bool = false,
    converged: bool = false,

    fn resetFor(self: *TargetState, key: open.OpenKey) void {
        self.* = .{ .initialized = true, .key = key };
    }

    fn hasTested(self: *const TargetState, g: cg.Day0Genome) bool {
        for (self.tested[0..self.tested_len]) |t| if (t.eql(g)) return true;
        return false;
    }

    fn markTested(self: *TargetState, g: cg.Day0Genome) void {
        if (self.hasTested(g)) return;
        if (self.tested_len < max_tested_per_target) {
            self.tested[self.tested_len] = g;
            self.tested_len += 1;
        }
    }
};

/// Canonicalize quant `(bits, group)` on an `OpenKey` for cache lookups and cross-model matching.
pub fn canonicalKey(key: open.OpenKey) open.OpenKey {
    var out = key;
    switch (key.kind) {
        .day0_qmv, .day0_qmv_gate_up, .day0_qmm => {
            out.bits = if (key.bits > 0) key.bits else if (key.xs) 4 else 8;
            out.group = if (key.group > 0) key.group else 64;
            out.xs = (out.bits == 4);
        },
        else => {
            out.bits = 0;
            out.group = 0;
            out.xs = false;
        },
    }
    return out;
}

/// Converts a hardware chip name like `"Apple M5 Max"` into a filesystem-safe slug `"apple-m5-max"`.
pub fn chipSlug(chip_name: []const u8, buf: []u8) []const u8 {
    var len: usize = 0;
    var prev_dash = true;
    for (chip_name) |ch| {
        if (len >= buf.len) break;
        if (std.ascii.isAlphanumeric(ch)) {
            buf[len] = std.ascii.toLower(ch);
            len += 1;
            prev_dash = false;
        } else if (!prev_dash) {
            buf[len] = '-';
            len += 1;
            prev_dash = true;
        }
    }
    while (len > 0 and buf[len - 1] == '-') len -= 1;
    if (len == 0) {
        const fb = "unknown";
        const n = @min(fb.len, buf.len);
        @memcpy(buf[0..n], fb[0..n]);
        return buf[0..n];
    }
    return buf[0..len];
}

/// Returns a 16-hex-char SHA-256 identity hash for `model_dir` so concurrent models never share one cache file.
pub fn modelIdentityHash(model_dir: []const u8) [16]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("tensorfold-day0-model-v1\n");
    h.update(std.mem.trimEnd(u8, model_dir, "/\\"));
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest[0..8], .lower);
}

/// Derives `<cache_dir>/day0-<chip_slug>-<model_hash>.myelin` from Myelin's `cache_path`, or null when disabled.
pub fn cachePathFromBase(gpa: Allocator, base_cache_path: ?[]const u8, chip_name: []const u8, model_dir: []const u8) !?[]u8 {
    const cp = base_cache_path orelse return null;
    if (cp.len == 0) return null;
    const dir = std.mem.trimEnd(u8, std.fs.path.dirname(cp) orelse ".", "/");
    var slug_buf: [64]u8 = undefined;
    const slug = chipSlug(chip_name, &slug_buf);
    const mhash = modelIdentityHash(model_dir);
    return try std.fmt.allocPrint(gpa, "{s}/day0-{s}-{s}.myelin", .{ dir, slug, mhash });
}

/// Serializes one Day-0 cache winner in the human-readable `d1` text line format.
pub fn writeCacheLine(writer: anytype, e: CacheEntry) !void {
    try writer.print(
        "d1 {d} {d} {d} {d} {d} | {d} {d} {d} {d} {d} {d} {d} | {d:.3} {d:.3} {d:.2} {d}\n",
        .{
            @backingInt(e.kind),
            e.k,
            e.n,
            e.bits,
            e.group,
            e.genome.sgs_per_tg,
            e.genome.cols_per_sg,
            e.genome.unroll,
            @intFromBool(e.genome.tg_x_cache),
            e.genome.tile_m,
            e.genome.tile_n,
            e.genome.vec_load,
            e.base_us,
            e.best_us,
            e.gain_pct,
            @intFromBool(e.bit_exact),
        },
    );
}

/// Parses one `d1` line from a hardware-keyed Day-0 cache file; returns null on malformed or non-Day-0 lines.
pub fn parseCacheLine(line: []const u8) ?CacheEntry {
    const trimmed = std.mem.trim(u8, line, " \t\r\n");
    if (!std.mem.startsWith(u8, trimmed, "d1 ")) return null;
    var it = std.mem.tokenizeAny(u8, trimmed[3..], " |");
    const kind_u8 = parseInt(u8, it.next()) orelse return null;
    const kind = std.enums.fromInt(open.OpenKind, kind_u8) orelse return null;
    if (!kind.isDay0()) return null;
    const k = parseInt(u32, it.next()) orelse return null;
    const n = parseInt(u32, it.next()) orelse return null;
    const bits = parseInt(u8, it.next()) orelse return null;
    const group = parseInt(u16, it.next()) orelse return null;
    const sgs = parseInt(u8, it.next()) orelse return null;
    const cols = parseInt(u8, it.next()) orelse return null;
    const unroll = parseInt(u8, it.next()) orelse return null;
    const tg_x_cache = (parseInt(u8, it.next()) orelse return null) != 0;
    const tile_m = parseInt(u8, it.next()) orelse return null;
    const tile_n = parseInt(u8, it.next()) orelse return null;
    const vec_load = parseInt(u8, it.next()) orelse return null;
    const base_us = parseFloat(it.next()) orelse return null;
    const best_us = parseFloat(it.next()) orelse return null;
    const gain_pct = parseFloat(it.next()) orelse return null;
    const bit_exact = (parseInt(u8, it.next()) orelse return null) != 0;
    if (!std.math.isFinite(base_us) or !std.math.isFinite(best_us) or !std.math.isFinite(gain_pct)) return null;
    return .{
        .kind = kind,
        .k = k,
        .n = n,
        .bits = bits,
        .group = group,
        .genome = .{
            .sgs_per_tg = sgs,
            .cols_per_sg = cols,
            .unroll = unroll,
            .tg_x_cache = tg_x_cache,
            .tile_m = tile_m,
            .tile_n = tile_n,
            .vec_load = vec_load,
        },
        .base_us = base_us,
        .best_us = best_us,
        .gain_pct = gain_pct,
        .bit_exact = bit_exact,
    };
}

fn parseInt(comptime T: type, tok: ?[]const u8) ?T {
    return std.fmt.parseInt(T, tok orelse return null, 10) catch null;
}

fn parseFloat(tok: ?[]const u8) ?f64 {
    return std.fmt.parseFloat(f64, tok orelse return null) catch null;
}

/// Autonomous Day-0 schedule search engine with hardware-keyed cache and cross-model nearest-shape transfer.
pub const Day0Tuner = struct {
    mutex: std.Io.Mutex = .init,
    cache_path: ?[]u8 = null,
    cache: [max_cache_entries]CacheEntry = undefined,
    cache_count: usize = 0,
    targets: [open.max_open_kernels]TargetState = @splat(.{}),
    last_mutate_ns: i64 = 0,

    pub fn init(gpa: Allocator, io: std.Io, base_cache_path: ?[]const u8, chip_name: []const u8, model_dir: []const u8) Day0Tuner {
        var self: Day0Tuner = .{};
        self.cache_path = cachePathFromBase(gpa, base_cache_path, chip_name, model_dir) catch null;
        _ = self.loadCache(gpa, io);
        return self;
    }

    pub fn initWithPath(gpa: Allocator, io: std.Io, exact_cache_path: ?[]const u8) Day0Tuner {
        var self: Day0Tuner = .{};
        self.cache_path = if (exact_cache_path) |p| gpa.dupe(u8, p) catch null else null;
        _ = self.loadCache(gpa, io);
        return self;
    }

    pub fn deinit(self: *Day0Tuner, gpa: Allocator) void {
        if (self.cache_path) |p| gpa.free(p);
        self.cache_path = null;
        self.cache_count = 0;
    }

    /// Loads all previously discovered Day-0 winners for this chip from disk.
    pub fn loadCache(self: *Day0Tuner, gpa: Allocator, io: std.Io) usize {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const path = self.cache_path orelse return 0;
        const data = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(2 << 20)) catch return 0;
        defer gpa.free(data);
        var loaded: usize = 0;
        var lines = std.mem.splitScalar(u8, data, '\n');
        while (lines.next()) |line| {
            const entry = parseCacheLine(line) orelse continue;
            if (!entry.bit_exact) continue;
            self.upsertCacheLocked(entry);
            loaded += 1;
        }
        return loaded;
    }

    /// Atomically persists the hardware-keyed Day-0 cache to disk via temp file + rename.
    pub fn saveCache(self: *Day0Tuner, gpa: Allocator, io: std.Io) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.saveCacheLocked(gpa, io);
    }

    fn saveCacheLocked(self: *const Day0Tuner, gpa: Allocator, io: std.Io) void {
        const path = self.cache_path orelse return;
        if (std.fs.path.dirname(path)) |dir| {
            std.Io.Dir.cwd().createDirPath(io, dir) catch {};
        }
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        for (self.cache[0..self.cache_count]) |entry| {
            writeCacheLine(&out.writer, entry) catch continue;
        }
        platform.atomic_file.replace(gpa, path, &.{out.written()}) catch {};
    }

    pub fn upsertCache(self: *Day0Tuner, io: std.Io, entry: CacheEntry) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.upsertCacheLocked(entry);
    }

    fn upsertCacheLocked(self: *Day0Tuner, raw_entry: CacheEntry) void {
        const ck = canonicalKey(.{
            .kind = raw_entry.kind,
            .k = raw_entry.k,
            .n = raw_entry.n,
            .xs = raw_entry.bits == 4,
            .bits = raw_entry.bits,
            .group = raw_entry.group,
        });
        var entry = raw_entry;
        entry.bits = ck.bits;
        entry.group = ck.group;
        for (self.cache[0..self.cache_count]) |*ex| {
            if (ex.kind == entry.kind and ex.k == entry.k and ex.n == entry.n and ex.bits == entry.bits and ex.group == entry.group) {
                ex.* = entry;
                return;
            }
        }
        if (self.cache_count < max_cache_entries) {
            self.cache[self.cache_count] = entry;
            self.cache_count += 1;
        } else {
            // Evict lowest-gain entry when full
            var worst: usize = 0;
            for (1..self.cache_count) |i| {
                if (self.cache[i].gain_pct < self.cache[worst].gain_pct) worst = i;
            }
            if (entry.gain_pct >= self.cache[worst].gain_pct) self.cache[worst] = entry;
        }
    }

    /// Prioritized candidate genomes: exact cache, top-3 chip transfers, curated sweep, and mutations.
    pub fn suggestGenomes(
        self: *const Day0Tuner,
        raw_key: open.OpenKey,
        best: ?cg.Day0Genome,
        has_tensor_units: bool,
        include_mutations: bool,
        out: []SuggestedCandidate,
    ) usize {
        const key = canonicalKey(raw_key);
        if (!key.kind.isDay0()) return 0;
        var count: usize = 0;

        // 1. Exact cache match FIRST
        for (self.cache[0..self.cache_count]) |e| {
            if (e.kind == key.kind and e.k == key.k and e.n == key.n and e.bits == key.bits and e.group == key.group and e.bit_exact) {
                count = pushUnique(out, count, .{ .genome = e.genome, .origin = .cache }, key, has_tensor_units);
                break;
            }
        }

        // 2. Top-3 nearest-shape cross-model transfer matches (same kind, bits, group)
        const Match = struct { dist: f64, gain: f64, genome: cg.Day0Genome };
        var matches: [max_cache_entries]Match = undefined;
        var mcount: usize = 0;
        const kf: f64 = @floatFromInt(@max(key.k, 1));
        const nf: f64 = @floatFromInt(@max(key.n, 1));
        for (self.cache[0..self.cache_count]) |e| {
            if (e.kind != key.kind or e.bits != key.bits or e.group != key.group) continue;
            if (e.k == key.k and e.n == key.n) continue;
            if (!e.bit_exact or e.gain_pct <= 0) continue;
            if (!e.genome.isValid(key, has_tensor_units)) continue;
            const ekf: f64 = @floatFromInt(@max(e.k, 1));
            const enf: f64 = @floatFromInt(@max(e.n, 1));
            const dist = @abs(@log(kf / ekf)) + @abs(@log(nf / enf));
            matches[mcount] = .{ .dist = dist, .gain = e.gain_pct, .genome = e.genome };
            mcount += 1;
        }
        if (mcount > 1) {
            std.mem.sort(Match, matches[0..mcount], {}, struct {
                fn lessThan(_: void, a: Match, b: Match) bool {
                    if (@abs(a.dist - b.dist) > 1e-9) return a.dist < b.dist;
                    return a.gain > b.gain;
                }
            }.lessThan);
        }
        var transfer_added: usize = 0;
        for (matches[0..mcount]) |m| {
            if (transfer_added >= 3) break;
            const before = count;
            count = pushUnique(out, count, .{ .genome = m.genome, .origin = .transfer }, key, has_tensor_units);
            if (count > before) transfer_added += 1;
        }

        // 3. Curated structured sweep per OpenKind
        count = appendCuratedSweep(out, count, key, has_tensor_units);

        // 4. Evolutionary 1-2 gene mutations around current champion (continuous mode)
        if (include_mutations) {
            if (best) |champ| {
                count = appendMutations(out, count, key, champ, has_tensor_units);
            }
        }
        return count;
    }

    /// Selects the highest-priority Day-0 target and next untried genome for off-thread compilation.
    pub fn pickNextJob(
        self: *Day0Tuner,
        io: std.Io,
        snapshots: []const TargetSnapshot,
        has_tensor_units: bool,
        continuous: bool,
        paused: bool,
        baseline_mode: bool,
        force_step: bool,
        now_ns: i64,
        last_infer_ns: i64,
    ) ?NextDay0Job {
        if (paused or baseline_mode or snapshots.len == 0) return null;
        if (!force_step and last_infer_ns > 0 and now_ns - last_infer_ns < fast_idle_ns) return null;

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        const allow_mutate = continuous and (force_step or
            ((last_infer_ns == 0 or now_ns - last_infer_ns >= mutate_idle_ns) and
                (self.last_mutate_ns == 0 or now_ns - self.last_mutate_ns >= mutate_cadence_ns)));

        var best_snap: ?TargetSnapshot = null;
        var best_cand: ?SuggestedCandidate = null;
        var best_score: f64 = -1.0;

        for (snapshots) |snap| {
            if (snap.idx >= open.max_open_kernels) continue;
            if (!snap.key.kind.isDay0() or !snap.has_baseline or snap.custom) continue;
            const ckey = canonicalKey(snap.key);
            const ts = &self.targets[snap.idx];
            if (!ts.initialized or !std.meta.eql(ts.key, ckey)) {
                ts.resetFor(ckey);
            }
            if (ts.converged and !allow_mutate) continue;

            var cands: [64]SuggestedCandidate = undefined;
            const n_cands = self.suggestGenomes(ckey, ts.best_genome, has_tensor_units, allow_mutate, &cands);
            var next_cand: ?SuggestedCandidate = null;
            for (cands[0..n_cands]) |c| {
                if (!ts.hasTested(c.genome)) {
                    next_cand = c;
                    break;
                }
            }
            if (next_cand == null) {
                ts.sweep_done = true;
                if (allow_mutate or !continuous or ts.best_genome == null) ts.converged = true;
                continue;
            }
            const cand = next_cand.?;
            if (cand.origin == .mutate and !allow_mutate) {
                ts.sweep_done = true;
                continue;
            }
            const prio_bonus: f64 = switch (cand.origin) {
                .cache => 1000.0,
                .transfer => 100.0,
                .sweep => 10.0,
                .mutate => 1.0,
            };
            const score = targetHeat(ckey, snap.calls) * prio_bonus;
            if (score > best_score) {
                best_score = score;
                best_snap = snap;
                best_cand = cand;
            }
        }

        if (best_snap) |snap| {
            const cand = best_cand.?;
            const ts = &self.targets[snap.idx];
            ts.markTested(cand.genome);
            if (cand.origin == .mutate) self.last_mutate_ns = now_ns;
            return .{
                .target_idx = snap.idx,
                .target_id = snap.id,
                .key = snap.key,
                .genome = cand.genome,
                .origin = cand.origin,
            };
        }
        return null;
    }

    /// Records a verified, promoted Day-0 winner into target state, in-memory cache, and disk cache.
    pub fn recordPromotion(
        self: *Day0Tuner,
        gpa: Allocator,
        io: std.Io,
        target_idx: usize,
        raw_key: open.OpenKey,
        genome: cg.Day0Genome,
        base_us: f64,
        active_us: f64,
        gain_pct: f64,
        bit_exact: bool,
    ) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const key = canonicalKey(raw_key);
        if (target_idx < open.max_open_kernels) {
            const ts = &self.targets[target_idx];
            if (!ts.initialized or !std.meta.eql(ts.key, key)) ts.resetFor(key);
            ts.markTested(genome);
            ts.best_genome = genome;
            if (ts.base_us == 0 and base_us > 0) ts.base_us = base_us;
            ts.best_us = active_us;
            ts.promotions += 1;
            ts.converged = false; // new champion enables fresh neighborhood mutations if continuous
        }
        if (bit_exact and active_us > 0) {
            const ref_base = if (target_idx < open.max_open_kernels and self.targets[target_idx].base_us > 0) self.targets[target_idx].base_us else base_us;
            const total_gain = if (ref_base > 0) (ref_base - active_us) / ref_base * 100.0 else gain_pct;
            self.upsertCacheLocked(.{
                .kind = key.kind,
                .k = key.k,
                .n = key.n,
                .bits = key.bits,
                .group = key.group,
                .genome = genome,
                .base_us = ref_base,
                .best_us = active_us,
                .gain_pct = total_gain,
                .bit_exact = true,
            });
            self.saveCacheLocked(gpa, io);
        }
    }

    /// Reopens converged targets for another pass when the user clicks Trigger Step.
    pub fn reopenForStep(self: *Day0Tuner, io: std.Io) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        for (&self.targets) |*ts| {
            if (ts.initialized) ts.converged = false;
        }
    }

    /// Resets per-target search state and optionally clears persisted Day-0 hardware cache.
    pub fn reset(self: *Day0Tuner, io: std.Io, clear_disk: bool) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.targets = @splat(.{});
        self.last_mutate_ns = 0;
        if (clear_disk) {
            self.cache_count = 0;
            if (self.cache_path) |path| {
                std.Io.Dir.cwd().deleteFile(io, path) catch {};
            }
        }
    }

    pub fn cacheCount(self: *Day0Tuner, io: std.Io) usize {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.cache_count;
    }
};
