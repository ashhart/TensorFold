//! First-boot schedule tuner: times safe tile schedules inside a hard budget and locks only a bit-exact winner.

const std = @import("std");
const env = @import("../env_seam/root.zig");
const fp = @import("../autotune/fingerprint.zig");
const gate = @import("../autotune/verify_gate.zig");
const gainBps = @import("../autotune/governor.zig").gainBps;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// The most wall-clock time one server start spends here; a caller can ask for less, never more.
pub const hard_budget_ns = 2_000 * std.time.ns_per_ms;
/// The least latency drop worth leaving the stock schedule for, in basis points.
pub const min_gain_bps: u32 = 200;
/// Output columns one tile covers.
const tile_columns = 32;
/// A candidate's launches: one to warm up, then stock, candidate, candidate, stock.
const launches = 5;

/// The chip a schedule is measured on: its identity, and the limits one thread group must fit.
pub const ChipProfile = struct {
    identity: fp.HardwareFingerprint,
    max_group_threads: u32,
    group_memory_bytes: u32,
};

/// One compiled kernel; the digest covers its source text and its compile flags.
pub const MegakernelKey = struct {
    name: []const u8,
    source_sha256: [32]u8,
    /// Threads and memory one group takes at the stock schedule; a schedule multiplies them.
    group_threads: u32,
    group_bytes: u32,
};

/// Everything a schedule's speed and bits depend on, so all of it is the cache key.
pub const Target = struct {
    chip: ChipProfile,
    kernel: MegakernelKey,
    hidden: u32,
    ffn: u32,
    /// Routed experts; 0 or 1 is a dense layer.
    experts: u32,

    /// SHA-256 over every field; raise the version when the candidate list or its order changes.
    pub fn digest(self: Target) fp.Error!gate.Digest {
        const c = self.chip;
        const k = self.kernel;
        try fp.checkField(k.name);
        const sizes = [_]u32{ self.hidden, self.ffn, c.max_group_threads, c.group_memory_bytes, k.group_threads, k.group_bytes };
        for (sizes) |n| if (n == 0) return error.ZeroCount;
        const identity = try c.identity.hwHash();
        var h = Sha256.init(.{});
        h.update("tensorfold.fluid.instant_tune.v1");
        h.update(&identity);
        h.update(&k.source_sha256);
        for (sizes ++ [_]u32{self.experts}) |n| {
            var word: [4]u8 = undefined;
            std.mem.writeInt(u32, &word, n, .little);
            h.update(&word);
        }
        h.update(k.name);
        return h.finalResult();
    }
};

/// How one thread group walks the output tiles: which words it computes, never the order a word is summed in.
pub const Schedule = struct {
    /// 16-row blocks one group computes from one read of its weights.
    row_mult: u8 = 1,
    /// Output tiles one group computes side by side.
    tile_mult: u8 = 1,
    /// SIMD groups sharing a group's row blocks; each takes whole blocks.
    sg_m: u8 = 1,
    /// Routed rows that share one read of an expert's weights.
    expert_rows: u8 = 1,

    /// How many axes leave the stock schedule.
    fn moves(s: Schedule) usize {
        return @as(usize, @intFromBool(s.row_mult > 1)) + @intFromBool(s.tile_mult > 1) +
            @intFromBool(s.sg_m > 1) + @intFromBool(s.expert_rows > 1);
    }
};

const row_mults = [_]u8{ 4, 2, 1 };
const tile_mults = [_]u8{ 2, 1 };
const sg_counts = [_]u8{ 4, 2, 1 };
const expert_shares = [_]u8{ 8, 4, 2, 1 };
pub const max_candidates = row_mults.len * tile_mults.len * sg_counts.len * expert_shares.len;

/// Every schedule the target can run except stock, always in one order: single-axis moves first, as time may end.
pub fn candidates(target: Target, out: *[max_candidates]Schedule) []const Schedule {
    var n: usize = 0;
    for (1..5) |moved| for (row_mults) |r| for (tile_mults) |c| for (sg_counts) |g| for (expert_shares) |e| {
        const s: Schedule = .{ .row_mult = r, .tile_mult = c, .sg_m = g, .expert_rows = e };
        if (s.moves() != moved or !fits(target, s)) continue;
        out[n] = s;
        n += 1;
    };
    return out[0..n];
}

/// Whole blocks per SIMD group, whole tiles across both widths, and a group inside the chip's limits.
fn fits(t: Target, s: Schedule) bool {
    if (s.row_mult % s.sg_m != 0) return false;
    if (s.expert_rows > 1 and t.experts < 2) return false;
    const columns = tile_columns * @as(u32, s.tile_mult);
    if (s.tile_mult > 1 and (t.hidden % columns != 0 or t.ffn % columns != 0)) return false;
    const threads = @as(u64, t.kernel.group_threads) * s.sg_m;
    const bytes = @as(u64, t.kernel.group_bytes) * s.row_mult * s.tile_mult * s.expert_rows;
    return threads <= t.chip.max_group_threads and bytes <= t.chip.group_memory_bytes;
}

/// The kernel's output as the host sees it: exactly the words one launch writes, no padding.
pub const Output = union(gate.LogitFormat) {
    f32: []u32,
    bf16: []u16,

    /// A NaN in every word, so a word the next launch skips fails instead of passing as the last launch's answer.
    fn poison(self: Output) void {
        switch (self) {
            .f32 => |w| @memset(w, 0x7fa5_a5a5),
            .bf16 => |w| @memset(w, 0x7fa5),
        }
    }

    fn words(self: Output) gate.Logits {
        return switch (self) {
            .f32 => |w| .{ .f32 = w },
            .bf16 => |w| .{ .bf16 = w },
        };
    }

    /// Empty, or one value throughout, as a zero input gives: every schedule would match it.
    fn flat(self: Output) bool {
        return switch (self) {
            inline else => |w| w.len == 0 or std.mem.allEqual(@TypeOf(w[0]), w, w[0]),
        };
    }
};

pub const ProbeError = error{ Unsupported, TimedOut, ProbeFailed };
const RunError = ProbeError || error{ Inexact, BadOracle };
pub const Error = RunError || fp.Error;

/// One kernel on one device with a fixed input. Calls block, keep to `budget_ns` and leave nothing running.
pub const Probe = struct {
    ctx: *anyopaque,
    output: Output,
    vtable: *const VTable,

    pub const VTable = struct {
        /// Builds the kernel at a schedule; it stays built, stock included, until the tune ends.
        prepare: *const fn (ctx: *anyopaque, s: Schedule, budget_ns: u64) ProbeError!void,
        /// One launch that starts from `output`'s bytes and leaves its result there; returns device nanoseconds.
        run: *const fn (ctx: *anyopaque, s: Schedule, budget_ns: u64) ProbeError!u64,
    };
};

/// One server start's tuning time; every kernel the start tunes draws on the same deadline.
pub const Budget = struct {
    clock: env.Clock,
    deadline: i96,

    pub fn start(clock: env.Clock, budget_ns: u64) Budget {
        return .{ .clock = clock, .deadline = clock.nowNs() +| @min(budget_ns, hard_budget_ns) };
    }

    /// Asked before and after every device call, so a late result is never used.
    fn left(self: Budget) error{TimedOut}!u64 {
        const ns = std.math.cast(u64, self.deadline -| self.clock.nowNs()) orelse 0;
        return if (ns == 0) error.TimedOut else ns;
    }
};

/// One kernel's probing: the stock schedule's bits, and the slowest calls so far to price the next candidate.
const Session = struct {
    probe: Probe,
    budget: Budget,
    oracle: gate.Digest = undefined,
    slowest_prepare: u64 = 0,
    slowest_launch: u64 = 0,

    const Shot = struct { ns: u64, bits: gate.Digest };

    fn prepare(self: *Session, s: Schedule) ProbeError!void {
        const before = try self.budget.left();
        const built = self.probe.vtable.prepare(self.probe.ctx, s, before);
        const after = try self.budget.left();
        self.slowest_prepare = @max(self.slowest_prepare, before -| after);
        return built;
    }

    /// One launch over poisoned storage; a word left unwritten or not finite is `Inexact`.
    fn launch(self: *Session, s: Schedule) RunError!Shot {
        const before = try self.budget.left();
        self.probe.output.poison();
        const ran = self.probe.vtable.run(self.probe.ctx, s, before);
        const words = self.probe.output.words();
        const bits = gate.logitDigest(words);
        const after = try self.budget.left();
        self.slowest_launch = @max(self.slowest_launch, before -| after);
        const ns = try ran;
        if (ns == 0) return error.ProbeFailed;
        if (gate.hasNonFinite(words)) return error.Inexact;
        return .{ .ns = ns, .bits = bits };
    }

    /// The stock schedule's bits, refused when a word is missing or when every word is the same.
    fn takeOracle(self: *Session) RunError!void {
        try self.prepare(.{});
        const shot = self.launch(.{}) catch |e| return if (e == error.Inexact) error.BadOracle else e;
        if (self.probe.output.flat()) return error.BadOracle;
        self.oracle = shot.bits;
    }

    /// One launch that must repeat the oracle in every bit.
    fn exact(self: *Session, s: Schedule) RunError!u64 {
        const shot = try self.launch(s);
        if (!std.mem.eql(u8, &shot.bits, &self.oracle)) return error.Inexact;
        return shot.ns;
    }

    /// Stock has to keep repeating its own bits, or the oracle means nothing.
    fn stock(self: *Session) RunError!u64 {
        return self.exact(.{}) catch |e| return if (e == error.Inexact) error.BadOracle else e;
    }

    /// The gain of a candidate's slowest timed launch over stock's fastest, with stock timed on both sides of it.
    fn judge(self: *Session, s: Schedule) RunError!u32 {
        try self.prepare(s);
        _ = try self.exact(s);
        const a1 = try self.stock();
        const b1 = try self.exact(s);
        const b2 = try self.exact(s);
        const a2 = try self.stock();
        return gainBps(@min(a1, a2), @max(b1, b2));
    }

    /// Whether one more candidate fits even at twice the slowest costs so far: a device call cannot be cut short.
    fn affords(self: *const Session) bool {
        const price = (self.slowest_prepare +| self.slowest_launch *| launches) *| 2;
        return price < (self.budget.left() catch 0);
    }
};

/// A locked schedule as stored: digests and numbers only, nothing that names a machine, path or person.
pub const Record = struct {
    target: gate.Digest,
    schedule: Schedule = .{},
    gain_bps: u32 = 0,
    /// Candidates settled from the start of the list; a start that still has no winner goes on from here.
    tried: u32 = 0,
    oracle: gate.Digest,

    const max_len = 512;
    const layout = "{{\"schema\":1,\"target\":\"{s}\"," ++
        "\"schedule\":{{\"row_mult\":{d},\"tile_mult\":{d},\"sg_m\":{d},\"expert_rows\":{d}}}," ++
        "\"gain_bps\":{d},\"tried\":{d},\"oracle\":\"{s}\"}}\n";

    fn encode(self: Record, buf: *[max_len]u8) []const u8 {
        const s = self.schedule;
        const target = fp.toHex(self.target);
        const oracle = fp.toHex(self.oracle);
        const args = .{ &target, s.row_mult, s.tile_mult, s.sg_m, s.expert_rows, self.gain_bps, self.tried, &oracle };
        return std.fmt.bufPrint(buf, layout, args) catch unreachable;
    }

    /// Reads back only the exact text `encode` writes for this key, holding stock or a schedule already tried.
    fn decode(text: []const u8, key: gate.Digest, list: []const Schedule) ?Record {
        const Doc = struct { schedule: Schedule, gain_bps: u32, tried: u32, oracle: []const u8 };
        var room: [4096]u8 = undefined;
        var fixed: std.heap.FixedBufferAllocator = .init(&room);
        const doc = std.json.parseFromSliceLeaky(Doc, fixed.allocator(), text, .{ .ignore_unknown_fields = true }) catch
            return null;
        const hex = fp.hexFromSlice(doc.oracle) catch return null;
        var bits: gate.Digest = undefined;
        _ = std.fmt.hexToBytes(&bits, &hex) catch return null;
        const r: Record = .{ .target = key, .schedule = doc.schedule, .gain_bps = doc.gain_bps, .tried = doc.tried, .oracle = bits };
        var again: [max_len]u8 = undefined;
        if (!std.mem.eql(u8, r.encode(&again), text)) return null;
        const stock = std.meta.eql(r.schedule, Schedule{});
        if (r.tried > list.len or stock != (r.gain_bps == 0)) return null;
        if (stock) return r;
        for (list[0..r.tried]) |s| if (std.meta.eql(s, r.schedule)) return r;
        return null;
    }
};

/// One JSON file per target in an open directory.
pub const Store = struct {
    dir: std.Io.Dir,
    io: std.Io,

    /// This target's record, or null for anything absent, damaged, foreign or off its list.
    pub fn load(self: Store, key: gate.Digest, list: []const Schedule) ?Record {
        var buf: [Record.max_len]u8 = undefined;
        const text = self.dir.readFile(self.io, &fileName(key), &buf) catch return null;
        return Record.decode(text, key, list);
    }

    /// Replaces the file whole and skips the disk flush: `load` refuses a torn file, which costs one more tune.
    pub fn save(self: Store, record: Record) !void {
        var buf: [Record.max_len]u8 = undefined;
        var nonce: [8]u8 = undefined;
        self.io.random(&nonce);
        const name = fileName(record.target);
        const part = name ++ ".tmp-".* ++ std.fmt.bytesToHex(nonce, .lower);
        errdefer self.dir.deleteFile(self.io, &part) catch {};
        try self.dir.writeFile(self.io, .{ .sub_path = &part, .data = record.encode(&buf) });
        try self.dir.rename(&part, self.dir, &name, self.io);
    }
};

fn fileName(key: gate.Digest) [@sizeOf(fp.Hex) + ".json".len]u8 {
    return fp.toHex(key) ++ ".json".*;
}

/// A fresh tune: the record it locked, and what became of the candidates this start reached.
pub const Tuned = struct {
    record: Record,
    /// Candidates whose bits differed from stock's.
    inexact: usize = 0,
    /// Candidates the device could not build, run or finish in time.
    refused: usize = 0,
    /// False when the record could not be written; the schedule still serves this start.
    saved: bool = false,
};

/// Where a start's schedule came from; `stock` carries why nothing better was proven.
pub const Choice = union(enum) {
    cached: Record,
    tuned: Tuned,
    stock: Error,

    pub fn schedule(self: Choice) Schedule {
        return switch (self) {
            .cached => |r| r.schedule,
            .tuned => |x| x.record.schedule,
            .stock => .{},
        };
    }
};

/// A start's entry point for one kernel: a stored winner proven again, else a fresh tune, else stock.
pub fn boot(store: Store, target: Target, probe: Probe, budget: Budget) Choice {
    const key = target.digest() catch |e| return .{ .stock = e };
    var room: [max_candidates]Schedule = undefined;
    const list = candidates(target, &room);
    var from: usize = 0;
    if (store.load(key, list)) |record| {
        if (record.gain_bps == 0) {
            if (record.tried == list.len) return .{ .cached = record };
            from = record.tried;
        } else if (confirms(record, probe, budget)) return .{ .cached = record };
    }
    var out = search(key, list, from, probe, budget) catch |e| return .{ .stock = e };
    out.saved = if (store.save(out.record)) true else |_| false;
    return .{ .tuned = out };
}

/// A stored winner is a hint until stock and the schedule both repeat the stored bits on this start.
fn confirms(record: Record, probe: Probe, budget: Budget) bool {
    var session: Session = .{ .probe = probe, .budget = budget };
    session.takeOracle() catch return false;
    if (!std.mem.eql(u8, &session.oracle, &record.oracle)) return false;
    session.prepare(record.schedule) catch return false;
    _ = session.exact(record.schedule) catch return false;
    return true;
}

/// Judges `list` from `from` on and locks the fastest schedule whose every launch matched stock bit for bit.
fn search(key: gate.Digest, list: []const Schedule, from: usize, probe: Probe, budget: Budget) RunError!Tuned {
    var session: Session = .{ .probe = probe, .budget = budget };
    try session.takeOracle();
    var out: Tuned = .{ .record = .{ .target = key, .tried = @intCast(from), .oracle = session.oracle } };
    for (list[from..]) |s| {
        if (!session.affords()) break;
        // Settled before it runs, so one that hangs costs a single start and not every start after it.
        out.record.tried += 1;
        const gain = session.judge(s) catch |e| {
            if (e == error.BadOracle) return e;
            if (e == error.Inexact) out.inexact += 1 else out.refused += 1;
            continue;
        };
        if (gain < min_gain_bps or gain <= out.record.gain_bps) continue;
        out.record.schedule = s;
        out.record.gain_bps = gain;
    }
    return out;
}
