//! Phase 0 reuse-economics bench: exact E-Snapshot (freeze, save, read, thaw) vs R-Recompute (cold prefill) A/B.
const std = @import("std");
const runner = @import("gguf_runner.zig");
const format = @import("format.zig");
const Allocator = std.mem.Allocator;

pub const max_rounds: u32 = 64;
const bytes_per_gb: f64 = 1e9;
const bytes_per_mib: f64 = 1024.0 * 1024.0;

/// Pricing and storage assumptions; every economics figure is derived from these plus measured times.
pub const Prices = struct {
    disk_read_mib_s: f64 = 2000.0,
    gpu_cost_per_hr: f64 = 2.0,
    ram_cost_per_gb_hr: f64 = 0.005,
    retain_hours: f64 = 1.0,

    pub fn valid(p: Prices) bool {
        const finite = std.math.isFinite(p.disk_read_mib_s) and std.math.isFinite(p.gpu_cost_per_hr) and
            std.math.isFinite(p.ram_cost_per_gb_hr) and std.math.isFinite(p.retain_hours);
        return finite and p.disk_read_mib_s > 0 and p.gpu_cost_per_hr >= 0 and p.ram_cost_per_gb_hr >= 0 and
            p.retain_hours >= 0;
    }
};

pub const Options = struct {
    prompt_tokens: []const u32,
    /// Tokens decoded before the freeze point, and again after it (the continuation that every arm must match).
    steps: u32 = 16,
    rounds: u32 = 3,
    /// Created exclusively (an existing file is refused, never replaced); removed at the end unless kept.
    snapshot_path: []const u8,
    keep_snapshot: bool = false,
    sampling: format.SamplingState = .{},
    prices: Prices = .{},
};

/// One A/B round: seconds per arm (freeze and thaw are the runner's own serialize times) and the three hashes.
pub const Round = struct {
    control_hash: [32]u8,
    snapshot_hash: [32]u8,
    recompute_hash: [32]u8,
    freeze_s: f64,
    write_s: f64,
    read_s: f64,
    thaw_s: f64,
    restore_s: f64,
    recompute_s: f64,
    compressed_bytes: u64,
    uncompressed_bytes: u64,

    pub fn exact(r: Round) bool {
        return std.mem.eql(u8, &r.control_hash, &r.snapshot_hash) and std.mem.eql(u8, &r.control_hash, &r.recompute_hash);
    }
};

/// Median timings and the derived economics; see `docs/agent-hibernation.md` for every definition.
pub const Economics = struct {
    freeze_s: f64,
    thaw_s: f64,
    restore_s: f64,
    recompute_s: f64,
    decode_s: f64,
    /// F/S: accelerator seconds to recompute the frozen prefix (cold prefill only).
    f_over_s: f64,
    /// C/B: seconds to read the compressed snapshot at the assumed disk bandwidth.
    c_over_b: f64,
    retained_gb: f64,
    /// d: $/hr to retain the compressed snapshot.
    d_per_hr: f64,
    /// e: one-off $ for the accelerator time spent freezing and thawing.
    e_cost: f64,
    /// g/P: $ per recompute (g = $/accelerator-hr, P = recomputes per accelerator-hr).
    g_over_p: f64,
    /// R = (d*T + e) / (g/P) at T = `retain_hours`; R < 1 means retaining the snapshot is cheaper.
    r: f64,
    /// Break-even retention T* in hours (R = 1); +inf when retention is free, 0 when the snapshot never pays.
    t_star_hr: f64,
    saved_s: f64,
    /// North star: verified accelerator-seconds saved per GB retained (0 unless every round is exact).
    saved_s_per_gb: f64,
    snapshot_wins_io: bool,
};

pub const Report = struct {
    gpa: Allocator,
    rounds: []Round,
    prompt_tokens: u32,
    steps: u32,
    sampling_mode: []const u8,
    prices: Prices,
    all_exact: bool,
    econ: Economics,

    pub fn deinit(self: *Report) void {
        self.gpa.free(self.rounds);
        self.* = undefined;
    }
};

fn secondsSince(io: std.Io, start: std.Io.Timestamp) f64 {
    const ns = start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    return @as(f64, @floatFromInt(@max(0, ns))) / 1e9;
}

/// Writes the snapshot, creating `path` exclusively until `owned`, so a file it did not create is never replaced.
fn writeSnapshot(io: std.Io, path: []const u8, bytes: []const u8, owned: *bool) !void {
    var file = std.Io.Dir.cwd().createFile(io, path, .{ .exclusive = !owned.* }) catch |e| return switch (e) {
        error.PathAlreadyExists => error.SnapshotPathExists,
        else => e,
    };
    owned.* = true;
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
}

fn runRound(gpa: Allocator, io: std.Io, rt: *const runner.LoadedRuntime, o: Options, owned: *bool) !Round {
    var ctrl = try runner.runControl(gpa, rt, o.prompt_tokens, o.steps, &.{}, o.steps, o.sampling);
    defer ctrl.deinit();

    // the prompt's prefill and the prefix decode run inside runFreeze: freeze_s is its serialization alone
    var frozen = try runner.runFreeze(gpa, io, rt, .{ .prompt_tokens = o.prompt_tokens, .prefix_steps = o.steps, .sampling = o.sampling });
    defer frozen.deinit();

    const write_start = std.Io.Clock.awake.now(io);
    try writeSnapshot(io, o.snapshot_path, frozen.freeze_res.bytes, owned);
    const write_s = secondsSince(io, write_start);

    const read_start = std.Io.Clock.awake.now(io);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, o.snapshot_path, gpa, .limited(format.max_snapshot_bytes));
    defer gpa.free(bytes);
    const read_s = secondsSince(io, read_start);

    const thaw_start = std.Io.Clock.awake.now(io);
    var thawed = try runner.runThaw(gpa, io, rt, bytes, .{ .steps = o.steps });
    defer thawed.deinit();
    const restore_s = secondsSince(io, thaw_start);

    const recompute_start = std.Io.Clock.awake.now(io);
    var cold = try runner.runControl(gpa, rt, frozen.all_tokens, 0, &.{}, o.steps, o.sampling);
    defer cold.deinit();
    const recompute_s = secondsSince(io, recompute_start);

    return .{
        .control_hash = ctrl.continuation_hash,
        .snapshot_hash = thawed.continuation_hash,
        .recompute_hash = cold.continuation_hash,
        .freeze_s = @as(f64, @floatFromInt(frozen.freeze_us)) / 1e6,
        .write_s = write_s,
        .read_s = read_s,
        .thaw_s = @as(f64, @floatFromInt(thawed.thaw_us)) / 1e6,
        .restore_s = restore_s,
        .recompute_s = recompute_s,
        .compressed_bytes = frozen.freeze_res.compressed_bytes,
        .uncompressed_bytes = frozen.freeze_res.uncompressed_bytes,
    };
}

fn median(gpa: Allocator, rounds: []const Round, comptime field: []const u8) Allocator.Error!f64 {
    const vals = try gpa.alloc(f64, rounds.len);
    defer gpa.free(vals);
    for (rounds, vals) |r, *v| v.* = @field(r, field);
    std.mem.sort(f64, vals, {}, std.sort.asc(f64));
    const mid = vals.len / 2;
    return if (vals.len % 2 == 1) vals[mid] else (vals[mid - 1] + vals[mid]) / 2.0;
}

/// Pure economics from measured seconds; `decode_s` (shared continuation decode) is removed from recompute.
pub fn economics(
    p: Prices,
    freeze_s: f64,
    thaw_s: f64,
    restore_s: f64,
    recompute_s: f64,
    compressed_bytes: u64,
    all_exact: bool,
) Economics {
    const decode_s = @max(0.0, restore_s - thaw_s);
    const f_over_s = @max(0.0, recompute_s - decode_s);
    const retained_gb = @as(f64, @floatFromInt(compressed_bytes)) / bytes_per_gb;
    const d = retained_gb * p.ram_cost_per_gb_hr;
    const e = p.gpu_cost_per_hr * (freeze_s + thaw_s) / 3600.0;
    const g_over_p = p.gpu_cost_per_hr * f_over_s / 3600.0;
    const saved_s = f_over_s - thaw_s;
    const r = if (g_over_p > 0) (d * p.retain_hours + e) / g_over_p else std.math.inf(f64);
    const t_star = if (g_over_p <= e) 0.0 else if (d == 0) std.math.inf(f64) else (g_over_p - e) / d;
    const c_over_b = @as(f64, @floatFromInt(compressed_bytes)) / (p.disk_read_mib_s * bytes_per_mib);
    return .{
        .freeze_s = freeze_s,
        .thaw_s = thaw_s,
        .restore_s = restore_s,
        .recompute_s = recompute_s,
        .decode_s = decode_s,
        .f_over_s = f_over_s,
        .c_over_b = c_over_b,
        .retained_gb = retained_gb,
        .d_per_hr = d,
        .e_cost = e,
        .g_over_p = g_over_p,
        .r = r,
        .t_star_hr = t_star,
        .saved_s = saved_s,
        .saved_s_per_gb = if (all_exact and saved_s > 0 and retained_gb > 0) saved_s / retained_gb else 0.0,
        .snapshot_wins_io = c_over_b + thaw_s < f_over_s,
    };
}

/// Runs `o.rounds` deterministic A/B rounds: control vs E-Snapshot vs R-Recompute, each hash-checked.
pub fn run(gpa: Allocator, io: std.Io, rt: *const runner.LoadedRuntime, o: Options) !Report {
    if (o.rounds == 0 or o.rounds > max_rounds or o.steps == 0 or o.prompt_tokens.len == 0) return error.InvalidBenchOptions;
    if (!o.prices.valid()) return error.InvalidBenchOptions;
    const rounds = try gpa.alloc(Round, o.rounds);
    errdefer gpa.free(rounds);
    var owned = false; // only a snapshot file this run created is ever removed
    defer if (owned and !o.keep_snapshot) std.Io.Dir.cwd().deleteFile(io, o.snapshot_path) catch {};
    for (rounds) |*r| r.* = try runRound(gpa, io, rt, o, &owned);
    return summarize(gpa, o, rounds);
}

/// Report owning `rounds`: exact only if each round's three hashes and round 1's control agree, else north star 0.
pub fn summarize(gpa: Allocator, o: Options, rounds: []Round) Allocator.Error!Report {
    std.debug.assert(rounds.len > 0);
    var all_exact = true;
    for (rounds) |r| {
        if (!r.exact() or !std.mem.eql(u8, &r.control_hash, &rounds[0].control_hash)) all_exact = false;
    }
    const econ = economics(
        o.prices,
        try median(gpa, rounds, "freeze_s"),
        try median(gpa, rounds, "thaw_s"),
        try median(gpa, rounds, "restore_s"),
        try median(gpa, rounds, "recompute_s"),
        rounds[0].compressed_bytes,
        all_exact,
    );
    return .{
        .gpa = gpa,
        .rounds = rounds,
        .prompt_tokens = @intCast(o.prompt_tokens.len),
        .steps = o.steps,
        .sampling_mode = if (o.sampling.enabled) "seeded" else "greedy",
        .prices = o.prices,
        .all_exact = all_exact,
        .econ = econ,
    };
}

fn writeNum(w: *std.Io.Writer, v: f64) !void {
    if (std.math.isFinite(v)) try w.print("{d:.6}", .{v}) else try w.writeAll("null");
}

/// Machine-readable report: one JSON object, non-finite numbers as `null`.
pub fn writeJson(w: *std.Io.Writer, rep: *const Report) !void {
    const e = rep.econ;
    const r0 = rep.rounds[0];
    try w.print(
        "{{\"action\":\"bench\",\"prompt_tokens\":{d},\"steps\":{d},\"rounds\":{d},\"sampling_mode\":\"{s}\"," ++
            "\"all_exact\":{s},\"uncompressed_bytes\":{d},\"compressed_bytes\":{d},\"compression_ratio\":",
        .{ rep.prompt_tokens, rep.steps, rep.rounds.len, rep.sampling_mode, if (rep.all_exact) "true" else "false", r0.uncompressed_bytes, r0.compressed_bytes },
    );
    try writeNum(w, if (r0.compressed_bytes > 0) @as(f64, @floatFromInt(r0.uncompressed_bytes)) / @as(f64, @floatFromInt(r0.compressed_bytes)) else 0);
    const fields = [_]struct { []const u8, f64 }{
        .{ "freeze_ms", e.freeze_s * 1e3 },                       .{ "thaw_ms", e.thaw_s * 1e3 },
        .{ "restore_ms", e.restore_s * 1e3 },                     .{ "recompute_ms", e.recompute_s * 1e3 },
        .{ "decode_ms", e.decode_s * 1e3 },                       .{ "f_over_s_ms", e.f_over_s * 1e3 },
        .{ "c_over_b_ms", e.c_over_b * 1e3 },                     .{ "retained_gb", e.retained_gb },
        .{ "d_usd_per_hr", e.d_per_hr },                          .{ "e_usd", e.e_cost },
        .{ "g_over_p_usd", e.g_over_p },                          .{ "r", e.r },
        .{ "t_star_hr", e.t_star_hr },                            .{ "saved_accel_ms", e.saved_s * 1e3 },
        .{ "saved_accel_s_per_gb", e.saved_s_per_gb },            .{ "retain_hours", rep.prices.retain_hours },
        .{ "disk_read_mib_s", rep.prices.disk_read_mib_s },       .{ "gpu_cost_per_hr", rep.prices.gpu_cost_per_hr },
        .{ "ram_cost_per_gb_hr", rep.prices.ram_cost_per_gb_hr },
    };
    for (fields) |f| {
        try w.print(",\"{s}\":", .{f[0]});
        try writeNum(w, f[1]);
    }
    try w.print(",\"snapshot_wins_io\":{s},\"per_round\":[", .{if (e.snapshot_wins_io) "true" else "false"});
    for (rep.rounds, 0..) |r, i| {
        if (i > 0) try w.writeByte(',');
        const c = std.fmt.bytesToHex(r.control_hash, .lower);
        const s = std.fmt.bytesToHex(r.snapshot_hash, .lower);
        const k = std.fmt.bytesToHex(r.recompute_hash, .lower);
        try w.print("{{\"exact\":{s},\"control_hash\":\"{s}\",\"snapshot_hash\":\"{s}\",\"recompute_hash\":\"{s}\"", .{
            if (r.exact()) "true" else "false", &c, &s, &k,
        });
        const rf = [_]struct { []const u8, f64 }{
            .{ "freeze_ms", r.freeze_s * 1e3 }, .{ "write_ms", r.write_s * 1e3 },     .{ "read_ms", r.read_s * 1e3 },
            .{ "thaw_ms", r.thaw_s * 1e3 },     .{ "restore_ms", r.restore_s * 1e3 }, .{ "recompute_ms", r.recompute_s * 1e3 },
        };
        for (rf) |f| {
            try w.print(",\"{s}\":", .{f[0]});
            try writeNum(w, f[1]);
        }
        try w.writeByte('}');
    }
    try w.writeAll("]}\n");
}

/// Human summary of the same report.
pub fn writeHuman(w: *std.Io.Writer, rep: *const Report) !void {
    const e = rep.econ;
    const r0 = rep.rounds[0];
    const h = std.fmt.bytesToHex(r0.control_hash, .lower);
    try w.print("tensorfold session bench: {d} round(s), {d} prompt + {d} prefix + {d} continuation tokens ({s})\n", .{
        rep.rounds.len, rep.prompt_tokens, rep.steps, rep.steps, rep.sampling_mode,
    });
    try w.print("  exactness     : {s} (control == snapshot == recompute, hash {s})\n", .{
        if (rep.all_exact) "PASS 0-ULP" else "FAIL", h[0..16],
    });
    try w.print("  snapshot      : {d} -> {d} bytes ({d:.3}x)\n", .{
        r0.uncompressed_bytes,                                                                                                             r0.compressed_bytes,
        if (r0.compressed_bytes > 0) @as(f64, @floatFromInt(r0.uncompressed_bytes)) / @as(f64, @floatFromInt(r0.compressed_bytes)) else 0,
    });
    try w.print("  median ms     : freeze {d:.3}  thaw {d:.3}  restore {d:.3}  recompute {d:.3}\n", .{
        e.freeze_s * 1e3, e.thaw_s * 1e3, e.restore_s * 1e3, e.recompute_s * 1e3,
    });
    try w.print("  F/S vs C/B    : {d:.3} ms prefill vs {d:.3} ms read -> snapshot {s} on the I/O path\n", .{
        e.f_over_s * 1e3, e.c_over_b * 1e3, if (e.snapshot_wins_io) "wins" else "loses",
    });
    try w.print("  R at T={d:.2}h : {d:.6} (d ${d:.9}/hr, e ${d:.9}, g/P ${d:.9}); T* = ", .{
        rep.prices.retain_hours, e.r, e.d_per_hr, e.e_cost, e.g_over_p,
    });
    if (std.math.isFinite(e.t_star_hr)) try w.print("{d:.3} h\n", .{e.t_star_hr}) else try w.writeAll("unbounded\n");
    try w.print("  north star    : {d:.3} verified accelerator-s saved per GB retained\n", .{e.saved_s_per_gb});
}
