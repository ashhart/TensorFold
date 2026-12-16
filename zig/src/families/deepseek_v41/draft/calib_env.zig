//! The served engine's draft pricing: a stored calibration table picked by engine shape (TF_DSV41_CALIB), or defaults.
const std = @import("std");
const Allocator = std.mem.Allocator;
const costs_mod = @import("costs.zig");
const depth = @import("depth.zig");
const joint = @import("joint.zig");
const measure_mod = @import("calib_measure.zig");
const Costs = costs_mod.Costs;

pub const Mode = enum { cached, default, real, measure, zig };

/// The engine the table was measured on: slots, world, DSpark, the device and weights `id`; context preferred.
pub const Shape = struct { slots: u32, world: u32, dspark: bool, context: ?u64 = null, id: u64 = 0 };

/// `measure`: the engine must measure (defaults until it has); `measured`: this boot's own measurement.
pub const Source = enum { default, cached, measure, measured };

/// Whose measurement an entry is: the reference engine's (no "engine" key) or Zig's (`"engine": "zig"`).
pub const Engine = enum { python, zig };

pub const Loaded = struct {
    costs: Costs,
    source: Source,
    /// the entry read (gpa-owned; null for the defaults)
    path: ?[]u8 = null,

    pub fn deinit(l: *Loaded, gpa: Allocator) void {
        l.costs.deinit(gpa);
        if (l.path) |p| gpa.free(p);
    }
};

/// What the environment asks for (strings as read; null: unset).
pub const Knobs = struct {
    mode: ?[]const u8 = null,
    dir: ?[]const u8 = null,
    file: ?[]const u8 = null,
    home: ?[]const u8 = null,

    pub fn fromEnv() Knobs {
        return .{ .mode = env("TF_DSV41_CALIB"), .dir = env("TF_DSV41_CALIB_DIR"), .file = env("TF_DSV41_CALIB_FILE"), .home = env("HOME") };
    }
};

pub fn mode(raw: ?[]const u8) !Mode {
    return @fromBackingInt(@intCast(try @import("sys").environment.value(u8, "TF_DSV41_CALIB", raw, 0)));
}

/// The cost table for `want` per `k`; `default_rows`: the defaults' row count (16, the served engine prices 64).
pub fn load(gpa: Allocator, io: std.Io, k: Knobs, want: Shape, default_rows: usize) !Loaded {
    const m = try mode(k.mode);
    switch (m) {
        .default => return defaults(gpa, default_rows),
        .measure => return measure(gpa, default_rows),
        .cached, .real, .zig => {}, // real: the newest stored reference measurement
    }
    if (trimmed(k.file)) |f| return .{ .costs = try readEntry(gpa, io, f), .source = .cached, .path = try gpa.dupe(u8, f) };
    // nothing to read: the defaults, or (zig) a measurement
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dirOf(k, &dir_buf) orelse return if (m == .zig) measure(gpa, default_rows) else defaults(gpa, default_rows);
    const path = (try pickOf(gpa, io, dir, want, if (m == .zig) .zig else .python)) orelse return if (m == .zig) measure(gpa, default_rows) else defaults(gpa, default_rows);
    errdefer gpa.free(path);
    return .{ .costs = try readEntry(gpa, io, path), .source = .cached, .path = path };
}

/// TF_DSV41_CALIB_DIR, else ~/.cache/tensorfold/dsv41-calib (null: neither).
pub fn dirOf(k: Knobs, buf: []u8) ?[]const u8 {
    return trimmed(k.dir) orelse std.fmt.bufPrint(buf, "{s}/.cache/tensorfold/dsv41-calib", .{trimmed(k.home) orelse return null}) catch null;
}

fn measure(gpa: Allocator, rows: usize) !Loaded {
    return .{ .costs = try costs_mod.defaults(gpa, rows), .source = .measure };
}

fn defaults(gpa: Allocator, rows: usize) !Loaded {
    return .{ .costs = try costs_mod.defaults(gpa, rows), .source = .default };
}

/// One entry's table as the ranks share it (calib.load, then Costs.encode / decode).
pub fn readEntry(gpa: Allocator, io: std.Io, path: []const u8) !Costs {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24));
    defer gpa.free(bytes);
    var raw = try Costs.parseJson(gpa, bytes);
    defer raw.deinit(gpa);
    return shared(gpa, raw);
}

/// `c` after rank 0's share: microsecond ints and back (`Costs.decode(costs.encode())`), preserving D[S,W].
pub fn shared(gpa: Allocator, c: Costs) !Costs {
    const ints = try c.encode(gpa);
    defer gpa.free(ints);
    var out = try Costs.decode(gpa, ints);
    for (0..costs_mod.max_draft_slots) |i| {
        out.draft_narrow[i] = if (c.draft_narrow[i] > 0.0) @as(f64, @floatFromInt(costs_mod.roundEven(c.draft_narrow[i] * 1000.0))) / 1000.0 else 0.0;
        out.draft_wide[i] = if (c.draft_wide[i] > 0.0) @as(f64, @floatFromInt(costs_mod.roundEven(c.draft_wide[i] * 1000.0))) / 1000.0 else 0.0;
        for (0..costs_mod.max_draft_widths) |w| {
            out.draft_by_w[w][i] = if (c.draft_by_w[w][i] > 0.0) @as(f64, @floatFromInt(costs_mod.roundEven(c.draft_by_w[w][i] * 1000.0))) / 1000.0 else 0.0;
        }
        for (0..costs_mod.slot_rows) |r| {
            out.verify_multi[i][r] = if (c.verify_multi[i][r] > 0.0) @as(f64, @floatFromInt(costs_mod.roundEven(c.verify_multi[i][r] * 1000.0))) / 1000.0 else 0.0;
        }
    }
    return out;
}

const Meta = struct {
    engine: []const u8 = "",
    meta: struct {
        shape: struct { slots: u32 = 0, world: u32 = 0, dspark: bool = false, context: ?u64 = null, id: u64 = 0 } = .{},
        time: []const u8 = "",
    } = .{},
};

/// The directory's reference-engine `calib-*.json` for `want`'s engine shape; null: none.
pub fn pick(gpa: Allocator, io: std.Io, dir: []const u8, want: Shape) !?[]u8 {
    return pickOf(gpa, io, dir, want, .python);
}

/// `pick` over one engine's entries (`"engine": "zig"` or not).
pub fn pickOf(gpa: Allocator, io: std.Io, dir: []const u8, want: Shape, engine: Engine) !?[]u8 {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return null;
    defer d.close(io);
    var best: ?[]u8 = null;
    errdefer if (best) |b| gpa.free(b);
    var best_rank: u8 = 0;
    var best_time: [32]u8 = undefined;
    var best_time_len: usize = 0;
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (!std.mem.startsWith(u8, e.name, "calib-") or !std.mem.endsWith(u8, e.name, ".json")) continue;
        const path = try std.fs.path.join(gpa, &.{ dir, e.name });
        var keep = false;
        defer if (!keep) gpa.free(path);
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24)) catch continue;
        defer gpa.free(bytes);
        const parsed = std.json.parseFromSlice(Meta, gpa, bytes, .{ .ignore_unknown_fields = true }) catch continue;
        defer parsed.deinit();
        const m = parsed.value.meta;
        if (std.mem.eql(u8, parsed.value.engine, "zig") != (engine == .zig)) continue;
        if (m.shape.world != want.world or m.shape.slots < want.slots or m.shape.dspark != want.dspark or m.shape.id != want.id) continue;
        // a usable table (calib.load's rule) before it can win
        var c = Costs.parseJson(gpa, bytes) catch continue;
        c.deinit(gpa);
        const rank: u8 = 1 + @as(u8, if (m.shape.slots == want.slots) 2 else 0) + @intFromBool(want.context != null and m.shape.context == want.context);
        const t = m.time[0..@min(m.time.len, best_time.len)];
        const newer = std.mem.order(u8, t, best_time[0..best_time_len]) == .gt;
        if (best == null or rank > best_rank or (rank == best_rank and newer)) {
            if (best) |b| gpa.free(b);
            best = path;
            keep = true;
            best_rank = rank;
            @memcpy(best_time[0..t.len], t);
            best_time_len = t.len;
        }
    }
    return best;
}

/// A Zig measurement's file: calib-zig-<shape SHA-256, 16 hex>.json (one per shape; a new one replaces it).
pub fn zigName(buf: []u8, want: Shape) ![]const u8 {
    var key: [128]u8 = undefined;
    const base = try std.fmt.bufPrint(&key, "slots={d} world={d} dspark={d} context={d}", .{ want.slots, want.world, @intFromBool(want.dspark), want.context orelse 0 });
    var named: [160]u8 = undefined;
    // a table specific to a device and weights has its own file; one that names none keeps its old name
    const k = if (want.id == 0) base else try std.fmt.bufPrint(&named, "{s} id={x}", .{ base, want.id });
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(k, &h, .{});
    return std.fmt.bufPrint(buf, "calib-zig-{x}.json", .{h[0..8]});
}

/// What a Zig measurement stores beside its table (meta: method, seconds; rank 0's kept rows).
pub const Record = struct {
    method: measure_mod.Method,
    seconds: f64,
    /// rank 0's rows 1..16 as kept (the lower of sweep and recheck), ms
    kept: []const f64 = &.{},
    /// the calibration prompt's ids (rank 0's text, before the slot cuts)
    tokens: usize = 0,
};

/// Writes `c` for `want` into `dir` as zigName atomically; returns its path (gpa-owned); `now_s` stamps meta.time.
pub fn store(gpa: Allocator, io: std.Io, dir: []const u8, want: Shape, c: Costs, rec: Record, now_s: i64) ![]u8 {
    try std.Io.Dir.cwd().createDirPath(io, dir);
    var nb: [64]u8 = undefined;
    const path = try std.fs.path.join(gpa, &.{ dir, try zigName(&nb, want) });
    errdefer gpa.free(path);
    const tmp = try std.fmt.allocPrint(gpa, "{s}.{d}.tmp", .{ path, std.c.getpid() });
    defer gpa.free(tmp);
    var tb: [32]u8 = undefined;
    const es: std.time.epoch.EpochSeconds = .{ .secs = @intCast(@max(0, now_s)) };
    const yd = es.getEpochDay().calculateYearDay();
    const md = yd.calculateMonthDay();
    const ds = es.getDaySeconds();
    const time = try std.fmt.bufPrint(&tb, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}", .{ yd.year, @backingInt(md.month), md.day_index + 1, ds.getHoursIntoDay(), ds.getMinutesIntoHour(), ds.getSecondsIntoMinute() });
    const m = rec.method;
    const doc = .{
        .verify = c.verify,
        .draft = c.draft,
        .slot = c.slot,
        .draft_narrow = c.draft_narrow,
        .draft_wide = c.draft_wide,
        .draft_by_w = c.draft_by_w,
        .verify_multi = c.verify_multi,
        .engine = "zig",
        .meta = .{
            .shape = .{ .slots = want.slots, .world = want.world, .dspark = want.dspark, .context = want.context, .id = want.id },
            .time = time,
            .method = .{ .reps = m.reps, .warm = m.warm, .stat = @tagName(m.stat), .recheck = m.recheck, .shape = @tagName(m.shape), .cycle = m.cycle, .deep = m.deep },
            .seconds = rec.seconds,
            .kept_rank0 = rec.kept,
            .prompt_tokens = rec.tokens,
            .engine = "zig",
        },
    };
    const bytes = try std.json.Stringify.valueAlloc(gpa, doc, .{ .whitespace = .indent_1 });
    defer gpa.free(bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp, .data = bytes });
    errdefer std.Io.Dir.cwd().deleteFile(io, tmp) catch {};
    try std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), path, io);
    return path;
}

/// TF_DSV41_DRAFT_PLAIN_STREAMS' largest value: the most slots a server runs (TF_DSV41_SLOTS).
pub const max_plain_streams = 16;

/// The depth's knobs (TF_DSV41_DEPTH, _DRAFT_DEPTH, _DRAFT_SKIP, _DEPTH_JOINT, _DEPTH_FAIR, _DEPTH_HOST_MS, rows cap).
pub fn depthSettings(get: *const fn ([*:0]const u8) ?[]const u8) !depth.Settings {
    var s: depth.Settings = .{};
    s.code_accept = try @import("sys").environment.value(bool, "TF_DSV41_CODE_ACCEPT", get("TF_DSV41_CODE_ACCEPT"), s.code_accept);
    if (s.code_accept) s.context_bucket = try @import("sys").environment.value(u64, "TF_DSV41_GRAPH_BUCKET", get("TF_DSV41_GRAPH_BUCKET"), s.context_bucket);
    s.mode = @fromBackingInt(@intCast(try @import("sys").environment.value(u8, "TF_DSV41_DEPTH", get("TF_DSV41_DEPTH"), 0)));
    s.cap = try @import("sys").environment.value(usize, "TF_DSV41_DRAFT_DEPTH", get("TF_DSV41_DRAFT_DEPTH"), if (s.mode == .cost) 5 else 3);
    s.skip = try @import("sys").environment.value(bool, "TF_DSV41_DRAFT_SKIP", get("TF_DSV41_DRAFT_SKIP"), s.skip);
    s.joint = try @import("sys").environment.value(u2, "TF_DSV41_DEPTH_JOINT", get("TF_DSV41_DEPTH_JOINT"), s.joint);
    s.fair = try @import("sys").environment.value(f64, "TF_DSV41_DEPTH_FAIR", get("TF_DSV41_DEPTH_FAIR"), joint.fair);
    s.host_ms = try @import("sys").environment.value(f64, "TF_DSV41_DEPTH_HOST_MS", get("TF_DSV41_DEPTH_HOST_MS"), joint.host_ms);
    if (try @import("sys").environment.value(?u64, "TF_DSV41_GRAPH_ROWS_MAX", get("TF_DSV41_GRAPH_ROWS_MAX"), null)) |v|
        s.max_rows = @max(1, @min(v, costs_mod.max_rows));
    s.plain_streams = try @import("sys").environment.value(usize, "TF_DSV41_DRAFT_PLAIN_STREAMS", get("TF_DSV41_DRAFT_PLAIN_STREAMS"), s.plain_streams);
    s.adapt_bypass_streams = try @import("sys").environment.value(usize, "TF_DSV41_ADAPT_BYPASS", get("TF_DSV41_ADAPT_BYPASS"), s.adapt_bypass_streams);
    s.sampled_cal = try @import("sys").environment.value(bool, "TF_DSV41_SAMPLED_CAL", get("TF_DSV41_SAMPLED_CAL"), s.sampled_cal);
    s.diag = try @import("sys").environment.value(bool, "TF_DSV41_DIAG", get("TF_DSV41_DIAG"), s.diag);
    s.narrow_width = try @import("sys").environment.value(usize, "TF_DSV41_DSPARK_NARROW", get("TF_DSV41_DSPARK_NARROW"), 0);
    s.w2_on = try @import("sys").environment.value(bool, "TF_DSV41_DSPARK_W2", get("TF_DSV41_DSPARK_W2"), true);
    s.w1_on = try @import("sys").environment.value(bool, "TF_DSV41_DSPARK_W1", get("TF_DSV41_DSPARK_W1"), false);
    s.force_w = try @import("sys").environment.value(u32, "TF_DSV41_DSPARK_FORCE_W", get("TF_DSV41_DSPARK_FORCE_W"), 0);
    s.emit_j = try @import("sys").environment.value(u32, "TF_DSV41_DSPARK_EMIT_J", get("TF_DSV41_DSPARK_EMIT_J"), 0);
    s.ds_compact = try @import("sys").environment.value(bool, "TF_DSV41_DS_COMPACT", get("TF_DSV41_DS_COMPACT"), true);
    return s;
}

pub fn env(name: [*:0]const u8) ?[]const u8 {
    return if (@import("sys").environment.Process.get(.{}, std.mem.span(name))) |v| v else null;
}

/// `depthSettings` for a pass of `block` drafts: the cost depth's default cap is the block when it is past 5.
pub fn depthSettingsFor(get: *const fn ([*:0]const u8) ?[]const u8, block: usize) !depth.Settings {
    var s = try depthSettings(get);
    if (s.mode == .cost and trimmed(get("TF_DSV41_DRAFT_DEPTH")) == null) s.cap = @max(s.cap, @min(block, 15));
    return s;
}

/// TF_DSV41_DRAFT_PLAIN_STREAMS as depthSettings reads it (set and non-blank).
pub fn plainStreamsSet() bool {
    return trimmed(env("TF_DSV41_DRAFT_PLAIN_STREAMS")) != null;
}

fn trimmed(v: ?[]const u8) ?[]const u8 {
    const t = std.mem.trim(u8, v orelse return null, " \t\r\n");
    return if (t.len == 0) null else t;
}
