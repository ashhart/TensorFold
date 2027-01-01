//! Native filter flags, validation, table output, and JSON view for `tensorfold models`.
const std = @import("std");
const Allocator = std.mem.Allocator;
const catalog = @import("catalog.zig");
const hub = @import("hub.zig");
const models = @import("models.zig");
const sys = @import("sys");
const Entry = catalog.Entry;
const TargetBackend = catalog.TargetBackend;
const Machine = sys.machine.Machine;
const gib = sys.machine.gib;

/// Upper bound on user-supplied GiB / billion-parameter values so float-to-int conversions never overflow.
const max_numeric_input: f64 = 1_000_000.0;

pub const usage =
    \\usage: tensorfold models [--all] [--json]
    \\       tensorfold models [--backend metal|cuda|hip|vulkan|cpu] [--max-gb N] [--fit]
    \\                         [--min-params B] [--max-params B] [--all] [--json]
    \\
    \\  Filter documented supported models by backend, memory budget (GiB), and parameter count (billions).
    \\  --backend BACKEND  Keep models supporting metal, cuda, hip, vulkan, or cpu (case-insensitive)
    \\  --max-gb N         Keep models with estimated memory floor <= N GiB
    \\  --fit              Keep single-machine models fitting this host's detected GPU memory budget
    \\  --min-params B     Keep models with at least B billion parameters (e.g. 7, 27, 35)
    \\  --max-params B     Keep models with at most B billion parameters (e.g. 35, 120)
    \\  --all              Show all catalog entries (outside filtered mode, includes entries that do not fit)
    \\  --json             Emit structured JSON output
    \\
;

pub const Options = struct {
    json: bool = false,
    all: bool = false,
    help: bool = false,
    backend: ?TargetBackend = null,
    max_gb: ?f64 = null,
    max_bytes: ?u64 = null,
    fit: bool = false,
    min_params_b: ?f64 = null,
    max_params_b: ?f64 = null,

    pub fn hasFilter(self: Options) bool {
        return self.backend != null or self.max_bytes != null or self.fit or self.min_params_b != null or self.max_params_b != null;
    }
};

pub const ParseResult = union(enum) {
    ok: Options,
    err: []const u8,
};

pub const EffectiveFilter = struct {
    backend: ?TargetBackend = null,
    max_bytes: ?u64 = null,
    single_machine_only: bool = false,
    fit_without_budget: bool = false,
};

const FilteredRow = struct {
    e: *const Entry,
    need: u64,
    fit: models.Fit,
    disk: models.Disk,
};

fn parsePositiveFinite(raw: []const u8) ?f64 {
    if (raw.len == 0) return null;
    for (raw) |ch| if (std.ascii.isWhitespace(ch)) return null;
    const val = std.fmt.parseFloat(f64, raw) catch return null;
    if (!std.math.isFinite(val) or val <= 0 or val > max_numeric_input) return null;
    return val;
}

pub fn gibToBytes(gb: f64) u64 {
    const scaled = @floor(gb * @as(f64, @floatFromInt(gib)));
    if (scaled <= 0) return 0;
    return @intFromFloat(scaled);
}

fn splitFlagValue(arg: []const u8, name: []const u8, args: []const []const u8, idx: *usize) union(enum) { none, missing, value: []const u8 } {
    if (std.mem.eql(u8, arg, name)) {
        if (idx.* + 1 >= args.len) return .missing;
        idx.* += 1;
        return .{ .value = args[idx.*] };
    }
    if (arg.len > name.len and std.mem.startsWith(u8, arg, name) and arg[name.len] == '=') {
        return .{ .value = arg[name.len + 1 ..] };
    }
    return .none;
}

/// Parses `tensorfold models` flags; returns a descriptive error message on invalid values or unknown flags.
pub fn parseArgs(a: Allocator, args: []const []const u8) !ParseResult {
    var opts: Options = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--json")) {
            opts.json = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--all")) {
            opts.all = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--fit")) {
            opts.fit = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            opts.help = true;
            continue;
        }
        switch (splitFlagValue(arg, "--backend", args, &i)) {
            .none => {},
            .missing => return .{ .err = "missing value for --backend (expected metal, cuda, hip, vulkan, or cpu)" },
            .value => |val| {
                opts.backend = TargetBackend.parse(val) orelse
                    return .{ .err = try std.fmt.allocPrint(a, "unknown backend '{s}'; expected one of metal, cuda, hip, vulkan, cpu", .{val}) };
                continue;
            },
        }
        switch (splitFlagValue(arg, "--max-gb", args, &i)) {
            .none => {},
            .missing => return .{ .err = "missing value for --max-gb (expected a positive number in GiB, e.g. 24)" },
            .value => |val| {
                const gb = parsePositiveFinite(val) orelse
                    return .{ .err = try std.fmt.allocPrint(a, "invalid --max-gb '{s}'; expected a positive finite number in GiB", .{val}) };
                const bytes = gibToBytes(gb);
                if (bytes == 0)
                    return .{ .err = try std.fmt.allocPrint(a, "invalid --max-gb '{s}'; memory budget must be at least 1 byte", .{val}) };
                opts.max_gb = gb;
                opts.max_bytes = bytes;
                continue;
            },
        }
        switch (splitFlagValue(arg, "--min-params", args, &i)) {
            .none => {},
            .missing => return .{ .err = "missing value for --min-params (expected a positive number in billions, e.g. 7)" },
            .value => |val| {
                opts.min_params_b = parsePositiveFinite(val) orelse
                    return .{ .err = try std.fmt.allocPrint(a, "invalid --min-params '{s}'; expected a positive finite number in billions", .{val}) };
                continue;
            },
        }
        switch (splitFlagValue(arg, "--max-params", args, &i)) {
            .none => {},
            .missing => return .{ .err = "missing value for --max-params (expected a positive number in billions, e.g. 35)" },
            .value => |val| {
                opts.max_params_b = parsePositiveFinite(val) orelse
                    return .{ .err = try std.fmt.allocPrint(a, "invalid --max-params '{s}'; expected a positive finite number in billions", .{val}) };
                continue;
            },
        }
        return .{ .err = try std.fmt.allocPrint(a, "unknown option '{s}'; run 'tensorfold models --help' for usage", .{arg}) };
    }
    if (opts.min_params_b != null and opts.max_params_b != null and opts.min_params_b.? > opts.max_params_b.?) {
        return .{ .err = try std.fmt.allocPrint(a, "--min-params ({d}) cannot exceed --max-params ({d})", .{ opts.min_params_b.?, opts.max_params_b.? }) };
    }
    return .{ .ok = opts };
}

/// Resolves `--fit` against detected machine hardware and any explicit `--backend` / `--max-gb` bounds.
pub fn resolveFilter(opts: Options, mc: *const Machine) EffectiveFilter {
    if (!opts.fit) {
        return .{
            .backend = opts.backend,
            .max_bytes = opts.max_bytes,
            .single_machine_only = false,
            .fit_without_budget = false,
        };
    }
    const backend: ?TargetBackend = opts.backend orelse switch (mc.backend) {
        .metal => .metal,
        .cuda => .cuda,
        .none => null,
    };
    const detected_budget: u64 = if (mc.gpu_limit > 0) mc.gpu_limit else mc.memory;
    if (detected_budget == 0 and opts.max_bytes == null) {
        return .{
            .backend = backend,
            .max_bytes = 0,
            .single_machine_only = true,
            .fit_without_budget = true,
        };
    }
    const max_bytes: u64 = if (detected_budget > 0 and opts.max_bytes != null)
        @min(detected_budget, opts.max_bytes.?)
    else
        opts.max_bytes orelse detected_budget;
    return .{
        .backend = backend,
        .max_bytes = max_bytes,
        .single_machine_only = true,
        .fit_without_budget = false,
    };
}

/// Pure predicate testing whether one catalog entry satisfies all active filters.
pub fn matchesEntry(e: *const Entry, opts: Options, eff: EffectiveFilter) bool {
    if (eff.fit_without_budget) return false;
    if (eff.single_machine_only and e.machines > 1) return false;
    if (eff.backend) |b| if (!e.supportsBackend(b)) return false;
    if (eff.max_bytes) |budget| if (models.need(e) > budget) return false;
    if (opts.min_params_b) |min_p| if (e.params_b <= 0 or @as(f64, e.params_b) < min_p) return false;
    if (opts.max_params_b) |max_p| if (e.params_b <= 0 or @as(f64, e.params_b) > max_p) return false;
    return true;
}

/// Filters `entries` according to `opts` and `mc`, sorted largest estimated memory footprint first.
pub fn filterEntries(a: Allocator, entries: []const Entry, opts: Options, mc: *const Machine) ![]const *const Entry {
    const eff = resolveFilter(opts, mc);
    var matched: std.ArrayList(*const Entry) = .empty;
    for (entries) |*e| {
        if (matchesEntry(e, opts, eff)) try matched.append(a, e);
    }
    std.mem.sort(*const Entry, matched.items, {}, struct {
        fn less(_: void, x: *const Entry, y: *const Entry) bool {
            const nx = models.need(x);
            const ny = models.need(y);
            if (nx != ny) return nx > ny;
            if (x.params_b != y.params_b) return x.params_b > y.params_b;
            return std.mem.order(u8, x.repo, y.repo) == .lt;
        }
    }.less);
    return matched.items;
}

/// Exact `tensorfold run` command for a catalog entry.
pub fn runCommand(a: Allocator, e: *const Entry) ![]const u8 {
    if (e.hf_dir) |d| return std.fmt.allocPrint(a, "tensorfold run ~/models/{s}", .{d});
    if (e.revision) |r| return std.fmt.allocPrint(a, "tensorfold run {s}@{s}", .{ e.repo, r });
    return std.fmt.allocPrint(a, "tensorfold run {s}", .{e.repo});
}

fn formatBillion(buf: []u8, val: f64) []const u8 {
    if (@floor(val) == val) {
        return std.fmt.bufPrint(buf, "{d:.0}", .{val}) catch "?";
    }
    return std.fmt.bufPrint(buf, "{d:.1}", .{val}) catch "?";
}

/// Human-readable parameter count badge, e.g. `27B`, `30B-A3B`, `40B-A2.5B`.
pub fn formatParams(a: Allocator, e: *const Entry) ![]const u8 {
    if (e.params_b <= 0) return "-";
    var total_buf: [24]u8 = undefined;
    const total = formatBillion(&total_buf, @as(f64, e.params_b));
    if (e.active_params_b) |act| {
        var act_buf: [24]u8 = undefined;
        const active = formatBillion(&act_buf, @as(f64, act));
        return std.fmt.allocPrint(a, "{s}B-A{s}B", .{ total, active });
    }
    return std.fmt.allocPrint(a, "{s}B", .{total});
}

/// Comma-separated backend list from catalog metadata, e.g. `metal,cuda,hip`.
pub fn formatBackends(a: Allocator, e: *const Entry) ![]const u8 {
    var buf: [5][]const u8 = undefined;
    const list = e.supportedBackends(&buf);
    if (list.len == 0) return "-";
    return std.mem.join(a, ",", list);
}

/// Runs `tensorfold models` with optional filters; falls back verbatim to `models.run` when no filters are active.
pub fn run(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    env: ?*const std.process.Environ.Map,
    override: ?[]const u8,
    opts: Options,
    given: ?Machine,
) !u8 {
    if (!opts.hasFilter()) {
        return models.run(a, io, out, env, override, .{ .json = opts.json, .all = opts.all }, given);
    }
    const root = try hub.cacheDir(a, env, override);
    const listed = try models.cached(a, io, root);
    const mc = given orelse sys.machine.detect(a, io);
    const eff = resolveFilter(opts, &mc);
    const matched = try filterEntries(a, &catalog.entries, opts, &mc);
    const rows = try a.alloc(FilteredRow, matched.len);
    for (rows, matched) |*r, e| {
        r.* = .{
            .e = e,
            .need = models.need(e),
            .fit = models.fitOf(e, &mc),
            .disk = try models.diskOf(a, io, root, env, e),
        };
    }
    if (opts.json) return printJson(a, out, listed, &mc, opts, eff, rows);
    try printTable(a, out, &mc, opts, eff, rows);
    return 0;
}

fn formatFilterSummary(a: Allocator, opts: Options, eff: EffectiveFilter) ![]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    if (eff.backend) |b| try parts.append(a, try std.fmt.allocPrint(a, "backend={s}", .{@tagName(b)}));
    if (opts.fit) try parts.append(a, "fit=true");
    if (eff.max_bytes) |budget| {
        if (!eff.fit_without_budget) {
            try parts.append(a, try std.fmt.allocPrint(a, "max-gb={d:.1}", .{gibs(budget)}));
        }
    }
    if (opts.min_params_b != null and opts.max_params_b != null) {
        var b1: [24]u8 = undefined;
        var b2: [24]u8 = undefined;
        try parts.append(a, try std.fmt.allocPrint(a, "params={s}B..{s}B", .{ formatBillion(&b1, opts.min_params_b.?), formatBillion(&b2, opts.max_params_b.?) }));
    } else if (opts.min_params_b) |min_p| {
        var b1: [24]u8 = undefined;
        try parts.append(a, try std.fmt.allocPrint(a, "min-params={s}B", .{formatBillion(&b1, min_p)}));
    } else if (opts.max_params_b) |max_p| {
        var b2: [24]u8 = undefined;
        try parts.append(a, try std.fmt.allocPrint(a, "max-params={s}B", .{formatBillion(&b2, max_p)}));
    }
    return std.mem.join(a, ", ", parts.items);
}

fn statusLabel(a: Allocator, r: FilteredRow, fit_active: bool) ![]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    if (fit_active) try parts.append(a, @tagName(r.fit));
    if (r.e.machines > 1) try parts.append(a, "2 machines");
    if (r.e.m5 == .only) try parts.append(a, "M5 only");
    switch (r.disk) {
        .yes => try parts.append(a, "[on disk]"),
        .drafter_missing => try parts.append(a, "[on disk, drafter missing]"),
        .no => {},
    }
    if (parts.items.len == 0) return "-";
    return std.mem.join(a, ", ", parts.items);
}

fn printTable(
    a: Allocator,
    out: *std.Io.Writer,
    mc: *const Machine,
    opts: Options,
    eff: EffectiveFilter,
    rows: []const FilteredRow,
) !void {
    const summary = try formatFilterSummary(a, opts, eff);
    if (opts.fit) {
        const chip = if (mc.chip().len > 0) mc.chip() else "This machine";
        if (eff.fit_without_budget) {
            try out.print("{s}: no hardware memory budget detected for --fit.\n", .{chip});
        } else if (eff.max_bytes) |budget| {
            try out.print("{s}: budget {d:.1} GiB ({s}).\n", .{ chip, gibs(budget), @tagName(mc.backend) });
        }
    }
    if (rows.len == 0) {
        try out.print("No supported catalog models match {s}.\n", .{summary});
        if (eff.fit_without_budget) {
            try out.writeAll("Tip: pass --max-gb <N> to specify a memory budget in GiB, or run 'tensorfold models --all'.\n");
        } else {
            try out.writeAll("Tip: relax --max-gb, --min-params/--max-params, or --backend, or run 'tensorfold models --all' to list every catalog entry.\n");
        }
        return;
    }
    try out.print("Supported models matching {s} ({d} {s}, largest first):\n", .{
        summary,
        rows.len,
        if (rows.len == 1) "match" else "matches",
    });

    const params_col = try a.alloc([]const u8, rows.len);
    const backends_col = try a.alloc([]const u8, rows.len);
    const status_col = try a.alloc([]const u8, rows.len);
    var w_title: usize = "MODEL".len;
    var w_fmt: usize = "FORMAT".len;
    var w_params: usize = "PARAMS".len;
    var w_backends: usize = "BACKENDS".len;
    for (rows, 0..) |r, i| {
        params_col[i] = try formatParams(a, r.e);
        backends_col[i] = try formatBackends(a, r.e);
        status_col[i] = try statusLabel(a, r, opts.fit);
        w_title = @max(w_title, r.e.title.len);
        w_fmt = @max(w_fmt, r.e.format.len);
        w_params = @max(w_params, params_col[i].len);
        w_backends = @max(w_backends, backends_col[i].len);
    }

    try writePadded(out, "  MODEL", w_title + 2);
    try out.writeAll("  ");
    try writePadded(out, "FORMAT", w_fmt);
    try out.writeAll("  ");
    try writePadded(out, "PARAMS", w_params);
    try out.writeAll("     MEMORY  ");
    try writePadded(out, "BACKENDS", w_backends);
    try out.writeAll("  NOTES\n");

    for (rows, 0..) |r, i| {
        try out.writeAll("  ");
        try writePadded(out, r.e.title, w_title);
        try out.writeAll("  ");
        try writePadded(out, r.e.format, w_fmt);
        try out.writeAll("  ");
        try writePadded(out, params_col[i], w_params);
        try out.print("  {d:>6.1} GiB  ", .{gibs(r.need)});
        try writePadded(out, backends_col[i], w_backends);
        try out.print("  {s}\n", .{status_col[i]});
        try out.print("      pull: {s}\n", .{try models.installLine(a, r.e)});
        try out.print("      run:  {s}\n", .{try runCommand(a, r.e)});
    }
    try out.print("\nMemory is resident weights (plus drafter) and a {d} GiB margin; context and caches take more. Use 'tensorfold models --all' for the full catalog.\n", .{sys.memory_policy.margin >> 30});
}

fn writePadded(out: *std.Io.Writer, text: []const u8, width: usize) !void {
    try out.writeAll(text);
    if (width > text.len) try out.splatByteAll(' ', width - text.len);
}

const JsonFilters = struct {
    backend: ?[]const u8,
    max_gb: ?f64,
    max_bytes: ?u64,
    fit: bool,
    min_params_b: ?f64,
    max_params_b: ?f64,
};

const JsonMachine = struct {
    chip: []const u8,
    backend: []const u8,
    gpu_cores: u32,
    gpus: u32,
    memory_bytes: u64,
    gpu_limit_bytes: u64,
    unified: bool,
    bandwidth_bytes_per_second: u64,
};

const JsonFilteredEntry = struct {
    title: []const u8,
    format: []const u8,
    repo: []const u8,
    revision: ?[]const u8,
    drafter: ?[]const u8,
    params_b: f32,
    active_params_b: ?f32,
    backends: []const []const u8,
    need_bytes: u64,
    need_gib: f64,
    download_bytes: u64,
    machines: u8,
    fit: []const u8,
    on_disk: bool,
    install: []const u8,
    pull_command: []const u8,
    run_command: []const u8,
    recipe: []const u8,
};

fn printJson(
    a: Allocator,
    out: *std.Io.Writer,
    listed: []const models.Listed,
    mc: *const Machine,
    opts: Options,
    eff: EffectiveFilter,
    rows: []const FilteredRow,
) !u8 {
    const entries = try a.alloc(JsonFilteredEntry, rows.len);
    for (entries, rows) |*j, r| {
        var b_buf: [5][]const u8 = undefined;
        const b_slice = r.e.supportedBackends(&b_buf);
        const backends = try a.dupe([]const u8, b_slice);
        const install = try models.installLine(a, r.e);
        j.* = .{
            .title = r.e.title,
            .format = r.e.format,
            .repo = r.e.repo,
            .revision = r.e.revision,
            .drafter = r.e.drafter,
            .params_b = r.e.params_b,
            .active_params_b = r.e.active_params_b,
            .backends = backends,
            .need_bytes = r.need,
            .need_gib = @round(gibs(r.need) * 10.0) / 10.0,
            .download_bytes = r.e.download,
            .machines = r.e.machines,
            .fit = @tagName(r.fit),
            .on_disk = r.disk == .yes,
            .install = install,
            .pull_command = install,
            .run_command = try runCommand(a, r.e),
            .recipe = r.e.recipe,
        };
    }
    const filters: JsonFilters = .{
        .backend = if (eff.backend) |b| @tagName(b) else null,
        .max_gb = if (opts.max_gb) |gb| gb else if (eff.max_bytes) |b| @round(gibs(b) * 10.0) / 10.0 else null,
        .max_bytes = eff.max_bytes,
        .fit = opts.fit,
        .min_params_b = opts.min_params_b,
        .max_params_b = opts.max_params_b,
    };
    const m: JsonMachine = .{
        .chip = mc.chip(),
        .backend = @tagName(mc.backend),
        .gpu_cores = mc.gpu_cores,
        .gpus = mc.gpus,
        .memory_bytes = mc.memory,
        .gpu_limit_bytes = mc.gpu_limit,
        .unified = mc.unified,
        .bandwidth_bytes_per_second = mc.bandwidth,
    };
    try std.json.Stringify.value(.{
        .schema = @as(u32, 1),
        .filters = filters,
        .machine = m,
        .match_count = entries.len,
        .models = listed,
        .catalog = entries,
    }, .{}, out);
    try out.writeByte('\n');
    return 0;
}

fn gibs(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / @as(f64, @floatFromInt(gib));
}
