//! `tensorfold doctor`: end-user system, driver, memory, storage, and environment diagnostics.
const std = @import("std");
pub const checks = @import("doctor_checks.zig");
pub const probes = @import("doctor_probes.zig");
pub const apple_pmp = @import("doctor_apple_pmp.zig");
pub const live_url = @import("doctor_url.zig");
pub const golden10 = @import("doctor_golden10.zig");
pub const receipt = @import("doctor_receipt.zig");
pub const snapshot = @import("doctor_snapshot.zig");
const Allocator = std.mem.Allocator;

pub const schema_version: u32 = 1;

pub const usage =
    \\usage: tensorfold doctor [--json] [--port PORT] [--cache-dir DIR] [--spill-dir DIR] [--help]
    \\       tensorfold doctor --url URL [--model MODEL] [--api-key KEY] [--timeout SEC] [--strict-load] [--json]
    \\       tensorfold doctor --golden10 [--json] [--receipt PATH] [--snapshot FILE.tfsnap] [--cache-dir DIR]
    \\       tensorfold doctor --check-receipt FILE.json
    \\
;

pub const Options = struct {
    json: bool = false,
    help: bool = false,
    port: u16 = 8080,
    cache_dir: ?[]const u8 = null,
    spill_dir: ?[]const u8 = null,
    url: ?[]const u8 = null,
    model: ?[]const u8 = null,
    api_key: ?[]const u8 = null,
    timeout_s: u32 = live_url.http.default_timeout_s,
    strict_load: bool = false,
    golden10: bool = false,
    receipt_path: ?[]const u8 = null,
    snapshot_path: ?[]const u8 = null,
    check_receipt: ?[]const u8 = null,
};

pub const Report = struct {
    arena: std.heap.ArenaAllocator,
    checks: [5]checks.CheckResult,
    apple_pmp_check: ?apple_pmp.Check = null,
    ok_count: u32 = 0,
    warn_count: u32 = 0,
    fail_count: u32 = 0,

    pub fn deinit(self: *Report) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn exitCode(self: Report) u8 {
        return if (self.fail_count > 0) 1 else 0;
    }

    pub fn overallStatus(self: Report) checks.Status {
        if (self.fail_count > 0) return .fail;
        if (self.warn_count > 0) return .warn;
        return .ok;
    }
};

const JsonCheck = struct {
    id: []const u8,
    title: []const u8,
    status: []const u8,
    summary: []const u8,
    detail: ?[]const u8,
    fix: ?[]const u8,
};

const JsonSummary = struct { ok: u32, warn: u32, fail: u32 };

const JsonReport = struct {
    schema_version: u32,
    status: []const u8,
    exit_code: u8,
    summary: JsonSummary,
    checks: []const JsonCheck,
};

/// Parses CLI flags for `tensorfold doctor`; returns null on unknown or malformed arguments.
pub fn parseArgs(args: []const []const u8) ?Options {
    var out: Options = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--json")) {
            out.json = true;
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            out.help = true;
        } else if (std.mem.eql(u8, arg, "--port")) {
            i += 1;
            if (i >= args.len) return null;
            const p = std.fmt.parseInt(u16, args[i], 10) catch return null;
            if (p == 0) return null;
            out.port = p;
        } else if (std.mem.eql(u8, arg, "--cache-dir")) {
            i += 1;
            if (i >= args.len or args[i].len == 0) return null;
            out.cache_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--spill-dir")) {
            i += 1;
            if (i >= args.len or args[i].len == 0) return null;
            out.spill_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--url")) {
            i += 1;
            if (i >= args.len) return null;
            const trimmed = std.mem.trimEnd(u8, args[i], "/");
            if (!live_url.http.isValidHttpUrl(trimmed)) return null;
            out.url = trimmed;
        } else if (std.mem.eql(u8, arg, "--model")) {
            i += 1;
            if (i >= args.len or args[i].len == 0) return null;
            out.model = args[i];
        } else if (std.mem.eql(u8, arg, "--api-key")) {
            i += 1;
            if (i >= args.len or args[i].len == 0) return null;
            out.api_key = args[i];
        } else if (std.mem.eql(u8, arg, "--timeout")) {
            i += 1;
            if (i >= args.len) return null;
            const sec = std.fmt.parseInt(u32, args[i], 10) catch return null;
            if (sec == 0 or sec > live_url.http.max_timeout_s) return null;
            out.timeout_s = sec;
        } else if (std.mem.eql(u8, arg, "--strict-load")) {
            out.strict_load = true;
        } else if (std.mem.eql(u8, arg, "--golden10")) {
            out.golden10 = true;
        } else if (std.mem.eql(u8, arg, "--receipt")) {
            out.receipt_path = pathAfter(args, &i) orelse return null;
        } else if (std.mem.eql(u8, arg, "--snapshot")) {
            out.snapshot_path = pathAfter(args, &i) orelse return null;
        } else if (std.mem.eql(u8, arg, "--check-receipt")) {
            out.check_receipt = pathAfter(args, &i) orelse return null;
        } else {
            return null;
        }
    }
    // a receipt or snapshot belongs to the Golden-10 report, which reads this machine, never a URL
    if (out.receipt_path != null or out.snapshot_path != null) out.golden10 = true;
    if (out.golden10 and (out.url != null or out.check_receipt != null)) return null;
    if (out.check_receipt != null and (out.url != null or out.json)) return null;
    return out;
}

/// The non-empty value after the flag at `i.*`, consumed; null when it is missing.
fn pathAfter(args: []const []const u8, i: *usize) ?[]const u8 {
    i.* += 1;
    if (i.* >= args.len or args[i.*].len == 0) return null;
    return args[i.*];
}

/// Evaluates all 5 core checks into an owned Report; caller reclaims all memory via `Report.deinit()`.
pub fn evaluate(backing: Allocator, snap: checks.Snapshot) Allocator.Error!Report {
    return evaluateWithApplePmp(backing, snap, null);
}

/// Evaluates core checks plus optional Linux Apple Silicon `apple_pmp` memory DVFS check into an owned Report.
pub fn evaluateWithApplePmp(
    backing: Allocator,
    snap: checks.Snapshot,
    pmp_info: ?apple_pmp.ApplePmpInfo,
) Allocator.Error!Report {
    var arena = std.heap.ArenaAllocator.init(backing);
    errdefer arena.deinit();
    const a = arena.allocator();
    const results = [5]checks.CheckResult{
        try checks.evaluateGpu(a, snap.gpu),
        try checks.evaluateGrammar(a, snap.grammar),
        try checks.evaluateMemory(a, snap.memory),
        try checks.evaluateStorage(a, snap.storage),
        try checks.evaluateEnvHygiene(a, snap.env),
    };
    const pmp_result = if (pmp_info) |info| try apple_pmp.evaluate(a, info) else null;
    var ok_n: u32 = 0;
    var warn_n: u32 = 0;
    var fail_n: u32 = 0;
    for (results) |r| switch (r.status) {
        .ok => ok_n += 1,
        .warn => warn_n += 1,
        .fail => fail_n += 1,
    };
    if (pmp_result) |pmp| switch (pmp.status) {
        .ok => ok_n += 1,
        .warn => warn_n += 1,
        .fail => fail_n += 1,
    };
    return .{
        .arena = arena,
        .checks = results,
        .apple_pmp_check = pmp_result,
        .ok_count = ok_n,
        .warn_count = warn_n,
        .fail_count = fail_n,
    };
}

/// Renders a crisp human-readable terminal diagnostic report with Fix hints under every warn/fail.
pub fn renderHuman(rep: Report, out: *std.Io.Writer) !void {
    try out.writeAll("TensorFold Doctor\n-----------------\n");
    for (rep.checks) |c| {
        const pad = if (c.status == .ok) "   " else " ";
        try out.print("{s}{s}{s}: {s}\n", .{ c.status.tag(), pad, c.id.title(), c.summary });
        if (c.detail) |d| try out.print("       {s}\n", .{d});
        if (c.fix) |f| try out.print("       Fix: {s}\n", .{f});
    }
    if (rep.apple_pmp_check) |pmp| {
        const pad = if (pmp.status == .ok) "   " else " ";
        try out.print("{s}{s}{s}: {s}\n", .{ pmp.status.tag(), pad, pmp.title, pmp.summary });
        if (pmp.detail) |d| try out.print("       {s}\n", .{d});
        if (pmp.fix) |f| try out.print("       Fix: {s}\n", .{f});
    }
    try out.print(
        "\nSummary: {d} ok, {d} warning(s), {d} failure(s) (exit {d})\n",
        .{ rep.ok_count, rep.warn_count, rep.fail_count, rep.exitCode() },
    );
}

/// Encodes a Report as owned indented JSON; caller frees the returned slice with `a.free`.
pub fn renderJsonAlloc(a: Allocator, rep: Report) Allocator.Error![]u8 {
    var list: std.ArrayList(JsonCheck) = .empty;
    defer list.deinit(a);
    for (rep.checks) |c| {
        try list.append(a, .{
            .id = c.id.id(),
            .title = c.id.title(),
            .status = c.status.jsonName(),
            .summary = c.summary,
            .detail = c.detail,
            .fix = c.fix,
        });
    }
    if (rep.apple_pmp_check) |pmp| {
        try list.append(a, .{
            .id = pmp.id,
            .title = pmp.title,
            .status = pmp.status.jsonName(),
            .summary = pmp.summary,
            .detail = pmp.detail,
            .fix = pmp.fix,
        });
    }
    const payload: JsonReport = .{
        .schema_version = schema_version,
        .status = rep.overallStatus().jsonName(),
        .exit_code = rep.exitCode(),
        .summary = .{ .ok = rep.ok_count, .warn = rep.warn_count, .fail = rep.fail_count },
        .checks = list.items,
    };
    return std.json.Stringify.valueAlloc(a, payload, .{ .whitespace = .indent_2 });
}

/// Evaluates and prints a report for an injected Snapshot, reclaiming all allocations before returning.
pub fn runWithSnapshot(
    a: Allocator,
    out: *std.Io.Writer,
    err: *std.Io.Writer,
    args: []const []const u8,
    snap: checks.Snapshot,
) !u8 {
    return runWithSnapshotAndPmp(a, out, err, args, snap, null);
}

/// Evaluates and prints a report for an injected Snapshot and optional Linux Apple Silicon PMP probe.
pub fn runWithSnapshotAndPmp(
    a: Allocator,
    out: *std.Io.Writer,
    err: *std.Io.Writer,
    args: []const []const u8,
    snap: checks.Snapshot,
    pmp_info: ?apple_pmp.ApplePmpInfo,
) !u8 {
    const opts = parseArgs(args) orelse {
        try err.writeAll(usage);
        return 2;
    };
    if (opts.help) {
        try out.writeAll(usage);
        return 0;
    }
    var rep = try evaluateWithApplePmp(a, snap, pmp_info);
    defer rep.deinit();
    if (opts.json) {
        const json = try renderJsonAlloc(a, rep);
        defer a.free(json);
        try out.writeAll(json);
        try out.writeByte('\n');
    } else {
        try renderHuman(rep, out);
    }
    return rep.exitCode();
}

/// Collects a real local host snapshot; caller reclaims memory via `OwnedSnapshot.deinit()`.
pub fn collectLocal(a: Allocator, io: std.Io, env: ?*const std.process.Environ.Map, opts: Options) Allocator.Error!probes.OwnedSnapshot {
    return probes.collectLocal(a, io, env, .{ .port = opts.port, .cache_dir = opts.cache_dir, .spill_dir = opts.spill_dir });
}

/// Runs `tensorfold doctor` against the real local machine, reclaiming all temporary allocations.
pub fn run(a: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, env: ?*const std.process.Environ.Map, args: []const []const u8) !u8 {
    const opts = parseArgs(args) orelse {
        try err.writeAll(usage);
        return 2;
    };
    if (opts.help) {
        try out.writeAll(usage);
        return 0;
    }
    if (opts.check_receipt) |path| return receipt.runCheck(a, io, out, err, path);
    if (opts.golden10) {
        const started = std.Io.Clock.awake.now(io).toNanoseconds();
        var local = opts;
        local.port = 0; // port 0 skips the loopback listen probe: this report opens no socket
        var owned = try collectLocal(a, io, env, local);
        defer owned.deinit();
        const mc = @import("sys").machine.detect(a, io);
        const req: receipt.Request = .{ .json = opts.json, .receipt_path = opts.receipt_path, .snapshot_path = opts.snapshot_path };
        return receipt.run(a, io, out, err, req, &mc, owned.snapshot.storage.cache_free_bytes, started);
    }
    if (opts.url) |target_url| {
        return live_url.run(a, io, out, env, .{
            .url = target_url,
            .model = opts.model,
            .api_key = opts.api_key,
            .timeout_s = opts.timeout_s,
            .strict_load = opts.strict_load,
            .json = opts.json,
        });
    }
    var owned = try collectLocal(a, io, env, opts);
    defer owned.deinit();
    var pmp = try apple_pmp.probeLocal(a, io);
    defer pmp.deinit(a);
    return runWithSnapshotAndPmp(a, out, err, args, owned.snapshot, pmp.info);
}

test {
    _ = @import("doctor_test.zig");
    _ = @import("doctor_apple_pmp.zig");
    _ = @import("doctor_url_test.zig");
    _ = @import("doctor_golden10_test.zig");
}
