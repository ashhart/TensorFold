//! `tensorfold tune`: inspect exactness-safe TF_* knob catalog, show/reset saved profiles, and verify profile JSON.

const std = @import("std");
const sys = @import("sys");
const tune_catalog = sys.tune_catalog;
const tune_profile = @import("core").tune_profile;
pub const receipt = @import("tune_receipt.zig");
const Allocator = std.mem.Allocator;

pub const usage =
    \\usage: tensorfold tune --catalog [--backend cuda|metal|hip|all] [--all] [--json]
    \\       tensorfold tune --show --device FP --checkpoint ID [--json]
    \\       tensorfold tune --reset [--device FP] [--checkpoint ID]
    \\       tensorfold tune --verify-profile PATH [--json]
    \\       tensorfold tune --summary PATH [--hardware NAME] [--bw-gbps GBPS --ceiling-gbps GBPS] [--json]
    \\       tensorfold tune --help
    \\
;

pub const Action = enum { help, catalog, show, reset, verify_profile, summary };

pub const Options = struct {
    action: Action,
    backend: tune_catalog.BackendScope = .all,
    include_order_affecting: bool = false,
    device: ?[]const u8 = null,
    checkpoint: ?[]const u8 = null,
    verify_path: ?[]const u8 = null,
    summary_path: ?[]const u8 = null,
    hardware: ?[]const u8 = null,
    achieved_gbps: ?f64 = null,
    ceiling_gbps: ?f64 = null,
    json: bool = false,
};

fn parsePosFloat(raw: []const u8) ?f64 {
    const val = std.fmt.parseFloat(f64, raw) catch return null;
    return if (std.math.isFinite(val) and val > 0.0) val else null;
}

/// Parses argv slice after `tune`; returns null on unknown flags, missing values, or conflicting actions.
pub fn parseArgs(args: []const []const u8) ?Options {
    if (args.len == 0) return null;
    var action: ?Action = null;
    var opts: Options = .{ .action = .help };
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            return if (args.len == 1) .{ .action = .help } else null;
        } else if (std.mem.eql(u8, arg, "--catalog")) {
            if (action != null) return null;
            action = .catalog;
        } else if (std.mem.eql(u8, arg, "--show")) {
            if (action != null) return null;
            action = .show;
        } else if (std.mem.eql(u8, arg, "--reset")) {
            if (action != null) return null;
            action = .reset;
        } else if (std.mem.eql(u8, arg, "--verify-profile")) {
            if (action != null or i + 1 >= args.len) return null;
            action = .verify_profile;
            i += 1;
            opts.verify_path = args[i];
        } else if (std.mem.eql(u8, arg, "--summary")) {
            if (action != null or i + 1 >= args.len) return null;
            action = .summary;
            i += 1;
            opts.summary_path = args[i];
        } else if (std.mem.eql(u8, arg, "--hardware")) {
            if (opts.hardware != null or i + 1 >= args.len) return null;
            i += 1;
            if (args[i].len == 0 or !std.unicode.utf8ValidateSlice(args[i])) return null;
            opts.hardware = args[i];
        } else if (std.mem.eql(u8, arg, "--bw-gbps")) {
            if (opts.achieved_gbps != null or i + 1 >= args.len) return null;
            i += 1;
            opts.achieved_gbps = parsePosFloat(args[i]) orelse return null;
        } else if (std.mem.eql(u8, arg, "--ceiling-gbps")) {
            if (opts.ceiling_gbps != null or i + 1 >= args.len) return null;
            i += 1;
            opts.ceiling_gbps = parsePosFloat(args[i]) orelse return null;
        } else if (std.mem.eql(u8, arg, "--device")) {
            if (opts.device != null or i + 1 >= args.len) return null;
            i += 1;
            opts.device = args[i];
        } else if (std.mem.eql(u8, arg, "--checkpoint")) {
            if (opts.checkpoint != null or i + 1 >= args.len) return null;
            i += 1;
            opts.checkpoint = args[i];
        } else if (std.mem.eql(u8, arg, "--backend")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            opts.backend = tune_catalog.parseBackend(args[i]) orelse return null;
        } else if (std.mem.eql(u8, arg, "--all")) {
            opts.include_order_affecting = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            opts.json = true;
        } else return null;
    }
    opts.action = action orelse return null;
    if (opts.action == .reset and opts.checkpoint != null and opts.device == null) return null;
    if (opts.action != .catalog and (opts.include_order_affecting or opts.backend != .all)) return null;
    const has_summary_opts = opts.hardware != null or opts.achieved_gbps != null or opts.ceiling_gbps != null;
    if (opts.action != .summary and has_summary_opts) return null;
    if ((opts.achieved_gbps == null) != (opts.ceiling_gbps == null)) return null;
    return opts;
}

pub fn run(a: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, env: *const std.process.Environ.Map, args: []const []const u8) !u8 {
    const opts = parseArgs(args) orelse {
        try err.writeAll(usage);
        return 2;
    };
    return switch (opts.action) {
        .help => blk: {
            try out.writeAll(usage);
            break :blk 0;
        },
        .catalog => runCatalog(a, out, opts),
        .show => runShow(a, io, out, err, env, opts),
        .reset => runReset(a, io, out, err, env, opts),
        .verify_profile => runVerify(a, io, out, err, opts),
        .summary => runSummary(a, io, out, err, opts),
    };
}

fn homeDir(env: *const std.process.Environ.Map) ?[]const u8 {
    const h = env.get("HOME") orelse env.get("USERPROFILE") orelse return null;
    return if (h.len > 0) h else null;
}

fn runCatalog(a: Allocator, out: *std.Io.Writer, opts: Options) !u8 {
    if (opts.json) {
        const encoded = try tune_catalog.catalogJson(a, opts.backend, opts.include_order_affecting);
        defer a.free(encoded);
        try out.print("{s}\n", .{encoded});
        return 0;
    }
    for (tune_catalog.knobs) |k| {
        if (!tune_catalog.matchesBackend(k, opts.backend)) continue;
        if (!opts.include_order_affecting and k.exactness != .order_preserving) continue;
        try out.print("{s}\t{s}\t{s}\t[", .{ k.name, k.backend.label(), k.exactness.label() });
        for (k.candidates, 0..) |c, idx| {
            if (idx > 0) try out.writeAll(",");
            try out.writeAll(c);
        }
        try out.print("]\t{s}\n", .{k.summary});
    }
    return 0;
}

fn runShow(a: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, env: *const std.process.Environ.Map, opts: Options) !u8 {
    const device = opts.device orelse {
        try err.writeAll("tensorfold tune --show: requires --device FP and --checkpoint ID\n");
        return 2;
    };
    const ckpt = opts.checkpoint orelse {
        try err.writeAll("tensorfold tune --show: requires --device FP and --checkpoint ID\n");
        return 2;
    };
    if (!tune_profile.isSafeSegment(device) or !tune_profile.isSafeSegment(ckpt)) {
        try err.writeAll("tensorfold tune --show: invalid device fingerprint or checkpoint id\n");
        return 2;
    }
    const home = homeDir(env) orelse {
        try err.writeAll("tensorfold tune --show: HOME is not set\n");
        return 1;
    };
    var prof = tune_profile.load(a, io, home, device, ckpt) catch |e| {
        try err.print("tensorfold tune --show: cannot load profile ({s})\n", .{@errorName(e)});
        return 1;
    };
    defer prof.deinit(a);
    if (opts.json) {
        const encoded = try tune_profile.formatJson(a, prof);
        defer a.free(encoded);
        try out.print("{s}\n", .{encoded});
        return 0;
    }
    var rv = try receipt.fromDeviceProfile(a, prof, null, null);
    defer rv.deinit(a);
    switch (rv) {
        .sealed => |s| {
            try out.print("device={s} checkpoint={s} exact_verified=true median_gain_pct={d:.2} overrides={d}\n", .{
                prof.device_fingerprint, prof.checkpoint_id, prof.median_gain_pct, prof.overrides.len,
            });
            try receipt.writeVerifiedBanner(out, s);
            try out.writeByte('\n');
        },
        .refused => |r| {
            try out.print("device={s} checkpoint={s} exact_verified={} verified_gain=unsealed overrides={d}\n", .{
                prof.device_fingerprint, prof.checkpoint_id, prof.exact_verified, prof.overrides.len,
            });
            try out.print("unsealed: refused speedup claim ({s})\n", .{r.reason});
        },
    }
    for (prof.overrides) |ov| try out.print("  {s}={s}\n", .{ ov.name, ov.value });
    return 0;
}

fn runReset(a: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, env: *const std.process.Environ.Map, opts: Options) !u8 {
    const home = homeDir(env) orelse {
        try err.writeAll("tensorfold tune --reset: HOME is not set\n");
        return 1;
    };
    if (opts.device) |dev| {
        if (!tune_profile.isSafeSegment(dev)) {
            try err.writeAll("tensorfold tune --reset: invalid device fingerprint\n");
            return 2;
        }
        if (opts.checkpoint) |ckpt| {
            if (!tune_profile.isSafeSegment(ckpt)) {
                try err.writeAll("tensorfold tune --reset: invalid checkpoint id\n");
                return 2;
            }
            const removed = try tune_profile.remove(a, io, home, dev, ckpt);
            try out.print("{s}: {s}/{s}\n", .{ if (removed) "removed" else "not found", dev, ckpt });
            return 0;
        }
        const dir = try tune_profile.deviceDir(a, home, dev);
        defer a.free(dir);
        const removed = try tune_profile.removeTreeIfPresent(io, dir);
        try out.print("{s}: {s}\n", .{ if (removed) "removed" else "not found", dev });
        return 0;
    }
    const root = try tune_profile.tuneRootDir(a, home);
    defer a.free(root);
    const removed = try tune_profile.removeTreeIfPresent(io, root);
    try out.print("{s}: all tune profiles\n", .{if (removed) "removed" else "not found"});
    return 0;
}

fn runVerify(a: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, opts: Options) !u8 {
    const path = opts.verify_path orelse return 2;
    const v = tune_profile.verifyAtPath(a, io, path);
    const rc = try reportVerifyResult(a, out, err, opts.json, v, path);
    if (!opts.json and v.valid) {
        var rv = try receipt.verifyReceiptPath(a, io, path, null, null);
        defer rv.deinit(a);
        switch (rv) {
            .sealed => |s| {
                try receipt.writeVerifiedBanner(out, s);
                try out.writeByte('\n');
            },
            .refused => try out.writeAll("exactness seal verified (stock baseline; no verified speedup)\n"),
        }
    }
    return rc;
}

fn runSummary(a: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, opts: Options) !u8 {
    const path = opts.summary_path orelse return 2;
    const metrics: ?receipt.RooflineMetrics = if (opts.achieved_gbps != null and opts.ceiling_gbps != null)
        .{ .achieved_gbps = opts.achieved_gbps.?, .ceiling_gbps = opts.ceiling_gbps.? }
    else
        null;
    var rv = try receipt.verifyReceiptPath(a, io, path, opts.hardware, metrics);
    defer rv.deinit(a);
    if (opts.json) {
        const encoded = try receipt.formatSummaryJson(a, rv, path);
        defer a.free(encoded);
        try out.print("{s}\n", .{encoded});
        return if (rv == .sealed) 0 else 1;
    }
    switch (rv) {
        .sealed => |s| {
            try receipt.writeVerifiedBanner(out, s);
            try out.writeByte('\n');
            return 0;
        },
        .refused => |r| {
            try err.print("tensorfold tune --summary: refused unsealed profile {s} ({s})\n", .{ path, r.reason });
            return 1;
        },
    }
}

fn reportVerifyResult(a: Allocator, out: *std.Io.Writer, err: *std.Io.Writer, as_json: bool, v: tune_profile.Verdict, path: []const u8) !u8 {
    const valid = v.valid;
    const detail = v.detail;
    if (as_json) {
        const encoded = try tune_profile.verdictJson(a, v, path);
        defer a.free(encoded);
        try out.print("{s}\n", .{encoded});
    } else if (valid) {
        try out.print("verified: {s}\n", .{path});
    } else {
        try err.print("tensorfold tune --verify-profile: invalid profile {s} ({s})\n", .{ path, detail });
    }
    return if (valid) 0 else 1;
}

test {
    _ = @import("tune_test.zig");
}
