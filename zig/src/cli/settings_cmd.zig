//! `tensorfold settings` CLI subcommand: opt-in Myelin Hive configuration (100% off by default, zero-logs).
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const hive_settings = core.myelin_hive_settings;
const hive_schema = core.myelin_hive_schema;
const hive_sync = core.myelin_hive_sync;
const Allocator = std.mem.Allocator;

pub const usage =
    \\usage: tensorfold settings hive status [--config PATH] [--json]
    \\       tensorfold settings hive off [--config PATH] [--json]
    \\       tensorfold settings hive fetch [--config PATH] [--json]
    \\       tensorfold settings hive contribute [--config PATH] [--json]
    \\       tensorfold settings hive interval <minutes> [--config PATH] [--json]
    \\       tensorfold settings hive sync [--config PATH] [--chip SKU] [--json]
    \\
    \\Privacy & safety:
    \\  Myelin Hive is 100% off by default (both fetch and push).
    \\  Strict zero-logs: only chip type, quantization, and anonymous 0-ULP kernel schedules —
    \\  zero IPs, zero prompts, zero model names, zero weights.
    \\  Always forced off under --confidential or HF_HUB_OFFLINE=1.
    \\
;

pub const Action = enum {
    help,
    status,
    set_off,
    set_fetch,
    set_contribute,
    set_interval,
    sync_now,
};

pub const ParsedArgs = struct {
    action: Action,
    interval_minutes: ?u32 = null,
    config_path: ?[]const u8 = null,
    chip_sku: ?[]const u8 = null,
    json: bool = false,
};

pub const RuntimeHooks = struct {
    transport: ?hive_sync.Transport = null,
    pinned_pub_key: [32]u8 = hive_sync.default_pinned_pub_key,
    allow_loopback_http: bool = false,
    now_ms: ?i64 = null,
};

/// Parses `tensorfold settings ...` arguments (`args` is everything after `settings`).
pub fn parseArgs(args: []const []const u8) ?ParsedArgs {
    if (args.len == 0) return .{ .action = .help };
    if (args.len == 1 and (std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h"))) {
        return .{ .action = .help };
    }
    if (!std.mem.eql(u8, args[0], "hive")) return null;
    if (args.len == 1) return .{ .action = .status };
    if (std.mem.eql(u8, args[1], "--help") or std.mem.eql(u8, args[1], "-h")) {
        return .{ .action = .help };
    }

    var out: ParsedArgs = .{ .action = .status };
    var idx: usize = 2;
    const sub = args[1];
    if (std.mem.eql(u8, sub, "status")) {
        out.action = .status;
    } else if (std.mem.eql(u8, sub, "off")) {
        out.action = .set_off;
    } else if (std.mem.eql(u8, sub, "fetch")) {
        out.action = .set_fetch;
    } else if (std.mem.eql(u8, sub, "contribute")) {
        out.action = .set_contribute;
    } else if (std.mem.eql(u8, sub, "sync")) {
        out.action = .sync_now;
    } else if (std.mem.eql(u8, sub, "interval")) {
        if (idx >= args.len) return null;
        const mins = parseStrictInterval(args[idx]) orelse return null;
        out.action = .set_interval;
        out.interval_minutes = mins;
        idx += 1;
    } else {
        return null;
    }

    while (idx < args.len) : (idx += 1) {
        const flag = args[idx];
        if (std.mem.eql(u8, flag, "--json")) {
            out.json = true;
        } else if (std.mem.eql(u8, flag, "--help") or std.mem.eql(u8, flag, "-h")) {
            out.action = .help;
        } else if (std.mem.eql(u8, flag, "--config")) {
            if (idx + 1 >= args.len or args[idx + 1].len == 0) return null;
            idx += 1;
            out.config_path = args[idx];
        } else if (std.mem.eql(u8, flag, "--chip")) {
            if (idx + 1 >= args.len or args[idx + 1].len == 0) return null;
            idx += 1;
            out.chip_sku = args[idx];
        } else {
            return null;
        }
    }
    return out;
}

fn parseStrictInterval(raw: []const u8) ?u32 {
    if (raw.len == 0 or raw.len > 4) return null;
    for (raw) |ch| if (!std.ascii.isDigit(ch)) return null;
    const mins = std.fmt.parseInt(u32, raw, 10) catch return null;
    if (mins < hive_settings.min_interval_minutes or mins > hive_settings.max_interval_minutes) return null;
    return mins;
}

/// Entry point invoked from `cli.dispatch` for `tensorfold settings ...`.
pub fn run(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err: *std.Io.Writer,
    env: *const std.process.Environ.Map,
    args: []const []const u8,
) !u8 {
    return runWithHooks(a, io, out, err, env, args, .{});
}

/// Testable entry point supporting mock transport and pinned test Ed25519 key injection.
pub fn runWithHooks(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err: *std.Io.Writer,
    env: *const std.process.Environ.Map,
    args: []const []const u8,
    hooks: RuntimeHooks,
) !u8 {
    const parsed = parseArgs(args) orelse {
        try err.writeAll(usage);
        return 2;
    };
    if (parsed.action == .help) {
        try out.writeAll(usage);
        return 0;
    }

    const config_path = if (parsed.config_path) |p|
        try a.dupe(u8, p)
    else
        hive_settings.defaultConfigPath(a, env) catch {
            try err.writeAll("tensorfold settings: cannot resolve config path (set HOME or XDG_CONFIG_HOME, or pass --config PATH)\n");
            return 1;
        };
    defer a.free(config_path);

    const hub_offline = hive_settings.isHubOfflineEnv(env);
    var loaded = hive_settings.loadWithOptions(a, io, config_path, hooks.allow_loopback_http);
    defer loaded.deinit(a);

    switch (parsed.action) {
        .help => unreachable,
        .status => {
            try writeStatus(out, loaded.settings, loaded.status, config_path, hub_offline, parsed.json);
            return 0;
        },
        .set_off => {
            loaded.settings.mode = .off;
            if (!saveOrReport(a, io, err, config_path, loaded.settings, hooks.allow_loopback_http)) return 1;
            try writeModeUpdated(out, loaded.settings, config_path, hub_offline, parsed.json);
            return 0;
        },
        .set_fetch => {
            loaded.settings.mode = .fetch;
            if (!saveOrReport(a, io, err, config_path, loaded.settings, hooks.allow_loopback_http)) return 1;
            try writeModeUpdated(out, loaded.settings, config_path, hub_offline, parsed.json);
            return 0;
        },
        .set_contribute => {
            loaded.settings.mode = .contribute;
            if (!saveOrReport(a, io, err, config_path, loaded.settings, hooks.allow_loopback_http)) return 1;
            try writeModeUpdated(out, loaded.settings, config_path, hub_offline, parsed.json);
            return 0;
        },
        .set_interval => {
            loaded.settings.interval_minutes = hive_settings.clampInterval(parsed.interval_minutes.?);
            if (!saveOrReport(a, io, err, config_path, loaded.settings, hooks.allow_loopback_http)) return 1;
            try writeModeUpdated(out, loaded.settings, config_path, hub_offline, parsed.json);
            return 0;
        },
        .sync_now => {
            return runSyncNow(a, io, out, err, loaded.settings, config_path, parsed.chip_sku, hub_offline, parsed.json, hooks);
        },
    }
}

fn saveOrReport(
    a: Allocator,
    io: std.Io,
    err: *std.Io.Writer,
    config_path: []const u8,
    settings: hive_settings.Settings,
    allow_loopback_http: bool,
) bool {
    hive_settings.saveWithOptions(a, io, config_path, settings, allow_loopback_http) catch |e| {
        err.print("tensorfold settings: refused to save {s} ({s})\n", .{ config_path, @errorName(e) }) catch {};
        return false;
    };
    return true;
}

fn runSyncNow(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err: *std.Io.Writer,
    saved: hive_settings.Settings,
    config_path: []const u8,
    chip_override: ?[]const u8,
    hub_offline: bool,
    json_mode: bool,
    hooks: RuntimeHooks,
) !u8 {
    if (hub_offline) {
        if (json_mode) {
            try out.writeAll("{\"ok\":false,\"error\":\"hub_offline\",\"message\":\"Myelin Hive sync is disabled while HF_HUB_OFFLINE is set.\",\"zero_logs\":true}\n");
        } else {
            try err.writeAll("tensorfold settings hive sync: refused because HF_HUB_OFFLINE is set.\n");
        }
        return 1;
    }
    if (saved.mode == .off) {
        if (json_mode) {
            try out.writeAll("{\"ok\":false,\"error\":\"hive_mode_off\",\"message\":\"Myelin Hive is off by default (both fetch and push). Run `tensorfold settings hive fetch` or `tensorfold settings hive contribute` to opt in.\",\"zero_logs\":true}\n");
        } else {
            try err.writeAll(
                "Myelin Hive is off by default (both fetch and push). Opt in first:\n" ++
                    "  tensorfold settings hive fetch       (fetch verified 0-ULP schedules every 30m; never pushes)\n" ++
                    "  tensorfold settings hive contribute  (fetch every 30m + push locally proven >=2% 0-ULP wins)\n",
            );
        }
        return 1;
    }

    const chip_sku = chip_override orelse defaultHostChipSku();
    if (!hive_schema.isValidChipSku(chip_sku)) {
        try err.print("tensorfold settings hive sync: invalid --chip SKU \"{s}\"\n", .{chip_sku});
        return 2;
    }

    var cloned: hive_settings.Settings = .{
        .mode = saved.mode,
        .interval_minutes = saved.interval_minutes,
    };
    var cloned_owned = true;
    errdefer if (cloned_owned) cloned.deinit(a);
    try cloned.setEndpoint(a, saved.endpoint, hooks.allow_loopback_http);

    var ctrl = try hive_sync.Controller.init(chip_sku, cloned, false, hub_offline, hooks.pinned_pub_key);
    cloned_owned = false;
    ctrl.allow_loopback_http = hooks.allow_loopback_http;
    defer ctrl.deinit(a);

    var http_tr: hive_sync.HttpTransport = .{ .io = io };
    const tr = hooks.transport orelse http_tr.transport();
    const now_ms = hooks.now_ms orelse @as(i64, @intCast(@divTrunc(std.Io.Clock.real.now(io).toNanoseconds(), std.time.ns_per_ms)));

    const res = ctrl.forceSyncNow(a, now_ms, tr, null, &.{}) catch |e| {
        if (json_mode) {
            try out.print("{{\"ok\":false,\"error\":\"{s}\",\"config_path\":", .{@errorName(e)});
            try hive_schema.writeJsonString(out, config_path);
            try out.writeAll(",\"zero_logs\":true}\n");
        } else {
            try err.print("tensorfold settings hive sync: sync failed ({s})\n", .{@errorName(e)});
        }
        return 1;
    };

    if (json_mode) {
        try out.print(
            "{{\"ok\":true,\"mode\":\"{s}\",\"chip_sku\":\"{s}\",\"manifest_revision\":{d},\"winners_seen\":{d},\"zero_logs\":true}}\n",
            .{ res.effective_mode.name(), chip_sku, res.manifest_revision, res.winners_seen },
        );
    } else {
        try out.print(
            "Myelin Hive sync complete (mode={s}, chip={s}, revision={d}, verified_winners={d}, zero-logs=true)\n",
            .{ res.effective_mode.name(), chip_sku, res.manifest_revision, res.winners_seen },
        );
    }
    return 0;
}

fn writeStatus(
    out: *std.Io.Writer,
    s: hive_settings.Settings,
    load_status: hive_settings.LoadStatus,
    config_path: []const u8,
    hub_offline: bool,
    json_mode: bool,
) !void {
    const eff = hive_settings.effectiveMode(s.mode, false, hub_offline);
    const interval = hive_settings.clampInterval(s.interval_minutes);
    if (json_mode) {
        try out.print(
            "{{\"mode\":\"{s}\",\"effective_mode\":\"{s}\",\"interval_minutes\":{d},\"endpoint\":",
            .{ s.mode.name(), eff.name(), interval },
        );
        try hive_schema.writeJsonString(out, s.endpoint);
        try out.writeAll(",\"config_path\":");
        try hive_schema.writeJsonString(out, config_path);
        try out.print(",\"load_status\":\"{s}\",\"hub_offline\":{},\"default_off\":true,\"zero_logs\":true,\"privacy\":", .{
            @tagName(load_status),
            hub_offline,
        });
        try hive_schema.writeJsonString(out, hive_settings.zero_logs_notice);
        try out.writeAll("}\n");
        return;
    }

    try out.print(
        \\Myelin Hive status
        \\  Mode:            {s}
        \\  Effective state: {s}{s}
        \\  Interval:        {d} minutes (allowed: 5..1440, default: 30)
        \\  Endpoint:        {s}
        \\  Config:          {s}
        \\  Privacy:         {s}
        \\
    , .{
        s.mode.name(),
        eff.name(),
        if (hub_offline) " (overridden by HF_HUB_OFFLINE)" else "",
        interval,
        s.endpoint,
        config_path,
        hive_settings.zero_logs_notice,
    });
}

fn writeModeUpdated(
    out: *std.Io.Writer,
    s: hive_settings.Settings,
    config_path: []const u8,
    hub_offline: bool,
    json_mode: bool,
) !void {
    try writeStatus(out, s, .ok, config_path, hub_offline, json_mode);
}

fn defaultHostChipSku() []const u8 {
    return switch (builtin.os.tag) {
        .macos => "apple-silicon",
        .linux => if (builtin.cpu.arch == .aarch64) "linux-aarch64" else "linux-x86_64",
        .windows => "windows-x86_64",
        else => "generic-host",
    };
}
