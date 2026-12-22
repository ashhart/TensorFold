//! Pure-Zig Myelin Hive CLI argument parser and human/JSON status formatter.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const max_genome_id_bytes: usize = 64;
pub const max_registry_url_bytes = @import("hive_cli_url.zig").max_bytes;
pub const max_filter_bytes: usize = 64;
pub const max_status_text_bytes: usize = 256;
pub const idle_cadence_min_s: u32 = 2;
pub const idle_cadence_max_s: u32 = 600;
pub const thermal_budget_min_ms_per_min: u32 = 200;
pub const thermal_budget_max_ms_per_min: u32 = 60_000;
pub const default_idle_cadence_s: u32 = 30;
pub const default_thermal_budget_ms_per_min: u32 = 1_500;

pub const ParseError = error{
    MissingCommand,
    UnknownCommand,
    UnknownFlag,
    MissingFlagValue,
    MissingArgument,
    UnexpectedArgument,
    DuplicateFlag,
    InvalidGenomeId,
    InvalidRegistryUrl,
    InvalidFilter,
    InvalidCadence,
    InvalidThermalBudget,
    InvalidToggle,
};

pub const StatusOptions = struct { json: bool = false };

pub const ConfigPatch = struct {
    registry_url: ?[]const u8 = null,
    idle_cadence_s: ?u32 = null,
    thermal_budget_ms_per_min: ?u32 = null,
    publish: ?bool = null,
    verify: ?bool = null,
};

pub const SyncOptions = struct {
    chip: ?[]const u8 = null,
    arch: ?[]const u8 = null,
    backend: ?[]const u8 = null,
};

pub const Command = union(enum) {
    status: StatusOptions,
    enable,
    disable,
    config: ConfigPatch,
    sync: SyncOptions,
    verify: []const u8,
    publish: []const u8,
    help,
};

pub const Status = struct {
    enabled: bool = false,
    publish_enabled: bool = false,
    verify_enabled: bool = true,
    registry_url: []const u8 = "",
    idle_cadence_s: u32 = default_idle_cadence_s,
    thermal_budget_ms_per_min: u32 = default_thermal_budget_ms_per_min,
    spent_ms_this_window: u64 = 0,
    consecutive_failures: u32 = 0,
    next_backoff_s: u64 = 0,
    ticks: u64 = 0,
    syncs: u64 = 0,
    verifications: u64 = 0,
    votes: u64 = 0,
    promotions: u64 = 0,
    publications: u64 = 0,
    last_error: []const u8 = "",
};

pub fn validGenomeId(value: []const u8) bool {
    if (value.len == 0 or value.len > max_genome_id_bytes) return false;
    for (value) |c| {
        if (std.ascii.isAlphanumeric(c) or c == '_' or c == '-') continue;
        return false;
    }
    return true;
}

pub fn validFilterValue(value: []const u8) bool {
    if (value.len == 0 or value.len > max_filter_bytes) return false;
    if (std.mem.indexOf(u8, value, "..") != null) return false;
    for (value) |c| {
        if (std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.' or c == '+') continue;
        return false;
    }
    return true;
}

pub const validRegistryUrl = @import("hive_cli_url.zig").valid;

fn parseDecimal(text: []const u8) ?u32 {
    if (text.len == 0 or text.len > 5 or (text.len > 1 and text[0] == '0')) return null;
    var value: u32 = 0;
    for (text) |c| {
        if (!std.ascii.isDigit(c)) return null;
        value = value * 10 + (c - '0');
        if (value > thermal_budget_max_ms_per_min) return null;
    }
    return value;
}

fn parseToggle(text: []const u8) ?bool {
    if (std.mem.eql(u8, text, "on")) return true;
    if (std.mem.eql(u8, text, "off")) return false;
    return null;
}

fn looksLikeOption(arg: []const u8) bool {
    return arg.len >= 2 and arg[0] == '-' and arg[1] == '-';
}

fn expectNoArgs(args: []const []const u8) ParseError!void {
    for (args) |arg| {
        if (arg.len > 0 and arg[0] == '-') return error.UnknownFlag;
        return error.UnexpectedArgument;
    }
}

fn isConfigFlag(flag: []const u8) bool {
    return std.mem.eql(u8, flag, "--registry-url") or
        std.mem.eql(u8, flag, "--idle-cadence-s") or
        std.mem.eql(u8, flag, "--thermal-budget-ms") or
        std.mem.eql(u8, flag, "--publish") or
        std.mem.eql(u8, flag, "--verify");
}

fn isSyncFlag(flag: []const u8) bool {
    return std.mem.eql(u8, flag, "--chip") or
        std.mem.eql(u8, flag, "--arch") or
        std.mem.eql(u8, flag, "--backend");
}

fn parseConfig(args: []const []const u8) ParseError!ConfigPatch {
    var patch: ConfigPatch = .{};
    var i: usize = 0;
    while (i < args.len) {
        const flag = args[i];
        if (flag.len == 0 or flag[0] != '-') return error.UnexpectedArgument;
        if (!looksLikeOption(flag) or !isConfigFlag(flag)) return error.UnknownFlag;
        if (i + 1 >= args.len or looksLikeOption(args[i + 1])) return error.MissingFlagValue;
        const value = args[i + 1];
        i += 2;
        if (std.mem.eql(u8, flag, "--registry-url")) {
            if (patch.registry_url != null) return error.DuplicateFlag;
            if (!validRegistryUrl(value)) return error.InvalidRegistryUrl;
            patch.registry_url = value;
        } else if (std.mem.eql(u8, flag, "--idle-cadence-s")) {
            if (patch.idle_cadence_s != null) return error.DuplicateFlag;
            const n = parseDecimal(value) orelse return error.InvalidCadence;
            if (n < idle_cadence_min_s or n > idle_cadence_max_s) return error.InvalidCadence;
            patch.idle_cadence_s = n;
        } else if (std.mem.eql(u8, flag, "--thermal-budget-ms")) {
            if (patch.thermal_budget_ms_per_min != null) return error.DuplicateFlag;
            const n = parseDecimal(value) orelse return error.InvalidThermalBudget;
            if (n < thermal_budget_min_ms_per_min or n > thermal_budget_max_ms_per_min) return error.InvalidThermalBudget;
            patch.thermal_budget_ms_per_min = n;
        } else if (std.mem.eql(u8, flag, "--publish")) {
            if (patch.publish != null) return error.DuplicateFlag;
            patch.publish = parseToggle(value) orelse return error.InvalidToggle;
        } else if (std.mem.eql(u8, flag, "--verify")) {
            if (patch.verify != null) return error.DuplicateFlag;
            patch.verify = parseToggle(value) orelse return error.InvalidToggle;
        }
    }
    return patch;
}

fn parseSync(args: []const []const u8) ParseError!SyncOptions {
    var opts: SyncOptions = .{};
    var i: usize = 0;
    while (i < args.len) {
        const flag = args[i];
        if (flag.len == 0 or flag[0] != '-') return error.UnexpectedArgument;
        if (!looksLikeOption(flag) or !isSyncFlag(flag)) return error.UnknownFlag;
        if (i + 1 >= args.len or looksLikeOption(args[i + 1])) return error.MissingFlagValue;
        const value = args[i + 1];
        i += 2;
        if (!validFilterValue(value)) return error.InvalidFilter;
        if (std.mem.eql(u8, flag, "--chip")) {
            if (opts.chip != null) return error.DuplicateFlag;
            opts.chip = value;
        } else if (std.mem.eql(u8, flag, "--arch")) {
            if (opts.arch != null) return error.DuplicateFlag;
            opts.arch = value;
        } else if (std.mem.eql(u8, flag, "--backend")) {
            if (opts.backend != null) return error.DuplicateFlag;
            opts.backend = value;
        }
    }
    return opts;
}

fn parseGenomeArg(args: []const []const u8) ParseError![]const u8 {
    if (args.len == 0) return error.MissingArgument;
    const escaped = std.mem.eql(u8, args[0], "--");
    const values = if (escaped) args[1..] else args;
    if (values.len == 0) return error.MissingArgument;
    if (!escaped and values[0].len > 0 and values[0][0] == '-') return error.UnknownFlag;
    if (values.len > 1) {
        if (values[1].len > 0 and values[1][0] == '-') return error.UnknownFlag;
        return error.UnexpectedArgument;
    }
    if (!validGenomeId(values[0])) return error.InvalidGenomeId;
    return values[0];
}

/// Parses user arguments, excluding the program name.
pub fn parse(args: []const []const u8) ParseError!Command {
    if (args.len == 0) return error.MissingCommand;
    const name = args[0];
    if (std.mem.eql(u8, name, "status")) {
        var json = false;
        var seen = false;
        for (args[1..]) |arg| {
            if (std.mem.eql(u8, arg, "--json")) {
                if (seen) return error.DuplicateFlag;
                seen = true;
                json = true;
            } else if (arg.len > 0 and arg[0] == '-') {
                return error.UnknownFlag;
            } else return error.UnexpectedArgument;
        }
        return .{ .status = .{ .json = json } };
    }
    if (std.mem.eql(u8, name, "enable")) {
        try expectNoArgs(args[1..]);
        return .enable;
    }
    if (std.mem.eql(u8, name, "disable")) {
        try expectNoArgs(args[1..]);
        return .disable;
    }
    if (std.mem.eql(u8, name, "config")) return .{ .config = try parseConfig(args[1..]) };
    if (std.mem.eql(u8, name, "sync")) return .{ .sync = try parseSync(args[1..]) };
    if (std.mem.eql(u8, name, "verify")) return .{ .verify = try parseGenomeArg(args[1..]) };
    if (std.mem.eql(u8, name, "publish")) return .{ .publish = try parseGenomeArg(args[1..]) };
    if (std.mem.eql(u8, name, "help")) {
        try expectNoArgs(args[1..]);
        return .help;
    }
    return error.UnknownCommand;
}

/// Parses argv including the program name at index 0.
pub fn parseArgv(argv: []const []const u8) ParseError!Command {
    if (argv.len == 0) return error.MissingCommand;
    return parse(argv[1..]);
}

const safe_status_errors = [_][]const u8{
    "HiveDisabled",         "PublishDisabled",  "VerifyDisabled",         "HiveBusy",         "ConfigChanged",
    "InvalidGenomeId",      "SignatureInvalid", "DigestInvalid",          "BenchmarkFailed",  "NotBitExact",
    "InvalidGain",          "InvalidElapsed",   "ThermalBudgetExhausted", "ClientFailure",    "StoreFailure",
    "NotVerified",          "OutOfMemory",      "Timeout",                "TransportFailure", "UrlRefused",
    "HttpStatus",           "ResponseTooLarge", "RedirectRefused",        "InvalidResponse",  "InvalidJson",
    "InvalidAuthorization",
};

fn sanitizeText(input: []const u8) []const u8 {
    if (input.len == 0) return "";
    for (safe_status_errors) |known| if (std.mem.eql(u8, input, known)) return known;
    return "[redacted]";
}

fn sanitizeUrl(input: []const u8, out: []u8) []const u8 {
    if (input.len == 0) return "";
    if (input.len > max_registry_url_bytes) return "[redacted]";
    for (input) |c| if (c < 0x21 or c >= 0x7f or c == '\\' or c == '%') return "[redacted]";
    const secure = std.ascii.startsWithIgnoreCase(input, "https://");
    const start: usize = if (secure) 8 else if (std.ascii.startsWithIgnoreCase(input, "http://")) 7 else return "[redacted]";
    const end = start + (std.mem.indexOfAny(u8, input[start..], "/?#") orelse (input.len - start));
    const auth = input[start..end];
    const host = if (std.mem.lastIndexOfScalar(u8, auth, 0x40)) |at| auth[at + 1 ..] else auth;
    const scheme = if (secure) "https://" else "http://";
    if (scheme.len + host.len > out.len) return "[redacted]";
    @memcpy(out[0..scheme.len], scheme);
    @memcpy(out[scheme.len..][0..host.len], host);
    const origin = out[0 .. scheme.len + host.len];
    if (!validRegistryUrl(origin)) return "[redacted]";
    return origin;
}

pub fn formatStatusHuman(allocator: Allocator, status: Status) Allocator.Error![]u8 {
    return renderStatusHuman(allocator, status) catch |err| switch (err) {
        error.WriteFailed, error.OutOfMemory => return error.OutOfMemory,
    };
}

fn renderStatusHuman(allocator: Allocator, status: Status) ![]u8 {
    var url_buf: [max_registry_url_bytes + 1]u8 = undefined;
    const url = sanitizeUrl(status.registry_url, &url_buf);
    const last_error = sanitizeText(status.last_error);
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("Myelin Hive status\n");
    try w.print("  enabled: {s}\n", .{if (status.enabled) "on" else "off"});
    try w.print("  publish: {s}\n", .{if (status.publish_enabled) "on" else "off"});
    try w.print("  verify: {s}\n", .{if (status.verify_enabled) "on" else "off"});
    try w.print("  registry_url: {s}\n", .{if (url.len == 0) "(none)" else url});
    try w.print("  idle_cadence_s: {d}\n", .{status.idle_cadence_s});
    try w.print("  thermal_budget_ms_per_min: {d}\n", .{status.thermal_budget_ms_per_min});
    try w.print("  spent_ms_this_window: {d}\n", .{status.spent_ms_this_window});
    try w.print("  consecutive_failures: {d}\n", .{status.consecutive_failures});
    try w.print("  next_backoff_s: {d}\n", .{status.next_backoff_s});
    try w.print("  ticks: {d}\n", .{status.ticks});
    try w.print("  syncs: {d}\n", .{status.syncs});
    try w.print("  verifications: {d}\n", .{status.verifications});
    try w.print("  votes: {d}\n", .{status.votes});
    try w.print("  promotions: {d}\n", .{status.promotions});
    try w.print("  publications: {d}\n", .{status.publications});
    try w.print("  last_error: {s}\n", .{if (last_error.len == 0) "(none)" else last_error});
    return out.toOwnedSlice();
}

pub fn formatStatusJson(allocator: Allocator, status: Status) Allocator.Error![]u8 {
    return renderStatusJson(allocator, status) catch |err| switch (err) {
        error.WriteFailed, error.OutOfMemory => return error.OutOfMemory,
    };
}

fn renderStatusJson(allocator: Allocator, status: Status) ![]u8 {
    var url_buf: [max_registry_url_bytes + 1]u8 = undefined;
    const url = sanitizeUrl(status.registry_url, &url_buf);
    const last_error = sanitizeText(status.last_error);
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try std.json.Stringify.value(.{
        .enabled = status.enabled,
        .publish_enabled = status.publish_enabled,
        .verify_enabled = status.verify_enabled,
        .registry_url = url,
        .idle_cadence_s = status.idle_cadence_s,
        .thermal_budget_ms_per_min = status.thermal_budget_ms_per_min,
        .spent_ms_this_window = status.spent_ms_this_window,
        .consecutive_failures = status.consecutive_failures,
        .next_backoff_s = status.next_backoff_s,
        .ticks = status.ticks,
        .syncs = status.syncs,
        .verifications = status.verifications,
        .votes = status.votes,
        .promotions = status.promotions,
        .publications = status.publications,
        .last_error = last_error,
    }, .{}, &out.writer);
    return out.toOwnedSlice();
}

pub fn formatHelp() []const u8 {
    return
    \\usage: myelin-hive <command> [options]
    \\
    \\commands:
    \\  status [--json]                 show Hive state as text or JSON
    \\  enable                          enable idle Hive work
    \\  disable                         disable idle Hive work
    \\  config [options]                update Hive configuration
    \\    --registry-url URL            public HTTPS registry or explicit loopback HTTP
    \\    --idle-cadence-s N            idle cadence seconds (2..600)
    \\    --thermal-budget-ms N         thermal budget ms per minute (200..60000)
    \\    --publish on|off              allow publishing verified genomes
    \\    --verify on|off               enable local verification work
    \\  sync [options]                  queue a bounded sync
    \\    --chip NAME                   filter by chip
    \\    --arch NAME                   filter by architecture
    \\    --backend NAME                filter by backend
    \\  verify GENOME_ID                verify a genome locally
    \\  publish GENOME_ID               request publication of a genome
    \\  help                            show this help
    \\
    \\Genome ids must match [A-Za-z0-9_-]{1,64}. Tokens and secrets are never
    \\accepted or echoed by this command line.
    \\Use -- before a genome id that starts with a dash.
    ;
}

pub fn formatError(err: anyerror) []const u8 {
    return switch (err) {
        error.MissingCommand => "error: missing command; run help",
        error.UnknownCommand => "error: unknown command; run help",
        error.UnknownFlag => "error: unknown option; run help",
        error.MissingFlagValue => "error: option requires a value",
        error.MissingArgument => "error: missing required argument",
        error.UnexpectedArgument => "error: unexpected argument",
        error.DuplicateFlag => "error: duplicate option",
        error.InvalidGenomeId => "error: genome id must match [A-Za-z0-9_-]{1,64}",
        error.InvalidRegistryUrl => "error: registry url requires public HTTPS or explicit loopback HTTP without credentials or traversal",
        error.InvalidFilter => "error: filter value must match [A-Za-z0-9._+-]{1,64}",
        error.InvalidCadence => "error: idle cadence must be an integer in 2..600 seconds",
        error.InvalidThermalBudget => "error: thermal budget must be an integer in 200..60000 ms per minute",
        error.InvalidToggle => "error: toggle value must be on or off",
        error.OutOfMemory => "error: out of memory",
        else => "error: invalid command line",
    };
}
