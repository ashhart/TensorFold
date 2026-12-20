//! CLI argument parsing, URL validation, and reproducible command formatting for `tensorfold bench`.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const default_url = "http://127.0.0.1:8080";
pub const default_max_tokens: u32 = 128;
pub const default_timeout_s: u32 = 120;
pub const default_seed: u64 = 20261220;
pub const max_max_tokens: u32 = 8192;
pub const min_max_tokens: u32 = 4;
pub const max_timeout_s: u32 = 3600;
pub const max_concurrency: u32 = 64;
pub const max_concurrency_levels: usize = 12;
pub const min_prompt_tokens: u32 = 64;
pub const max_prompt_tokens: u32 = 131072;
pub const max_prompt_sizes: usize = 16;

pub const default_concurrency = [_]u32{ 1, 4, 16 };
pub const default_prompt_tokens = [_]u32{ 512, 2048, 8192 };

pub const usage =
    \\usage: tensorfold bench [--url URL] [options]
    \\       tensorfold bench --help
    \\
    \\options:
    \\  --url URL                     Server base URL (default: http://127.0.0.1:8080)
    \\  --model MODEL                 Served model ID (auto-detected from /health if omitted)
    \\  --api-key-file PATH           Read Bearer API key from file (never echoed in output)
    \\  --compare-url URL             Optional second server URL for SHA-256 exactness parity
    \\  --compare-api-key-file PATH   Optional Bearer API key file for --compare-url
    \\  --suite NAME                  standard|prefill|decode|concurrency|cache|exactness (default: standard)
    \\  --concurrency LIST            Comma-separated concurrency levels (default: 1,4,16)
    \\  --prompt-tokens LIST          Comma-separated prompt token sizes (default: 512,2048,8192)
    \\  --max-tokens N                Max output tokens per decode/concurrency request (default: 128)
    \\  --timeout SECONDS             Deadline per HTTP request in seconds (default: 120)
    \\  --seed N                      Deterministic prompt suite seed (default: 20261220)
    \\  --out PATH                    Write canonical JSON benchmark receipt to PATH
    \\  --markdown PATH               Write reproducible Markdown summary table to PATH
    \\  --json                        Emit canonical JSON receipt to stdout
    \\  --help, -h                    Show this help text
    \\
;

pub const Action = enum { help, run };

pub const SuiteKind = enum {
    standard,
    prefill,
    decode,
    concurrency,
    cache,
    exactness,

    pub fn label(self: SuiteKind) []const u8 {
        return switch (self) {
            .standard => "standard",
            .prefill => "prefill",
            .decode => "decode",
            .concurrency => "concurrency",
            .cache => "cache",
            .exactness => "exactness",
        };
    }

    pub fn parse(text: []const u8) ?SuiteKind {
        if (std.mem.eql(u8, text, "standard")) return .standard;
        if (std.mem.eql(u8, text, "prefill")) return .prefill;
        if (std.mem.eql(u8, text, "decode")) return .decode;
        if (std.mem.eql(u8, text, "concurrency")) return .concurrency;
        if (std.mem.eql(u8, text, "cache")) return .cache;
        if (std.mem.eql(u8, text, "exactness")) return .exactness;
        return null;
    }

    pub fn runsPrefill(self: SuiteKind) bool {
        return self == .standard or self == .prefill;
    }

    pub fn runsDecode(self: SuiteKind) bool {
        return self == .standard or self == .decode;
    }

    pub fn runsConcurrency(self: SuiteKind) bool {
        return self == .standard or self == .concurrency;
    }

    pub fn runsCache(self: SuiteKind) bool {
        return self == .standard or self == .cache;
    }

    pub fn runsExactness(self: SuiteKind) bool {
        return self == .standard or self == .exactness;
    }
};

pub const Options = struct {
    action: Action = .run,
    url: []const u8 = default_url,
    model: ?[]const u8 = null,
    api_key_file: ?[]const u8 = null,
    compare_url: ?[]const u8 = null,
    compare_api_key_file: ?[]const u8 = null,
    suite: SuiteKind = .standard,
    concurrency: []const u32 = &default_concurrency,
    prompt_tokens: []const u32 = &default_prompt_tokens,
    max_tokens: u32 = default_max_tokens,
    timeout_s: u32 = default_timeout_s,
    seed: u64 = default_seed,
    out_path: ?[]const u8 = null,
    markdown_path: ?[]const u8 = null,
    json: bool = false,
};

pub fn hasControlChar(text: []const u8) bool {
    for (text) |ch| if (ch < 0x20 or ch == 0x7f) return true;
    return false;
}

/// Validates an explicit HTTP(S) base URL with no embedded credentials, query, fragment, or control bytes.
pub fn isValidHttpUrl(text: []const u8) bool {
    const trimmed = std.mem.trimEnd(u8, text, "/");
    if (trimmed.len == 0) return false;
    for (trimmed) |ch| if (ch <= 0x20 or ch == 0x7f) return false;
    const uri = std.Uri.parse(trimmed) catch return false;
    const is_http = std.ascii.eqlIgnoreCase(uri.scheme, "http") or std.ascii.eqlIgnoreCase(uri.scheme, "https");
    if (!is_http or uri.user != null or uri.password != null) return false;
    const host = (uri.host orelse return false).percent_encoded;
    if (host.len == 0 or uri.query != null or uri.fragment != null) return false;
    return true;
}

/// True when `url` targets a loopback host (`127.0.0.1`, `localhost`, `[::1]`, or `127.*`).
pub fn isLoopbackUrl(url: []const u8) bool {
    const uri = std.Uri.parse(url) catch return false;
    const host = (uri.host orelse return false).percent_encoded;
    if (std.ascii.eqlIgnoreCase(host, "localhost")) return true;
    if (std.mem.eql(u8, host, "::1") or std.mem.eql(u8, host, "[::1]")) return true;
    if (std.mem.startsWith(u8, host, "127.")) return true;
    return false;
}

fn parseU32List(a: Allocator, text: []const u8, min_val: u32, max_val: u32, max_items: usize) ?[]u32 {
    if (text.len == 0 or hasControlChar(text)) return null;
    var list: std.ArrayList(u32) = .empty;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |raw| {
        if (raw.len == 0) return null;
        const val = std.fmt.parseInt(u32, raw, 10) catch return null;
        if (val < min_val or val > max_val) return null;
        for (list.items) |prev| if (prev == val) return null;
        if (list.items.len >= max_items) return null;
        list.append(a, val) catch return null;
    }
    if (list.items.len == 0) return null;
    return list.toOwnedSlice(a) catch null;
}

fn splitFlag(arg: []const u8) struct { name: []const u8, inline_val: ?[]const u8 } {
    if (std.mem.startsWith(u8, arg, "--")) {
        if (std.mem.indexOfScalar(u8, arg, '=')) |eq| {
            return .{ .name = arg[0..eq], .inline_val = arg[eq + 1 ..] };
        }
    }
    return .{ .name = arg, .inline_val = null };
}

fn nextValue(args: []const []const u8, i: *usize, inline_val: ?[]const u8) ?[]const u8 {
    if (inline_val) |v| return v;
    if (i.* + 1 >= args.len) return null;
    i.* += 1;
    return args[i.*];
}

/// Parses argv slice after `bench`; returns null on malformed flags, invalid URLs, or out-of-range settings.
pub fn parseArgs(a: Allocator, args: []const []const u8) ?Options {
    var opts: Options = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            return if (args.len == 1) .{ .action = .help } else null;
        }
        const f = splitFlag(arg);
        if (std.mem.eql(u8, f.name, "--json")) {
            if (f.inline_val != null) return null;
            opts.json = true;
        } else if (std.mem.eql(u8, f.name, "--url")) {
            const val = nextValue(args, &i, f.inline_val) orelse return null;
            const trimmed = std.mem.trimEnd(u8, val, "/");
            if (!isValidHttpUrl(trimmed)) return null;
            opts.url = trimmed;
        } else if (std.mem.eql(u8, f.name, "--compare-url")) {
            const val = nextValue(args, &i, f.inline_val) orelse return null;
            const trimmed = std.mem.trimEnd(u8, val, "/");
            if (!isValidHttpUrl(trimmed)) return null;
            opts.compare_url = trimmed;
        } else if (std.mem.eql(u8, f.name, "--model")) {
            const val = nextValue(args, &i, f.inline_val) orelse return null;
            if (val.len == 0 or hasControlChar(val)) return null;
            opts.model = val;
        } else if (std.mem.eql(u8, f.name, "--api-key-file")) {
            const val = nextValue(args, &i, f.inline_val) orelse return null;
            if (val.len == 0 or hasControlChar(val)) return null;
            opts.api_key_file = val;
        } else if (std.mem.eql(u8, f.name, "--compare-api-key-file")) {
            const val = nextValue(args, &i, f.inline_val) orelse return null;
            if (val.len == 0 or hasControlChar(val)) return null;
            opts.compare_api_key_file = val;
        } else if (std.mem.eql(u8, f.name, "--suite")) {
            const val = nextValue(args, &i, f.inline_val) orelse return null;
            opts.suite = SuiteKind.parse(val) orelse return null;
        } else if (std.mem.eql(u8, f.name, "--concurrency")) {
            const val = nextValue(args, &i, f.inline_val) orelse return null;
            opts.concurrency = parseU32List(a, val, 1, max_concurrency, max_concurrency_levels) orelse return null;
        } else if (std.mem.eql(u8, f.name, "--prompt-tokens")) {
            const val = nextValue(args, &i, f.inline_val) orelse return null;
            opts.prompt_tokens = parseU32List(
                a,
                val,
                min_prompt_tokens,
                max_prompt_tokens,
                max_prompt_sizes,
            ) orelse return null;
        } else if (std.mem.eql(u8, f.name, "--max-tokens")) {
            const val = nextValue(args, &i, f.inline_val) orelse return null;
            const n = std.fmt.parseInt(u32, val, 10) catch return null;
            if (n < min_max_tokens or n > max_max_tokens) return null;
            opts.max_tokens = n;
        } else if (std.mem.eql(u8, f.name, "--timeout")) {
            const val = nextValue(args, &i, f.inline_val) orelse return null;
            const n = std.fmt.parseInt(u32, val, 10) catch return null;
            if (n == 0 or n > max_timeout_s) return null;
            opts.timeout_s = n;
        } else if (std.mem.eql(u8, f.name, "--seed")) {
            const val = nextValue(args, &i, f.inline_val) orelse return null;
            opts.seed = std.fmt.parseInt(u64, val, 10) catch return null;
        } else if (std.mem.eql(u8, f.name, "--out")) {
            const val = nextValue(args, &i, f.inline_val) orelse return null;
            if (val.len == 0 or hasControlChar(val)) return null;
            opts.out_path = val;
        } else if (std.mem.eql(u8, f.name, "--markdown")) {
            const val = nextValue(args, &i, f.inline_val) orelse return null;
            if (val.len == 0 or hasControlChar(val)) return null;
            opts.markdown_path = val;
        } else {
            return null;
        }
    }
    if (opts.compare_api_key_file != null and opts.compare_url == null) return null;
    return opts;
}

/// Formats a reproducible CLI invocation with API key files redacted so no secrets or private paths leak.
pub fn formatReproducibleCommand(a: Allocator, opts: Options, resolved_model: []const u8) Allocator.Error![]u8 {
    return formatReproducibleCommandWithSecrets(a, opts, resolved_model, &.{});
}

pub fn formatReproducibleCommandWithSecrets(a: Allocator, opts: Options, resolved_model: []const u8, secrets: []const []const u8) Allocator.Error![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    w.writeAll("tensorfold bench --url ") catch return error.OutOfMemory;
    try privateArg(a, w, opts.url, secrets);
    if (resolved_model.len > 0) {
        w.writeAll(" --model ") catch return error.OutOfMemory;
        try privateArg(a, w, @import("bench_redact.zig").redactModelOrPathValue(resolved_model), secrets);
    }
    w.print(" --suite {s}", .{opts.suite.label()}) catch return error.OutOfMemory;
    if (opts.suite.runsPrefill() or opts.suite.runsCache()) {
        w.writeAll(" --prompt-tokens ") catch return error.OutOfMemory;
        for (opts.prompt_tokens, 0..) |tok, idx| {
            if (idx > 0) w.writeByte(',') catch return error.OutOfMemory;
            w.print("{d}", .{tok}) catch return error.OutOfMemory;
        }
    }
    if (opts.suite.runsConcurrency()) {
        w.writeAll(" --concurrency ") catch return error.OutOfMemory;
        for (opts.concurrency, 0..) |c, idx| {
            if (idx > 0) w.writeByte(',') catch return error.OutOfMemory;
            w.print("{d}", .{c}) catch return error.OutOfMemory;
        }
    }
    w.print(" --max-tokens {d} --seed {d} --timeout {d}", .{ opts.max_tokens, opts.seed, opts.timeout_s }) catch return error.OutOfMemory;
    if (opts.compare_url) |curl| {
        w.writeAll(" --compare-url ") catch return error.OutOfMemory;
        try privateArg(a, w, curl, secrets);
    }
    if (opts.api_key_file != null) {
        w.writeAll(" --api-key-file '<redacted>'") catch return error.OutOfMemory;
    }
    if (opts.compare_api_key_file != null) {
        w.writeAll(" --compare-api-key-file '<redacted>'") catch return error.OutOfMemory;
    }
    return out.toOwnedSlice();
}

fn shellArg(w: *std.Io.Writer, value: []const u8) Allocator.Error!void {
    w.writeByte('\'') catch return error.OutOfMemory;
    for (value) |byte| {
        if (byte == '\'') {
            w.writeAll("'\\''") catch return error.OutOfMemory;
        } else w.writeByte(byte) catch return error.OutOfMemory;
    }
    w.writeByte('\'') catch return error.OutOfMemory;
}

fn privateArg(a: Allocator, w: *std.Io.Writer, value: []const u8, secrets: []const []const u8) Allocator.Error!void {
    const safe = try @import("bench_redact.zig").text(a, value, secrets);
    defer a.free(safe);
    try shellArg(w, safe);
}
