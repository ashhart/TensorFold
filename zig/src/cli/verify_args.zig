//! CLI flag parsing and terminal summary rendering for `tensorfold verify`.

const std = @import("std");
const seal = @import("verify_seal.zig");

pub const default_url = "http://127.0.0.1:8080";
pub const default_max_tokens: u32 = 64;
pub const default_concurrency: u32 = 4;
pub const max_concurrency: u32 = 32;
pub const default_timeout_s: u32 = 120;
pub const max_timeout_s: u32 = 3600;

pub const default_prompt =
    "Write a concise deterministic explanation of how SHA-256 processes a 512-bit message block in four steps.";

pub const usage =
    \\usage: tensorfold verify --model MODEL [--url URL] [options]
    \\       tensorfold verify --check-seal FILE.json [--json]
    \\       tensorfold verify --help
    \\
    \\options:
    \\  --url URL           Server base URL (default: http://127.0.0.1:8080)
    \\  --cold-url URL      Optional uncached server URL for resumed_equals_fresh
    \\  --model MODEL       Served model identifier (required unless --check-seal)
    \\  --api-key KEY       Optional Bearer API key (falls back to TENSORFOLD_API_KEY)
    \\  --prompt TEXT       Deterministic prompt to verify
    \\  --max-tokens N      Maximum completion tokens per check (default: 64)
    \\  --concurrency N     Concurrent lanes for concurrent_equals_solo (default: 4)
    \\  --logprobs          Require top-5 logprobs for every token; bind their digest into the seal
    \\  --timeout SECONDS   Deadline per request: connect, send and full reply (default: 120)
    \\  --checks LIST       Subset of checks: repeat,drafted,resumed,concurrent
    \\  --out PATH          Write the self-digested exactness seal JSON to PATH
    \\  --json              Emit the exactness seal JSON receipt to stdout
    \\  --check-seal PATH   Verify a previously emitted exactness seal JSON file
    \\  --help, -h          Show this help text
    \\
;

pub const Action = enum { help, run, check_seal };

pub const CheckMask = struct {
    repeat_deterministic: bool = true,
    drafted_equals_plain: bool = true,
    resumed_equals_fresh: bool = true,
    concurrent_equals_solo: bool = true,

    pub const none: CheckMask = .{
        .repeat_deterministic = false,
        .drafted_equals_plain = false,
        .resumed_equals_fresh = false,
        .concurrent_equals_solo = false,
    };

    pub fn any(self: CheckMask) bool {
        return self.repeat_deterministic or self.drafted_equals_plain or
            self.resumed_equals_fresh or self.concurrent_equals_solo;
    }

    pub fn enable(self: *CheckMask, check: seal.CheckName) void {
        switch (check) {
            .repeat_deterministic => self.repeat_deterministic = true,
            .drafted_equals_plain => self.drafted_equals_plain = true,
            .resumed_equals_fresh => self.resumed_equals_fresh = true,
            .concurrent_equals_solo => self.concurrent_equals_solo = true,
        }
    }
};

pub const Options = struct {
    action: Action = .run,
    url: []const u8 = default_url,
    cold_url: ?[]const u8 = null,
    model: []const u8 = "",
    api_key: ?[]const u8 = null,
    prompt: []const u8 = default_prompt,
    max_tokens: u32 = default_max_tokens,
    concurrency: u32 = default_concurrency,
    logprobs: bool = false,
    timeout_s: u32 = default_timeout_s,
    checks: CheckMask = .{},
    out_path: ?[]const u8 = null,
    check_seal_path: ?[]const u8 = null,
    json: bool = false,
};

fn hasControlChar(text: []const u8) bool {
    for (text) |ch| if (ch < 0x20 or ch == 0x7f) return true;
    return false;
}

fn isValidHttpUrl(text: []const u8) bool {
    const trimmed = std.mem.trimEnd(u8, text, "/");
    const uri = std.Uri.parse(trimmed) catch return false;
    const is_http = std.ascii.eqlIgnoreCase(uri.scheme, "http") or std.ascii.eqlIgnoreCase(uri.scheme, "https");
    if (!is_http or uri.user != null or uri.password != null) return false;
    const host = (uri.host orelse return false).percent_encoded;
    if (host.len == 0 or uri.query != null or uri.fragment != null) return false;
    for (trimmed) |ch| if (ch <= 0x20 or ch == 0x7f) return false;
    return true;
}

fn parseChecks(list: []const u8) ?CheckMask {
    if (list.len == 0) return null;
    var mask = CheckMask.none;
    var it = std.mem.splitScalar(u8, list, ',');
    while (it.next()) |raw| {
        const item = std.mem.trim(u8, raw, " \t");
        if (item.len == 0) return null;
        if (std.mem.eql(u8, item, "all")) {
            mask = .{};
            continue;
        }
        const check = seal.CheckName.parse(item) orelse return null;
        mask.enable(check);
    }
    return if (mask.any()) mask else null;
}

/// Parses argv slice after `verify`; returns null on malformed flags or conflicting options.
pub fn parseArgs(args: []const []const u8) ?Options {
    if (args.len == 0) return null;
    var opts: Options = .{};
    var saw_run_flag = false;
    var saw_check_seal = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            return if (args.len == 1) .{ .action = .help } else null;
        } else if (std.mem.eql(u8, arg, "--check-seal")) {
            if (saw_check_seal or i + 1 >= args.len) return null;
            i += 1;
            if (args[i].len == 0 or hasControlChar(args[i])) return null;
            opts.action = .check_seal;
            opts.check_seal_path = args[i];
            saw_check_seal = true;
        } else if (std.mem.eql(u8, arg, "--url")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            const trimmed = std.mem.trimEnd(u8, args[i], "/");
            if (!isValidHttpUrl(trimmed)) return null;
            opts.url = trimmed;
            saw_run_flag = true;
        } else if (std.mem.eql(u8, arg, "--cold-url")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            const trimmed = std.mem.trimEnd(u8, args[i], "/");
            if (!isValidHttpUrl(trimmed)) return null;
            opts.cold_url = trimmed;
            saw_run_flag = true;
        } else if (std.mem.eql(u8, arg, "--model")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            if (args[i].len == 0 or hasControlChar(args[i])) return null;
            opts.model = args[i];
            saw_run_flag = true;
        } else if (std.mem.eql(u8, arg, "--api-key")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            if (args[i].len == 0 or hasControlChar(args[i])) return null;
            opts.api_key = args[i];
            saw_run_flag = true;
        } else if (std.mem.eql(u8, arg, "--prompt")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            if (args[i].len == 0) return null;
            opts.prompt = args[i];
            saw_run_flag = true;
        } else if (std.mem.eql(u8, arg, "--max-tokens")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            const n = std.fmt.parseInt(u32, args[i], 10) catch return null;
            if (n == 0 or n > 4096) return null;
            opts.max_tokens = n;
            saw_run_flag = true;
        } else if (std.mem.eql(u8, arg, "--concurrency")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            const n = std.fmt.parseInt(u32, args[i], 10) catch return null;
            if (n < 2 or n > max_concurrency) return null;
            opts.concurrency = n;
            saw_run_flag = true;
        } else if (std.mem.eql(u8, arg, "--logprobs")) {
            opts.logprobs = true;
            saw_run_flag = true;
        } else if (std.mem.eql(u8, arg, "--timeout")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            const n = std.fmt.parseInt(u32, args[i], 10) catch return null;
            if (n == 0 or n > max_timeout_s) return null;
            opts.timeout_s = n;
            saw_run_flag = true;
        } else if (std.mem.eql(u8, arg, "--checks")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            opts.checks = parseChecks(args[i]) orelse return null;
            saw_run_flag = true;
        } else if (std.mem.eql(u8, arg, "--out")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            if (args[i].len == 0 or hasControlChar(args[i])) return null;
            opts.out_path = args[i];
            saw_run_flag = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            opts.json = true;
        } else {
            return null;
        }
    }
    if (saw_check_seal) {
        if (saw_run_flag) return null;
        return opts;
    }
    if (opts.model.len == 0) return null;
    return opts;
}

/// Renders a crisp terminal summary table for a finalized exactness seal receipt.
pub fn renderSummary(w: *std.Io.Writer, r: seal.SealReceipt) !void {
    try w.writeAll("TensorFold Bit-Exactness Verification\n");
    try w.print("Target: {s}  Model: {s}  Max tokens: {d}  Concurrency: {d}\n", .{
        r.url,
        r.model,
        r.max_tokens,
        r.concurrency,
    });
    for (r.checks) |c| {
        const tag = if (c.passed) "PASS" else "FAIL";
        const full_sha = c.baseline_token_sha256;
        const sha_preview = if (full_sha.len >= 12) full_sha[0..12] else full_sha;
        try w.print("  [{s}] {s:<24} {d:>4} tokens  {d} diffs", .{
            tag,
            c.name.label(),
            c.token_count,
            c.token_diffs,
        });
        if (c.passed) {
            try w.print("  sha256:{s}", .{sha_preview});
            if (c.cached_tokens) |ct| try w.print("  (cached: {d} tok)", .{ct});
        } else if (c.diff) |d| {
            try w.print("  {s}", .{d.kind.label()});
            if (d.lane_index) |lane| try w.print(" lane={d}", .{lane});
            if (d.first_diff_index) |idx| try w.print(" at index {d}", .{idx});
            if (d.expected_token != null and d.actual_token != null) {
                try w.print(" (expected {d}, got {d})", .{ d.expected_token.?, d.actual_token.? });
            } else if (d.detail.len > 0) {
                try w.print(" ({s})", .{d.detail});
            }
        }
        try w.writeByte('\n');
    }
    try w.print("Verdict: {s} ({d}/{d} checks passed, {d} token diffs)\n", .{
        r.verdict,
        r.checks_passed,
        r.checks_enabled,
        r.total_token_diffs,
    });
    try w.print("Seal SHA-256: {s}\n", .{&r.seal_sha256});
}
