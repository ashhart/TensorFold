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
    \\       tensorfold verify --audit-weights PATH [--max-z FLOAT] [--json]
    \\       tensorfold verify --audit-gguf PATH [--compare-gguf PATH]... [--max-z FLOAT] [--json]
    \\       tensorfold verify --kl-pack emit --model MODEL [--url URL] [--top-k K] [--out FILE.kl.json[.gz]] [--json]
    \\       tensorfold verify --kl-pack diff --baseline BASE --candidate CAND [--max-kl NATS] [--max-jsd BITS] [--json]
    \\       tensorfold verify --help
    \\
    \\options:
    \\  --url URL           Server base URL (default: http://127.0.0.1:8080)
    \\  --cold-url URL      Optional uncached server URL for resumed_equals_fresh
    \\  --model MODEL       Served model identifier (required unless seal, audit, or diff mode)
    \\  --api-key KEY       Optional Bearer API key (falls back to TENSORFOLD_API_KEY)
    \\  --prompt TEXT       Deterministic prompt to verify
    \\  --max-tokens N      Maximum completion tokens per check (default: 64)
    \\  --concurrency N     Concurrent lanes for concurrent_equals_solo (default: 4)
    \\  --logprobs          Require top-5 logprobs for every token; bind their digest into the seal
    \\  --timeout SECONDS   Deadline per request: connect, send and full reply (default: 120)
    \\  --checks LIST       Subset of checks: repeat,drafted,resumed,concurrent
    \\  --out PATH          Write the exactness seal JSON or KL pack (.kl.json / .kl.json.gz) to PATH
    \\  --json              Emit JSON output to stdout
    \\  --check-seal PATH   Verify a previously emitted exactness seal JSON file
    \\  --audit-weights P   Zero-GPU streaming safetensors header, LFS, and W_E/W_U MAD-z audit
    \\  --audit-gguf PATH   Zero-GPU streaming GGUF header, ne[0]%256, and K/V bpw audit
    \\  --compare-gguf P    Additional GGUF file for cross-quant monotonicity comparison
    \\  --max-z FLOAT       MAD robust z-score ceiling for W_E/W_U audit (default: 6.0)
    \\  --kl-pack MODE      KL/JSD drift pack mode: emit or diff
    \\  --baseline PATH     Baseline KL pack path for --kl-pack diff
    \\  --candidate PATH    Candidate KL pack path for --kl-pack diff
    \\  --top-k N           Top-K logprobs per step for --kl-pack emit (default: 5, range 1..20)
    \\  --max-kl NATS       Max forward KL threshold in nats for --kl-pack diff (default: 0.01)
    \\  --max-jsd BITS      Max symmetric JSD threshold in bits for --kl-pack diff (default: 0.01)
    \\  --help, -h          Show this help text
    \\
    \\exit status: 0 PASS, 1 FAIL, 2 usage error, 3 UNPROVEN (replies equal, but the checked mode did not
    \\provably run: a cold run hit the cache, no draft was accepted, or lanes showed no shared decode time)
    \\
;

pub const Action = enum { help, run, check_seal, audit_weights, audit_gguf, kl_pack_emit, kl_pack_diff };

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
    audit_paths: [8][]const u8 = @splat(""),
    audit_path_count: usize = 0,
    max_z: f64 = 6.0,
    kl_baseline: ?[]const u8 = null,
    kl_candidate: ?[]const u8 = null,
    top_k: u8 = 5,
    max_kl_nats: f64 = 0.01,
    max_jsd_bits: f64 = 0.01,
    json: bool = false,
    /// Names this run's cache salts, so no earlier run's cache can warm its fresh request; random when empty.
    salt_nonce: []const u8 = "",

    pub fn auditSlice(self: *const Options) []const []const u8 {
        return self.audit_paths[0..self.audit_path_count];
    }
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
    var saw_audit_weights = false;
    var saw_audit_gguf = false;
    var saw_max_z = false;
    var saw_kl_emit = false;
    var saw_kl_diff = false;
    var saw_kl_only_flag = false;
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
        } else if (std.mem.eql(u8, arg, "--audit-weights")) {
            if (saw_audit_weights or saw_audit_gguf or i + 1 >= args.len) return null;
            i += 1;
            if (args[i].len == 0 or hasControlChar(args[i])) return null;
            opts.action = .audit_weights;
            opts.audit_paths[0] = args[i];
            opts.audit_path_count = 1;
            saw_audit_weights = true;
        } else if (std.mem.eql(u8, arg, "--audit-gguf") or std.mem.eql(u8, arg, "--compare-gguf")) {
            if (saw_audit_weights or opts.audit_path_count >= opts.audit_paths.len or i + 1 >= args.len) return null;
            i += 1;
            if (args[i].len == 0 or hasControlChar(args[i])) return null;
            opts.action = .audit_gguf;
            opts.audit_paths[opts.audit_path_count] = args[i];
            opts.audit_path_count += 1;
            saw_audit_gguf = true;
        } else if (std.mem.eql(u8, arg, "--max-z")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            const z = std.fmt.parseFloat(f64, args[i]) catch return null;
            if (!std.math.isFinite(z) or z <= 0.0) return null;
            opts.max_z = z;
            saw_max_z = true;
        } else if (std.mem.eql(u8, arg, "--kl-pack")) {
            if (saw_kl_emit or saw_kl_diff or i + 1 >= args.len) return null;
            i += 1;
            if (std.mem.eql(u8, args[i], "emit")) {
                opts.action = .kl_pack_emit;
                saw_kl_emit = true;
            } else if (std.mem.eql(u8, args[i], "diff")) {
                opts.action = .kl_pack_diff;
                saw_kl_diff = true;
            } else {
                return null;
            }
        } else if (std.mem.eql(u8, arg, "--baseline")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            if (args[i].len == 0 or hasControlChar(args[i])) return null;
            opts.kl_baseline = args[i];
            saw_kl_only_flag = true;
        } else if (std.mem.eql(u8, arg, "--candidate")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            if (args[i].len == 0 or hasControlChar(args[i])) return null;
            opts.kl_candidate = args[i];
            saw_kl_only_flag = true;
        } else if (std.mem.eql(u8, arg, "--top-k")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            const k = std.fmt.parseInt(u8, args[i], 10) catch return null;
            if (k == 0 or k > 20) return null;
            opts.top_k = k;
            saw_kl_only_flag = true;
        } else if (std.mem.eql(u8, arg, "--max-kl")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            const v = std.fmt.parseFloat(f64, args[i]) catch return null;
            if (!std.math.isFinite(v) or v < 0.0) return null;
            opts.max_kl_nats = v;
            saw_kl_only_flag = true;
        } else if (std.mem.eql(u8, arg, "--max-jsd")) {
            if (i + 1 >= args.len) return null;
            i += 1;
            const v = std.fmt.parseFloat(f64, args[i]) catch return null;
            if (!std.math.isFinite(v) or v < 0.0 or v > 1.0) return null;
            opts.max_jsd_bits = v;
            saw_kl_only_flag = true;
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
        if (saw_run_flag or saw_audit_weights or saw_audit_gguf or saw_max_z or saw_kl_emit or saw_kl_diff or saw_kl_only_flag) return null;
        return opts;
    }
    if (saw_audit_weights or saw_audit_gguf) {
        if (saw_run_flag or saw_kl_emit or saw_kl_diff or saw_kl_only_flag or opts.audit_path_count == 0) return null;
        return opts;
    }
    if (saw_kl_emit) {
        if (saw_max_z or opts.model.len == 0 or opts.kl_baseline != null or opts.kl_candidate != null) return null;
        return opts;
    }
    if (saw_kl_diff) {
        if (saw_run_flag or saw_max_z or opts.kl_baseline == null or opts.kl_candidate == null) return null;
        return opts;
    }
    if (saw_max_z or saw_kl_only_flag or opts.model.len == 0) return null;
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
    var unproven: u32 = 0;
    for (r.checks) |c| {
        const outcome = seal.outcomeOf(c);
        if (c.enabled and outcome == .unproven) unproven += 1;
        const tag = switch (outcome) {
            .pass => "PASS",
            .fail => "FAIL",
            .unproven => "UNPROVEN",
        };
        const full_sha = c.baseline_token_sha256;
        const sha_preview = if (full_sha.len >= 12) full_sha[0..12] else full_sha;
        try w.print("  [{s}] {s:<24} {d:>4} tokens  {d} diffs", .{
            tag,
            c.name.label(),
            c.token_count,
            c.token_diffs,
        });
        if (outcome != .fail) {
            try w.print("  sha256:{s}", .{sha_preview});
            if (c.cached_tokens) |ct| try w.print("  (cached: {d} tok)", .{ct});
            if (c.accepted_tokens) |n| try w.print("  (accepted: {d}/{d} drafted)", .{ n, c.drafted_tokens orelse 0 });
            if (c.overlap_ns) |ns| try w.print("  (shared decode >= {d} us)", .{ns / std.time.ns_per_us});
            if (c.unproven) |why| try w.print("  unproven: {s}", .{why});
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
    try w.print("Verdict: {s} ({d}/{d} checks passed, ", .{ r.verdict, r.checks_passed, r.checks_enabled });
    if (unproven > 0) try w.print("{d} unproven, ", .{unproven});
    try w.print("{d} token diffs)\n", .{r.total_token_diffs});
    try w.print("Seal SHA-256: {s}\n", .{&r.seal_sha256});
}
