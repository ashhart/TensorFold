//! Canonical environment validation, API key hygiene, proxy bypass, and shell quoting for `tensorfold doctor`.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const gib: u64 = 1 << 30;
pub const OsKind = enum { macos, linux, windows, other };
pub const BackendKind = enum { metal, cuda, rocm, vulkan, none };
pub const EnvIssueKind = enum { syntax, conflict };

pub const EnvIssue = struct {
    name: []const u8,
    kind: EnvIssueKind,
    reason: []const u8,
    fix: []const u8,
};

pub const ApiKeyValidation = struct {
    valid: bool,
    warning: bool = false,
    reason: []const u8 = "",
};

/// Frees a slice of EnvIssue entries returned by `inspectEnvEntries`.
pub fn deinitEnvIssues(a: Allocator, issues: []const EnvIssue) void {
    for (issues) |iss| {
        a.free(iss.name);
        a.free(iss.reason);
        a.free(iss.fix);
    }
    a.free(issues);
}

fn isBareSafeChar(ch: u8, os: OsKind) bool {
    if (std.ascii.isAlphanumeric(ch)) return true;
    return switch (ch) {
        '-', '_', '.', '/', ':', '+', '=' => true,
        '@' => os != .windows,
        '\\' => os == .windows,
        else => false,
    };
}

/// Quotes one argument for POSIX sh (`'...'`) or Windows PowerShell verbatim single-quoted literals (`'...'`).
pub fn shellQuoteAlloc(a: Allocator, os: OsKind, arg: []const u8) Allocator.Error![]u8 {
    var needs_quote = arg.len == 0;
    for (arg) |ch| if (!isBareSafeChar(ch, os)) {
        needs_quote = true;
        break;
    };
    if (!needs_quote) return a.dupe(u8, arg);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.append(a, '\'');
    if (os == .windows) {
        for (arg) |ch| {
            if (ch == '\'') try out.appendSlice(a, "''") else try out.append(a, ch);
        }
    } else {
        for (arg) |ch| {
            if (ch == '\'') try out.appendSlice(a, "'\\''") else try out.append(a, ch);
        }
    }
    try out.append(a, '\'');
    return out.toOwnedSlice(a);
}

/// Validates comma-separated TENSORFOLD_API_KEY values without echoing secret content.
pub fn validateApiKey(raw: []const u8) ApiKeyValidation {
    const trimmed = std.mem.trim(u8, raw, " \t\n\r\x0b\x0c");
    if (trimmed.len == 0) return .{ .valid = false, .reason = "empty or whitespace-only" };
    for (trimmed) |ch| if (ch < 0x20 or ch == 0x7f) return .{ .valid = false, .reason = "contains control characters" };
    var count: usize = 0;
    var short_warn = false;
    var it = std.mem.splitScalar(u8, trimmed, ',');
    while (it.next()) |part| {
        const tok = std.mem.trim(u8, part, " \t");
        if (tok.len == 0) return .{ .valid = false, .reason = "contains empty comma-separated key entry" };
        for (tok) |ch| if (ch == ' ' or ch == '\t') return .{ .valid = false, .reason = "contains whitespace inside key" };
        if (tok.len < 8) short_warn = true;
        count += 1;
    }
    if (count == 0) return .{ .valid = false, .reason = "no valid key entries" };
    return .{ .valid = true, .warning = short_warn, .reason = if (short_warn) "key shorter than 8 characters" else "" };
}

/// Returns true when NO_PROXY bypasses both localhost and 127.0.0.1.
pub fn noProxyBypassesLoopback(no_proxy: []const u8) bool {
    var has_localhost = false;
    var has_ipv4 = false;
    var it = std.mem.splitScalar(u8, no_proxy, ',');
    while (it.next()) |raw_entry| {
        const entry = std.mem.trim(u8, raw_entry, " \t\r\n");
        if (entry.len == 0) continue;
        if (std.mem.eql(u8, entry, "*")) return true;
        const clean = std.mem.trimStart(u8, entry, ".");
        if (std.ascii.eqlIgnoreCase(clean, "localhost")) has_localhost = true;
        if (std.mem.eql(u8, clean, "127.0.0.1") or (std.mem.startsWith(u8, clean, "127.") and std.mem.endsWith(u8, clean, "/8"))) has_ipv4 = true;
    }
    return has_localhost and has_ipv4;
}

const RuleKind = enum { flag, positive_u32, device_u32, size_usize, nonneg_real, positive_gib_bytes, reserve_gib_bytes };
const RuleScope = enum { common, cuda, hip, cuda_or_hip, metal };
const EnvRule = struct { name: []const u8, scope: RuleScope, kind: RuleKind, trim: []const u8 = "", blank_default: bool = true, space_only_blank: bool = false };

const env_rules = [_]EnvRule{
    .{ .name = "TF_METAL4", .scope = .metal, .kind = .flag },
    .{ .name = "TF_EXPLAIN", .scope = .common, .kind = .flag },
    .{ .name = "TF_CACHE_WHY", .scope = .common, .kind = .flag },
    .{ .name = "TF_PASS_UNOFFERED_TOOLS", .scope = .common, .kind = .flag },
    .{ .name = "TF_CANONICAL_ROPE", .scope = .common, .kind = .flag },
    .{ .name = "TF_STARTUP_RECEIPT", .scope = .common, .kind = .flag },
    .{ .name = "TF_NO_TREES", .scope = .cuda_or_hip, .kind = .flag },
    .{ .name = "TENSORFOLD_DEVICE_CHECK", .scope = .common, .kind = .flag },
    .{ .name = "TENSORFOLD_TOOL_GRAMMAR", .scope = .common, .kind = .flag, .trim = " " },
    .{ .name = "TENSORFOLD_PULL_CONNECT_SECONDS", .scope = .common, .kind = .positive_u32, .trim = " \t" },
    .{ .name = "TENSORFOLD_PULL_STALL_SECONDS", .scope = .common, .kind = .positive_u32, .trim = " \t" },
    .{ .name = "TF_CUDA_DEVICE", .scope = .cuda, .kind = .device_u32, .trim = " " },
    .{ .name = "TF_DRAFT_NODES", .scope = .cuda_or_hip, .kind = .size_usize },
    .{ .name = "TENSORFOLD_CUDA_MEMORY_LIMIT_GB", .scope = .cuda, .kind = .positive_gib_bytes, .trim = " ", .space_only_blank = true },
    .{ .name = "TENSORFOLD_HIP_MEMORY_LIMIT_GB", .scope = .hip, .kind = .positive_gib_bytes, .trim = " ", .space_only_blank = true },
    .{ .name = "TENSORFOLD_HIP_MEMORY_LIMIT_GB", .scope = .cuda, .kind = .nonneg_real },
    .{ .name = "TENSORFOLD_MEMORY_RESERVE_GIB", .scope = .cuda_or_hip, .kind = .reserve_gib_bytes, .trim = " ", .space_only_blank = true },
};

fn ruleMatchesScope(scope: RuleScope, os: OsKind, backend: BackendKind) bool {
    return switch (scope) {
        .common => true,
        .metal => os == .macos or backend == .metal,
        .cuda => backend == .cuda,
        .hip => backend == .rocm,
        .cuda_or_hip => backend == .cuda or backend == .rocm,
    };
}

/// Parses a positive GiB cap matching native/cuda_memory.zig:limitBytes (space-trimmed, 1..2^64-1 bytes).
pub fn parsePositiveGibBytes(raw: []const u8, trim_chars: []const u8) ?u64 {
    const text = std.mem.trim(u8, raw, trim_chars);
    if (text.len == 0) return null;
    const x = std.fmt.parseFloat(f64, text) catch return null;
    if (!std.math.isFinite(x) or x <= 0) return null;
    const scaled = x * @as(f64, @floatFromInt(gib));
    const upper: f64 = 0x1p64;
    if (!std.math.isFinite(scaled) or scaled < 1.0 or scaled >= upper) return null;
    return @intFromFloat(scaled);
}

/// Parses TENSORFOLD_MEMORY_RESERVE_GIB matching native/cuda_memory.zig:reserveBytes (space-trimmed).
pub fn parseReserveGibBytes(raw: []const u8, unified: bool, pool_total_bytes: ?u64) ?u64 {
    const text = std.mem.trim(u8, raw, " ");
    if (text.len == 0) return null;
    const x = std.fmt.parseFloat(f64, text) catch return null;
    const least: f64 = if (unified) 2.0 else 0.5;
    if (!std.math.isFinite(x) or !(x >= least)) return null;
    const scaled = x * @as(f64, @floatFromInt(gib));
    const upper: f64 = 0x1p64;
    if (!std.math.isFinite(scaled) or scaled < 1.0 or scaled >= upper) return null;
    const bytes: u64 = @intFromFloat(scaled);
    if (pool_total_bytes) |tot| if (tot > 0 and bytes > tot) return null;
    return bytes;
}

fn hasNonWsControlChar(s: []const u8) bool {
    for (s) |ch| if ((ch < 0x20 and ch != '\t' and ch != '\n' and ch != '\r') or ch == 0x7f) return true;
    return false;
}

fn validateRuleValue(r: EnvRule, raw: []const u8, unified: bool, pool_total_bytes: ?u64) ?[]const u8 {
    const blank_chars = if (r.space_only_blank) " " else " \t\r\n";
    if (std.mem.trim(u8, raw, blank_chars).len == 0) return if (r.blank_default) null else "must not be blank";
    const text = std.mem.trim(u8, raw, r.trim);
    for (text) |ch| if (ch < 0x20 or ch == 0x7f) return "contains control characters";
    return switch (r.kind) {
        .flag => if (std.mem.eql(u8, text, "0") or std.mem.eql(u8, text, "1")) null else "must be strictly 0 or 1",
        .positive_u32 => blk: {
            const n = std.fmt.parseInt(u64, text, 10) catch break :blk "must be a whole number from 1 to 4294967295";
            break :blk if (n >= 1 and n <= std.math.maxInt(u32)) null else "must be a whole number from 1 to 4294967295";
        },
        .device_u32 => blk: {
            const n = std.fmt.parseInt(u64, text, 10) catch break :blk "must be a whole GPU ordinal from 0 to 4294967295";
            break :blk if (n <= std.math.maxInt(u32)) null else "must be a whole GPU ordinal from 0 to 4294967295";
        },
        .size_usize => if ((std.fmt.parseInt(usize, text, 10) catch null) != null) null else "must be a whole non-negative native-size integer",
        .nonneg_real => blk: {
            const x = std.fmt.parseFloat(f64, text) catch break :blk "must be a finite non-negative GiB number";
            break :blk if (std.math.isFinite(x) and x >= 0) null else "must be a finite non-negative GiB number";
        },
        .positive_gib_bytes => if (parsePositiveGibBytes(raw, r.trim) != null) null else "must be a finite positive GiB cap fitting 1..2^64-1 bytes",
        .reserve_gib_bytes => if (parseReserveGibBytes(raw, unified, pool_total_bytes) != null) null else if (unified) "must be a finite GiB reserve >= 2.0 and <= total memory" else "must be a finite GiB reserve >= 0.5 and <= total memory",
    };
}

fn appendIssue(a: Allocator, list: *std.ArrayList(EnvIssue), name: []const u8, kind: EnvIssueKind, reason: []const u8, fix: []const u8) Allocator.Error!void {
    const n = try a.dupe(u8, name);
    errdefer a.free(n);
    const r = try a.dupe(u8, reason);
    errdefer a.free(r);
    const f = try a.dupe(u8, fix);
    errdefer a.free(f);
    try list.append(a, .{ .name = n, .kind = kind, .reason = r, .fix = f });
}

/// Inspects TF_* and TENSORFOLD_* entries applying canonical scope, masking, blank-default, and trim first.
pub fn inspectEnvEntries(
    a: Allocator,
    os: OsKind,
    backend: BackendKind,
    unified: bool,
    pool_total_bytes: ?u64,
    entries: []const [2][]const u8,
) Allocator.Error![]EnvIssue {
    var out: std.ArrayList(EnvIssue) = .empty;
    errdefer {
        for (out.items) |iss| {
            a.free(iss.name);
            a.free(iss.reason);
            a.free(iss.fix);
        }
        out.deinit(a);
    }
    var no_trees_set = false;
    var no_trees_on = false;
    var draft_nodes_nonblank = false;
    var metal4_on = false;
    for (entries) |pair| {
        if (std.mem.eql(u8, pair[0], "TF_NO_TREES")) {
            no_trees_set = true;
            if (std.mem.eql(u8, pair[1], "1")) no_trees_on = true;
        }
        if (std.mem.eql(u8, pair[0], "TF_DRAFT_NODES") and std.mem.trim(u8, pair[1], " \t\r\n").len > 0) draft_nodes_nonblank = true;
        if (std.mem.eql(u8, pair[0], "TF_METAL4") and std.mem.eql(u8, pair[1], "1")) metal4_on = true;
    }
    for (entries) |pair| {
        const name = pair[0];
        const val = pair[1];
        if (!std.mem.startsWith(u8, name, "TF_") and !std.mem.startsWith(u8, name, "TENSORFOLD_")) continue;
        if (std.mem.eql(u8, name, "TENSORFOLD_API_KEY")) continue;

        var matched_rule = false;
        for (env_rules) |r| {
            if (!std.mem.eql(u8, r.name, name)) continue;
            matched_rule = true;
            if (std.mem.eql(u8, name, "TF_DRAFT_NODES") and no_trees_set) break;
            if (!ruleMatchesScope(r.scope, os, backend)) continue;
            if (validateRuleValue(r, val, unified, pool_total_bytes)) |why| {
                const fix = try std.fmt.allocPrint(a, "Unset `{s}` or set a valid value ({s})", .{ name, why });
                defer a.free(fix);
                try appendIssue(a, &out, name, .syntax, why, fix);
            }
            break;
        }
        if (!matched_rule and hasNonWsControlChar(val)) {
            const fix = try std.fmt.allocPrint(a, "Unset `{s}` or re-export with clean ASCII text", .{name});
            defer a.free(fix);
            try appendIssue(a, &out, name, .syntax, "contains control characters", fix);
        }
    }
    if (no_trees_on and draft_nodes_nonblank) {
        try appendIssue(a, &out, "TF_DRAFT_NODES", .conflict, "conflicts with TF_NO_TREES=1 (draft trees are disabled)", "Unset `TF_NO_TREES` to enable draft trees or unset `TF_DRAFT_NODES`");
    }
    if (metal4_on and os != .macos) {
        try appendIssue(a, &out, "TF_METAL4", .conflict, "is macOS-only and has no effect on this OS", "Unset `TF_METAL4` on non-macOS hosts");
    }
    return out.toOwnedSlice(a);
}

pub const metal_reserve_margin_bytes: u64 = 2 * gib;

/// Default macOS wired GPU limit when iogpu.wired_limit_mb is unset.
pub fn defaultMacGpuLimit(memory: u64) u64 {
    const fit = memory / 10 * 9 -| 768 * gib / 100;
    return @max(memory / 3 * 2, fit);
}

/// Default serving reserve: Metal 2 GiB margin; CUDA/HIP 1 GiB or total/32 (4 GiB or total/10 unified).
pub fn defaultReserveBytes(total: u64, unified: bool, backend: BackendKind) u64 {
    if (backend == .metal) return metal_reserve_margin_bytes;
    const at_least: u64 = if (unified) 4 * gib else 1 * gib;
    const share: u64 = if (unified) 10 else 32;
    return @max(at_least, total / share);
}

/// Computes admission-equivalent usable room: min(free -| reserve, cap); only CUDA/ROCm honor env overrides.
pub fn computeUsableBudget(total: u64, free: u64, unified: bool, backend: BackendKind, explicit_reserve: ?u64, limit: ?u64) struct { reserve: u64, usable: u64 } {
    const honors_env = backend == .cuda or backend == .rocm;
    const reserve = if (honors_env) (explicit_reserve orelse defaultReserveBytes(total, unified, backend)) else defaultReserveBytes(total, unified, backend);
    const left = free -| reserve;
    const usable = if (honors_env) (if (limit) |cap| @min(left, cap) else left) else left;
    return .{ .reserve = reserve, .usable = usable };
}

/// Returns the largest comfortable model tier for the given usable available memory budget.
pub fn recommendMemoryTier(usable_gib: u64, backend: BackendKind) []const u8 {
    if (backend == .vulkan) return if (usable_gib >= 4) "Vulkan tier (Qwen3.5-2B 4-bit)" else "Minimal memory (< 4 GiB usable)";
    if (usable_gib >= 192) return "Frontier MoE tier (MiniMax-M3.1-Flash, Qwen3.8 Flash Next 4-bit/6-bit)";
    if (usable_gib >= 96) return "100B+ MoE tier (Qwen3.8 Flash Next 4-bit, Nemotron 3.5 Super VL 120B)";
    if (usable_gib >= 48) return if (backend == .cuda) "70B-class tier (Bienenelfe-1, Qwen3.8-27B / Gemma 4 31B long context)" else "30B-70B tier (Qwen3.8-27B, Nemotron 3.5 30B-A3B)";
    if (usable_gib >= 24) return "24B-35B tier (Qwen3.8-27B 4-bit, Nemotron 3.5 30B-A3B)";
    if (usable_gib >= 16) return if (backend == .rocm) "16B-class tier (Qwen3.5-2B 4-bit; larger models need >= 24 GiB)" else "14B-24B compact tier (LFM2.5-24B-A2B 4-bit, Qwen3.5-2B)";
    if (usable_gib >= 8) return "Small model tier (Qwen3.5-2B 4-bit)";
    return "Minimal memory (< 8 GiB usable)";
}

pub const MemoryEnvOverrides = struct {
    cap_bytes: ?u64 = null,
    reserve_bytes: ?u64 = null,
};

/// Extracts validated memory cap and reserve overrides for `backend` from the audited env pairs.
pub fn memoryOverridesFromPairs(
    pairs: []const [2][]const u8,
    os: OsKind,
    backend: BackendKind,
    unified: bool,
    pool_total: ?u64,
) MemoryEnvOverrides {
    var out: MemoryEnvOverrides = .{};
    for (pairs) |pair| {
        for (env_rules) |rule| {
            if (!std.mem.eql(u8, pair[0], rule.name) or !ruleMatchesScope(rule.scope, os, backend)) continue;
            if (rule.kind == .positive_gib_bytes and out.cap_bytes == null) {
                out.cap_bytes = parsePositiveGibBytes(pair[1], rule.trim);
            } else if (rule.kind == .reserve_gib_bytes and out.reserve_bytes == null) {
                out.reserve_bytes = parseReserveGibBytes(pair[1], unified, pool_total);
            }
        }
    }
    return out;
}
