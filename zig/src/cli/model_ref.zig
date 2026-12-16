//! Model reference classifier, alias resolver, fuzzy matcher, and hardware-aware catalog picker.
const std = @import("std");
const Allocator = std.mem.Allocator;
const catalog = @import("catalog.zig");
const hub = @import("hub.zig");
const models = @import("models.zig");
const sys = @import("sys");
const Machine = sys.machine.Machine;

/// How a model reference was classified and resolved.
pub const SourceKind = enum { local_dir, catalog_alias, hf_repo };

/// Shared catalog fit classification reused directly from `models.zig`.
pub const FitTier = models.Fit;

/// Parsed Hugging Face repo identifier with optional pinned revision.
pub const HfSpec = struct { repo: []const u8, revision: ?[]const u8 = null };

/// A successfully resolved model target ready for cache lookup, pull planning, or launch.
pub const Resolved = struct {
    kind: SourceKind,
    target: []const u8,
    revision: ?[]const u8 = null,
    drafter: ?[]const u8 = null,
    drafter_revision: ?[]const u8 = null,
    title: []const u8,
    format: []const u8,
    matched_alias: ?[]const u8 = null,
    resident_bytes: ?u64 = null,
    need_bytes: ?u64 = null,
    download_bytes: ?u64 = null,
    fit: FitTier = .unknown,
    machines: u8 = 1,
    recipe: ?[]const u8 = null,
    entry: ?*const catalog.Entry = null,
    hf_dir: ?[]const u8 = null,
};

/// Outcome of resolving a user-supplied model argument.
pub const Resolution = union(enum) {
    resolved: Resolved,
    not_found: struct { input: []const u8, suggestion: ?[]const u8 },
    invalid: struct { input: []const u8, reason: []const u8 },
};

/// Injectable catalog, hardware, IO, and environment for deterministic resolution and tests.
pub const ResolveOptions = struct {
    entries: []const catalog.Entry = &catalog.entries,
    machine: ?Machine = null,
    io: ?std.Io = null,
    env: ?*const std.process.Environ.Map = null,
};

const FallbackSpec = struct {
    title: []const u8,
    repo: []const u8,
    revision: ?[]const u8 = null,
    format: []const u8,
    recipe: ?[]const u8 = null,
    metal: bool = true,
    cuda: bool = true,
};

const AliasSpec = struct {
    canonical: []const u8,
    names: []const []const u8,
    catalog_titles: []const []const u8,
    fallback: ?FallbackSpec = null,
};

const qwen4_35b_fallback: FallbackSpec = .{
    .title = "Qwen4-35B-A3B",
    .repo = "RadixArk/Qwen4-35B-A3B-NVFP4",
    .revision = "7d83fac3c8f038eebf69d6373e332853fb5001a7",
    .format = "NVFP4",
    .recipe = "docs/recipes/qwen4-35b-a3b-cuda.md",
};

const dsv41_fallback: FallbackSpec = .{
    .title = "DeepSeek-V4.1-Flash",
    .repo = "deepseek-ai/DeepSeek-V4.1-Flash",
    .format = "FP8",
    .recipe = "docs/recipes/deepseek-v41-cuda.md",
};

const alias_table = [_]AliasSpec{
    .{ .canonical = "qwen4-35b", .names = &.{ "qwen4-35b", "qwen4-35b-a3b" }, .catalog_titles = &.{"Qwen4-35B"}, .fallback = qwen4_35b_fallback },
    .{ .canonical = "qwen4", .names = &.{"qwen4"}, .catalog_titles = &.{ "Qwen4", "Qwen3.8 Flash Next" }, .fallback = qwen4_35b_fallback },
    .{ .canonical = "deepseek-v4.1-flash", .names = &.{ "deepseek-v4.1-flash", "deepseek-v4.1", "dsv41", "dsv4.1" }, .catalog_titles = &.{"DeepSeek-V4.1"}, .fallback = dsv41_fallback },
    .{ .canonical = "inkling2-mini", .names = &.{ "inkling2-mini", "inkling-2-mini", "inkling2", "inkling" }, .catalog_titles = &.{"Inkling 2 Mini"} },
    .{ .canonical = "gemma4", .names = &.{ "gemma4", "gemma-4", "gemma4-31b", "gemma-4-31b" }, .catalog_titles = &.{"Gemma 4 31B"} },
    .{ .canonical = "lfm2.5", .names = &.{ "lfm2.5", "lfm25", "lfm2.5-24b", "lfm2.5-24b-a2b", "lfm" }, .catalog_titles = &.{"LFM2.5-24B-A2B"} },
    .{ .canonical = "qwen3.5-2b", .names = &.{ "qwen3.5-2b", "qwen35-2b", "qwen-2b" }, .catalog_titles = &.{"Qwen3.5-2B"} },
    .{ .canonical = "qwen3.8-27b", .names = &.{ "qwen3.8-27b", "qwen38-27b", "qwen-27b" }, .catalog_titles = &.{"Qwen3.8-27B"} },
    .{ .canonical = "qwen3.8-flash-next", .names = &.{ "qwen3.8-flash-next", "flash-next", "qwen4-flash-next" }, .catalog_titles = &.{"Qwen3.8 Flash Next"} },
    .{ .canonical = "qwen3.6-35b", .names = &.{ "qwen3.6-35b", "qwen3.6-35b-a3b", "qwen3.6" }, .catalog_titles = &.{"Qwen3.6-35B-A3B"} },
    .{ .canonical = "nemotron", .names = &.{ "nemotron", "nemotron-3.5", "nemotron-30b", "nemotron-lightning" }, .catalog_titles = &.{"Nemotron 3.5 Lightning 30B-A3B"} },
    .{ .canonical = "nemotron-super", .names = &.{ "nemotron-super", "nemotron-120b" }, .catalog_titles = &.{"Nemotron 3.5 Super VL 120B-A12B"} },
    .{ .canonical = "nemotron-bolt", .names = &.{ "nemotron-bolt", "nemotron-74b" }, .catalog_titles = &.{"Nemotron 3.5 Bolt 74B-A9B"} },
    .{ .canonical = "glm-5.3-flash", .names = &.{ "glm-5.3-flash", "glm-5.3", "glm5", "glm53" }, .catalog_titles = &.{"GLM-5.3-Flash"} },
    .{ .canonical = "minimax-m3.1-flash", .names = &.{ "minimax-m3.1-flash", "minimax-m3.1", "minimax" }, .catalog_titles = &.{"MiniMax-M3.1-Flash"} },
    .{ .canonical = "flint", .names = &.{ "flint", "flint-40b" }, .catalog_titles = &.{"Recursive Flint 40B-A2.5B"} },
    .{ .canonical = "bienenelfe-1", .names = &.{ "bienenelfe-1", "bienenelfe", "kolibri-1", "kolibri" }, .catalog_titles = &.{"Bienenelfe-1"} },
};

/// Normalizes packed format names so public UX always displays TFQ rather than internal tier tags.
pub fn displayFormat(raw: []const u8) []const u8 {
    if (raw.len >= 3 and (std.ascii.eqlIgnoreCase(raw[0..3], "tfq") or std.ascii.eqlIgnoreCase(raw[0..3], "tfp"))) return "TFQ";
    return raw;
}

/// Strictly validates `hf:owner/repo[@rev]` or `owner/repo[@rev]` without URL injection or traversal.
pub fn parseHfSpec(raw: []const u8) ?HfSpec {
    const body = if (hasHfPrefix(raw)) raw[3..] else raw;
    if (body.len == 0 or body.len > 256) return null;
    for (body) |ch| {
        if (ch < 0x21 or ch >= 0x7f) return null;
        switch (ch) {
            '?', '#', '%', '\\', '*', ',', ';', ':', '"', '\'' => return null,
            else => {},
        }
    }
    if (std.mem.indexOf(u8, body, "..") != null) return null;
    const at = std.mem.indexOfScalar(u8, body, '@');
    if (at != null and std.mem.lastIndexOfScalar(u8, body, '@') != at) return null;
    const repo = if (at) |i| body[0..i] else body;
    const rev: ?[]const u8 = if (at) |i| body[i + 1 ..] else null;
    if (!isValidRepoId(repo)) return null;
    if (rev) |r| if (!isValidRevision(r)) return null;
    return .{ .repo = repo, .revision = rev };
}

fn hasHfPrefix(raw: []const u8) bool {
    return raw.len >= 3 and std.ascii.eqlIgnoreCase(raw[0..3], "hf:");
}

fn isValidRepoId(repo: []const u8) bool {
    const slash = std.mem.indexOfScalar(u8, repo, '/') orelse return false;
    if (std.mem.lastIndexOfScalar(u8, repo, '/') != slash) return false;
    return isValidSegment(repo[0..slash]) and isValidSegment(repo[slash + 1 ..]);
}

fn isValidSegment(part: []const u8) bool {
    if (part.len == 0 or part.len > 96) return false;
    if (part[0] == '.' or part[0] == '-' or part[part.len - 1] == '.') return false;
    if (std.mem.indexOf(u8, part, "..") != null) return false;
    for (part) |ch| if (!(std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '_' or ch == '.')) return false;
    return true;
}

fn isValidRevision(rev: []const u8) bool {
    if (rev.len == 0 or rev.len > 128) return false;
    if (rev[0] == '/' or rev[rev.len - 1] == '/' or rev[0] == '.' or rev[0] == '-') return false;
    if (std.mem.indexOf(u8, rev, "..") != null or std.mem.indexOf(u8, rev, "//") != null) return false;
    for (rev) |ch| if (!(std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '_' or ch == '.' or ch == '/')) return false;
    return hub.revisionOk(rev);
}

/// Classifies and resolves a local directory, alias, or Hugging Face repo ID.
pub fn resolve(a: Allocator, raw: []const u8, opts: ResolveOptions) !Resolution {
    if (raw.len == 0) return .{ .invalid = .{ .input = raw, .reason = "model reference cannot be empty" } };
    for (raw) |ch| {
        if (ch < 0x20 or ch == 0x7f) return .{ .invalid = .{ .input = raw, .reason = "model reference contains control characters" } };
    }
    if (isExplicitLocalPath(raw)) return resolveLocalPath(a, raw, opts.env);
    if (hasHfPrefix(raw)) {
        const spec = parseHfSpec(raw) orelse return .{ .invalid = .{ .input = raw, .reason = "invalid Hugging Face repo id; expected hf:owner/repo[@revision]" } };
        return .{ .resolved = resolveHfWithCatalog(spec, opts) };
    }
    if (hasHostileUrlOrChars(raw)) {
        return .{ .invalid = .{ .input = raw, .reason = "model reference must be a local path, catalog alias, or owner/repo id" } };
    }
    if (std.mem.indexOfScalar(u8, raw, '/') != null) {
        if (opts.io) |io| if (hub.isDir(io, raw)) return resolveLocalPath(a, raw, opts.env);
        const spec = parseHfSpec(raw) orelse return .{ .invalid = .{ .input = raw, .reason = "invalid Hugging Face repo id; expected owner/repo[@revision]" } };
        return .{ .resolved = resolveHfWithCatalog(spec, opts) };
    }
    if (resolveAlias(raw, opts)) |hit| return .{ .resolved = hit };
    if (resolveCatalogDirect(raw, opts)) |hit| return .{ .resolved = hit };
    if (opts.io) |io| if (hub.isDir(io, raw)) return resolveLocalPath(a, raw, opts.env);
    return .{ .not_found = .{ .input = raw, .suggestion = suggestAlias(raw, opts.entries) } };
}

fn isExplicitLocalPath(raw: []const u8) bool {
    if (std.mem.eql(u8, raw, ".") or std.mem.eql(u8, raw, "..") or std.mem.eql(u8, raw, "~")) return true;
    if (raw[0] == '/' or raw[0] == '\\') return true;
    if (std.mem.startsWith(u8, raw, "./") or std.mem.startsWith(u8, raw, "../") or std.mem.startsWith(u8, raw, "~/")) return true;
    if (std.mem.startsWith(u8, raw, ".\\") or std.mem.startsWith(u8, raw, "..\\") or std.mem.startsWith(u8, raw, "~\\")) return true;
    return raw.len >= 3 and std.ascii.isAlphabetic(raw[0]) and raw[1] == ':' and (raw[2] == '/' or raw[2] == '\\');
}

fn hasHostileUrlOrChars(raw: []const u8) bool {
    if (std.mem.indexOf(u8, raw, "://") != null or std.mem.indexOf(u8, raw, "..") != null) return true;
    for (raw) |ch| switch (ch) {
        '?', '#', '%', '\\', '*', ';', '"', '\'', ':' => return true,
        else => {},
    };
    return false;
}

fn resolveLocalPath(a: Allocator, raw: []const u8, env: ?*const std.process.Environ.Map) !Resolution {
    const expanded = try expandTilde(a, raw, env);
    const base = std.fs.path.basename(expanded);
    return .{ .resolved = .{
        .kind = .local_dir,
        .target = expanded,
        .title = if (base.len > 0) base else expanded,
        .format = "local",
    } };
}

fn expandTilde(a: Allocator, raw: []const u8, env: ?*const std.process.Environ.Map) ![]const u8 {
    if (std.mem.eql(u8, raw, "~")) return if (hub.homeDir(env)) |home| a.dupe(u8, home) else a.dupe(u8, raw);
    if (std.mem.startsWith(u8, raw, "~/") or std.mem.startsWith(u8, raw, "~\\")) {
        if (hub.homeDir(env)) |home| return std.fs.path.join(a, &.{ home, raw[2..] });
    }
    return a.dupe(u8, raw);
}

fn resolveHfWithCatalog(spec: HfSpec, opts: ResolveOptions) Resolved {
    for (opts.entries) |*e| {
        if (!std.ascii.eqlIgnoreCase(e.repo, spec.repo)) continue;
        var hit = resolvedFromEntry(null, e, entryFit(e, opts.machine), opts.machine);
        hit.kind = .hf_repo;
        if (spec.revision) |rev| hit.revision = rev;
        return hit;
    }
    const base = std.fs.path.basename(spec.repo);
    return .{ .kind = .hf_repo, .target = spec.repo, .revision = spec.revision, .title = if (base.len > 0) base else spec.repo, .format = "checkpoint" };
}

fn resolveAlias(raw: []const u8, opts: ResolveOptions) ?Resolved {
    var norm_buf: [96]u8 = undefined;
    const norm = normalizeKey(&norm_buf, raw) orelse return null;
    for (alias_table) |spec| {
        for (spec.names) |alias_name| {
            var a_buf: [96]u8 = undefined;
            const alias_norm = normalizeKey(&a_buf, alias_name) orelse continue;
            if (std.mem.eql(u8, norm, alias_norm)) return pickForAlias(spec, opts);
        }
    }
    return null;
}

fn pickForAlias(spec: AliasSpec, opts: ResolveOptions) ?Resolved {
    var best: ?*const catalog.Entry = null;
    for (opts.entries) |*e| {
        if (!entryMatchesAnyTitle(e, spec.catalog_titles)) continue;
        if (best == null or entryBeats(e, best.?, opts.machine)) best = e;
    }
    if (spec.fallback) |fb| {
        if (best) |e| {
            const e_fit = entryFit(e, opts.machine);
            const fb_fit = fallbackFit(fb, opts.machine);
            if (!fitAcceptable(e_fit) and fitAcceptable(fb_fit) and !entryMatchesAnyTitle(e, &.{fb.title})) return resolvedFromFallback(spec.canonical, fb, fb_fit);
            return resolvedFromEntry(spec.canonical, e, e_fit, opts.machine);
        }
        return resolvedFromFallback(spec.canonical, fb, fallbackFit(fb, opts.machine));
    }
    const chosen = best orelse return null;
    return resolvedFromEntry(spec.canonical, chosen, entryFit(chosen, opts.machine), opts.machine);
}

fn resolveCatalogDirect(raw: []const u8, opts: ResolveOptions) ?Resolved {
    var norm_buf: [96]u8 = undefined;
    const norm = normalizeKey(&norm_buf, raw) orelse return null;
    var best: ?*const catalog.Entry = null;
    for (opts.entries) |*e| {
        if (!matchesDirectEntry(norm, e)) continue;
        if (best == null or entryBeats(e, best.?, opts.machine)) best = e;
    }
    const chosen = best orelse return null;
    return resolvedFromEntry(null, chosen, entryFit(chosen, opts.machine), opts.machine);
}

fn matchesDirectEntry(norm: []const u8, e: *const catalog.Entry) bool {
    var t_buf: [96]u8 = undefined;
    if (normalizeKey(&t_buf, e.title)) |tn| if (std.mem.eql(u8, norm, tn)) return true;
    var r_buf: [96]u8 = undefined;
    if (normalizeKey(&r_buf, std.fs.path.basename(e.repo))) |rn| if (std.mem.eql(u8, norm, rn)) return true;
    return false;
}

fn entryMatchesAnyTitle(e: *const catalog.Entry, titles: []const []const u8) bool {
    var e_title_buf: [96]u8 = undefined;
    const e_title = normalizeKey(&e_title_buf, e.title) orelse "";
    var e_repo_buf: [96]u8 = undefined;
    const e_repo = normalizeKey(&e_repo_buf, std.fs.path.basename(e.repo)) orelse "";
    for (titles) |wanted| {
        var w_buf: [96]u8 = undefined;
        const w = normalizeKey(&w_buf, wanted) orelse continue;
        if (std.mem.eql(u8, e_title, w) or std.mem.startsWith(u8, e_title, w) or std.mem.startsWith(u8, e_repo, w)) return true;
    }
    return false;
}

/// Applies the shared pre-M5 `.drafts` policy matching `models.chooseForStart`.
pub fn usesDrafter(e: *const catalog.Entry, maybe_mc: ?Machine) bool {
    if (e.drafter == null) return false;
    const mc = maybe_mc orelse return true;
    return !(mc.backend == .metal and e.m5 == .drafts and !isM5Chip(mc.chip()));
}

fn isM5Chip(chip: []const u8) bool {
    return containsIgnoreCase(chip, "M5");
}

fn resolvedFromEntry(alias_name: ?[]const u8, e: *const catalog.Entry, fit: FitTier, mc: ?Machine) Resolved {
    const drafting = usesDrafter(e, mc);
    return .{
        .kind = .catalog_alias,
        .target = e.repo,
        .revision = e.revision,
        .drafter = if (drafting) e.drafter else null,
        .drafter_revision = if (drafting) e.drafter_revision else null,
        .title = e.title,
        .format = displayFormat(e.format),
        .matched_alias = alias_name,
        .resident_bytes = e.residentBytes(),
        .need_bytes = models.need(e),
        .download_bytes = if (drafting) e.download else e.download_main orelse e.download,
        .fit = fit,
        .machines = e.machines,
        .recipe = e.recipe,
        .entry = e,
        .hf_dir = e.hf_dir,
    };
}

fn resolvedFromFallback(alias_name: []const u8, fb: FallbackSpec, fit: FitTier) Resolved {
    return .{
        .kind = .catalog_alias,
        .target = fb.repo,
        .revision = fb.revision,
        .title = fb.title,
        .format = displayFormat(fb.format),
        .matched_alias = alias_name,
        .fit = fit,
        .recipe = fb.recipe,
    };
}

/// Evaluates a catalog entry using the shared `models.fitOf` and `sys.memory_policy.margin` contract.
pub fn entryFit(e: *const catalog.Entry, maybe_mc: ?Machine) FitTier {
    const mc = maybe_mc orelse return .unknown;
    if (mc.backend == .none) return .unknown;
    if (mc.gpu_limit == 0 and e.machines == 1 and (if (mc.backend == .metal) e.metal else e.cuda)) return .unknown;
    return models.fitOf(e, &mc);
}

fn fallbackFit(fb: FallbackSpec, maybe_mc: ?Machine) FitTier {
    const mc = maybe_mc orelse return .unknown;
    if (mc.backend == .none) return .unknown;
    if (!(if (mc.backend == .metal) fb.metal else fb.cuda)) return .other_backend;
    return .unknown;
}

fn fitAcceptable(fit: FitTier) bool {
    return fit == .fits or fit == .tight or fit == .unknown;
}

fn fitOrder(fit: FitTier) u8 {
    return switch (fit) {
        .fits => 7,
        .tight => 6,
        .unknown => 5,
        .raise_limit => 4,
        .untested => 3,
        .too_big => 2,
        .pair => 1,
        .other_backend => 0,
    };
}

fn fidelityRank(raw_format: []const u8) u8 {
    if (containsIgnoreCase(raw_format, "bf16") or containsIgnoreCase(raw_format, "fp16") or containsIgnoreCase(raw_format, "lossless")) return 60;
    if (containsIgnoreCase(raw_format, "fp8") or containsIgnoreCase(raw_format, "8-bit") or containsIgnoreCase(raw_format, "oq8")) return 50;
    if (std.mem.eql(u8, displayFormat(raw_format), "TFQ")) return 45;
    if (containsIgnoreCase(raw_format, "6-bit") or containsIgnoreCase(raw_format, "oq6")) return 40;
    if (containsIgnoreCase(raw_format, "nvfp4") or containsIgnoreCase(raw_format, "4-bit") or containsIgnoreCase(raw_format, "oq4") or containsIgnoreCase(raw_format, "int4")) return 30;
    return 25;
}

fn entryBeats(cand: *const catalog.Entry, best: *const catalog.Entry, mc: ?Machine) bool {
    const cf = entryFit(cand, mc);
    const bf = entryFit(best, mc);
    if (fitOrder(cf) != fitOrder(bf)) return fitOrder(cf) > fitOrder(bf);
    if ((cand.hf_dir == null) != (best.hf_dir == null)) return cand.hf_dir == null;
    if (cf == .too_big or cf == .raise_limit) return models.need(cand) < models.need(best);
    const cr = fidelityRank(cand.format);
    const br = fidelityRank(best.format);
    if (cr != br) return cr > br;
    return cand.residentBytes() > best.residentBytes();
}

/// Returns the closest known alias within edit distance <= 2 for a mistyped model name.
pub fn suggestAlias(raw: []const u8, entries: []const catalog.Entry) ?[]const u8 {
    var norm_buf: [96]u8 = undefined;
    const norm = normalizeSlug(&norm_buf, raw) orelse return null;
    if (norm.len == 0) return null;
    const max_dist: usize = if (norm.len <= 2) 1 else 2;
    var best_name: ?[]const u8 = null;
    var best_dist: usize = max_dist + 1;
    for (alias_table) |spec| {
        for (spec.names) |alias_name| {
            var a_buf: [96]u8 = undefined;
            const a_slug = normalizeSlug(&a_buf, alias_name) orelse continue;
            const d = editDistance(norm, a_slug);
            if (d > 0 and d < best_dist) {
                best_dist = d;
                best_name = spec.canonical;
            }
        }
    }
    for (entries) |e| {
        var t_buf: [96]u8 = undefined;
        const t_slug = normalizeSlug(&t_buf, e.title) orelse continue;
        const d = editDistance(norm, t_slug);
        if (d > 0 and d < best_dist) {
            best_dist = d;
            best_name = e.title;
        }
    }
    return if (best_dist <= max_dist) best_name else null;
}

/// Levenshtein edit distance on lowercase ASCII slugs up to 96 bytes.
pub fn editDistance(a: []const u8, b: []const u8) usize {
    if (a.len > 96 or b.len > 96) return std.math.maxInt(usize);
    if (a.len == 0) return b.len;
    if (b.len == 0) return a.len;
    var prev: [97]usize = undefined;
    var curr: [97]usize = undefined;
    for (0..b.len + 1) |j| prev[j] = j;
    for (a, 0..) |ca, i| {
        curr[0] = i + 1;
        for (b, 0..) |cb, j| {
            const cost: usize = if (std.ascii.toLower(ca) == std.ascii.toLower(cb)) 0 else 1;
            curr[j + 1] = @min(@min(prev[j + 1] + 1, curr[j] + 1), prev[j] + cost);
        }
        @memcpy(prev[0 .. b.len + 1], curr[0 .. b.len + 1]);
    }
    return prev[b.len];
}

fn normalizeSlug(buf: *[96]u8, raw: []const u8) ?[]const u8 {
    var len: usize = 0;
    var prev_dash = false;
    for (raw) |ch| {
        if (ch == ' ' or ch == '_' or ch == '-') {
            if (len > 0 and !prev_dash) {
                if (len >= buf.len) return null;
                buf[len] = '-';
                len += 1;
                prev_dash = true;
            }
            continue;
        }
        if (len >= buf.len) return null;
        buf[len] = std.ascii.toLower(ch);
        len += 1;
        prev_dash = false;
    }
    while (len > 0 and buf[len - 1] == '-') len -= 1;
    return buf[0..len];
}

fn normalizeKey(buf: *[96]u8, raw: []const u8) ?[]const u8 {
    var len: usize = 0;
    for (raw) |ch| {
        if (ch == ' ' or ch == '_' or ch == '-' or ch == '.') continue;
        if (len >= buf.len) return null;
        buf[len] = std.ascii.toLower(ch);
        len += 1;
    }
    return buf[0..len];
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}
