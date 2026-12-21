//! Actionable smart refusals: plain-language diagnostics and safe next commands for load/runtime errors.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const schema_version: u32 = 1;
pub const min_context: u32 = 512;

pub const Backend = enum {
    metal,
    cuda,
    rocm,
    vulkan,
    cpu,
    unknown,

    pub fn label(self: Backend) []const u8 {
        return switch (self) {
            .metal => "Metal",
            .cuda => "CUDA",
            .rocm => "ROCm",
            .vulkan => "Vulkan",
            .cpu => "CPU",
            .unknown => "this backend",
        };
    }
};

pub const OsKind = enum { macos, linux, windows, other };
pub const LocatorKind = enum { unknown, hub_repo, local_path };

pub const Category = enum {
    unsupported_architecture,
    tfq_expert_sidecars_unsupported,
    missing_tensor,
    out_of_memory,
    context_too_large,
    missing_grammar_library,
    driver_too_old,
    corrupt_shard,
    checksum_mismatch,
    slow_or_tmpfs_spill,

    pub fn code(self: Category) []const u8 {
        return @tagName(self);
    }
};

pub const Context = struct {
    backend: Backend = .unknown,
    os: OsKind = .linux,
    model_id: []const u8 = "",
    model_locator: LocatorKind = .unknown,
    model_type: []const u8 = "",
    memory_gib: u64 = 0,
    weights_gib: u64 = 0,
    requested_context: u32 = 0,
    model_max_context: u32 = 0,
    shard_path: []const u8 = "",
    tensor_name: []const u8 = "",
    driver_version: []const u8 = "",
    spill_path: []const u8 = "",
    spill_fs: []const u8 = "",
};

pub const Hint = struct {
    arena: std.heap.ArenaAllocator,
    category: Category,
    code: []const u8,
    what: []const u8,
    why: []const u8,
    next_command: []const u8,
    next_argv: []const []const u8,
    alt_command: ?[]const u8 = null,
    suggested_context: ?u32 = null,
    suggested_model: ?[]const u8 = null,

    pub fn deinit(self: *Hint) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

const JsonHint = struct {
    schema_version: u32,
    category: []const u8,
    what: []const u8,
    why: []const u8,
    next_command: []const u8,
    next_argv: []const []const u8,
    alt_command: ?[]const u8,
    suggested_context: ?u32,
    suggested_model: ?[]const u8,
};

/// Maps an exact Zig error name to a user-facing refusal category.
pub fn fromErrorName(name: []const u8) ?Category {
    if (std.mem.eql(u8, name, "UnsupportedArchitecture") or std.mem.eql(u8, name, "UnsupportedModelType")) return .unsupported_architecture;
    if (std.mem.eql(u8, name, "TfqExpertSidecarsUnsupported") or (std.mem.startsWith(u8, name, "Tfq") and std.mem.endsWith(u8, name, "MoeUnsupported"))) return .tfq_expert_sidecars_unsupported;
    if (std.mem.eql(u8, name, "MissingTensor")) return .missing_tensor;
    if (std.mem.eql(u8, name, "OutOfMemory") or std.mem.eql(u8, name, "OutOfDeviceMemory")) return .out_of_memory;
    if (std.mem.eql(u8, name, "ContextTooLarge") or std.mem.eql(u8, name, "ContextLengthExceeded")) return .context_too_large;
    if (std.mem.eql(u8, name, "NoGrammarLibrary") or std.mem.eql(u8, name, "MissingGrammarLibrary") or std.mem.eql(u8, name, "GrammarLibraryUnavailable")) return .missing_grammar_library;
    if (std.mem.eql(u8, name, "DriverTooOld") or std.mem.eql(u8, name, "DriverUnavailable")) return .driver_too_old;
    if (std.mem.eql(u8, name, "CorruptShard") or std.mem.eql(u8, name, "InvalidSafetensors") or std.mem.eql(u8, name, "TruncatedFile")) return .corrupt_shard;
    if (std.mem.endsWith(u8, name, "ChecksumMismatch")) return .checksum_mismatch;
    if (std.mem.eql(u8, name, "SlowOrTmpfsSpill") or std.mem.eql(u8, name, "TmpfsSpillUnsupported")) return .slow_or_tmpfs_spill;
    return null;
}

/// Maps any Zig error value to a user-facing refusal category.
pub fn fromError(err: anyerror) ?Category {
    return fromErrorName(@errorName(err));
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Classifies raw engine or loader error prose with specific failure precedence over filenames.
pub fn classifyMessage(msg: []const u8) ?Category {
    if (containsIgnoreCase(msg, "checksum") or containsIgnoreCase(msg, "sha-256") or containsIgnoreCase(msg, "sha256 mismatch") or containsIgnoreCase(msg, "digest mismatch")) return .checksum_mismatch;
    if (containsIgnoreCase(msg, "corrupt") or containsIgnoreCase(msg, "truncated") or containsIgnoreCase(msg, "invalid safetensors") or containsIgnoreCase(msg, "unexpected eof")) return .corrupt_shard;
    if (containsIgnoreCase(msg, "missing tensor") or containsIgnoreCase(msg, "missingtensor")) return .missing_tensor;
    if (containsIgnoreCase(msg, "libtfgrammar") or containsIgnoreCase(msg, "tfgrammar.dll") or containsIgnoreCase(msg, "grammar library") or containsIgnoreCase(msg, "nogrammarlibrary")) return .missing_grammar_library;
    if (containsIgnoreCase(msg, "r580") or containsIgnoreCase(msg, "driver too old") or (containsIgnoreCase(msg, "driver") and containsIgnoreCase(msg, "older"))) return .driver_too_old;
    if (containsIgnoreCase(msg, "tmpfs") or containsIgnoreCase(msg, "ramfs") or containsIgnoreCase(msg, "slow spill")) return .slow_or_tmpfs_spill;
    if (containsIgnoreCase(msg, "context_length_exceeded") or containsIgnoreCase(msg, "context too large") or containsIgnoreCase(msg, "context window")) return .context_too_large;
    if (containsIgnoreCase(msg, "out of memory") or containsIgnoreCase(msg, "out of device memory") or containsIgnoreCase(msg, "insufficient memory")) return .out_of_memory;
    const has_sidecar = containsIgnoreCase(msg, ".tffp6") or containsIgnoreCase(msg, "expert sidecar") or containsIgnoreCase(msg, "sidecar");
    const has_unsup = containsIgnoreCase(msg, "unsupported") or containsIgnoreCase(msg, "not supported") or containsIgnoreCase(msg, "not available on") or containsIgnoreCase(msg, "incompatible") or containsIgnoreCase(msg, "requires cuda") or containsIgnoreCase(msg, "cuda only");
    if (has_sidecar and has_unsup) return .tfq_expert_sidecars_unsupported;
    if (containsIgnoreCase(msg, "no registered zig family") or containsIgnoreCase(msg, "unsupported architecture") or containsIgnoreCase(msg, "unsupported model_type") or containsIgnoreCase(msg, "minicpm5_moe") or containsIgnoreCase(msg, "no backend for") or containsIgnoreCase(msg, "tensorfold-dsv41")) return .unsupported_architecture;
    return null;
}

const CatalogCandidate = struct { repo: []const u8, min_gib: u64 };

const metal_candidates = [_]CatalogCandidate{
    .{ .repo = "TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP", .min_gib = 96 },
    .{ .repo = "TensorFold/Qwen3.8-27B-MLX-4bit", .min_gib = 24 },
    .{ .repo = "LiquidAI/LFM2.5-24B-A2B-MLX-4bit", .min_gib = 16 },
    .{ .repo = "mlx-community/Qwen3.5-2B-MLX-4bit", .min_gib = 0 },
};

const cuda_candidates = [_]CatalogCandidate{
    .{ .repo = "TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP", .min_gib = 96 },
    .{ .repo = "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit", .min_gib = 24 },
    .{ .repo = "LiquidAI/LFM2.5-24B-A2B-MLX-4bit", .min_gib = 16 },
    .{ .repo = "mlx-community/Qwen3.5-2B-MLX-4bit", .min_gib = 0 },
};

const rocm_candidates = [_]CatalogCandidate{
    .{ .repo = "TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP", .min_gib = 96 },
    .{ .repo = "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit", .min_gib = 24 },
    .{ .repo = "TensorFold/Qwen3.8-27B-MLX-4bit", .min_gib = 24 },
    .{ .repo = "mlx-community/Qwen3.5-2B-MLX-4bit", .min_gib = 0 },
};

const qwen35_only_candidates = [_]CatalogCandidate{
    .{ .repo = "mlx-community/Qwen3.5-2B-MLX-4bit", .min_gib = 0 },
};

fn sameModelId(candidate: []const u8, exclude: []const u8) bool {
    if (exclude.len == 0) return false;
    const base = if (std.mem.indexOfScalar(u8, exclude, '@')) |at| exclude[0..at] else exclude;
    return std.ascii.eqlIgnoreCase(candidate, base);
}

/// Selects a backend-compatible catalog model that fits `memory_gib` and differs from `exclude_model`.
pub fn recommendModel(backend: Backend, memory_gib: u64, exclude_model: []const u8) ?[]const u8 {
    const list: []const CatalogCandidate = switch (backend) {
        .metal => &metal_candidates,
        .cuda => &cuda_candidates,
        .rocm => &rocm_candidates,
        .cpu, .vulkan => &qwen35_only_candidates,
        .unknown => return null,
    };
    for (list) |cand| {
        if (memory_gib >= cand.min_gib and !sameModelId(cand.repo, exclude_model)) return cand.repo;
    }
    return null;
}

/// Computes a strictly smaller valid `--context`, bounded by `model_max_context`, or null when impossible.
pub fn suggestContext(ctx: Context) ?u32 {
    if (ctx.model_max_context > 0 and ctx.requested_context > ctx.model_max_context) {
        var cap = ctx.model_max_context;
        if (ctx.memory_gib > 0 and ctx.weights_gib > 0 and ctx.memory_gib > ctx.weights_gib) {
            const headroom = ctx.memory_gib - ctx.weights_gib;
            if (headroom <= 4) cap = @min(cap, 4096) else if (headroom <= 8) cap = @min(cap, 8192);
        }
        return if (cap > 0 and cap < ctx.requested_context) cap else null;
    }

    const base: u32 = if (ctx.requested_context > 0)
        if (ctx.model_max_context > 0) @min(ctx.requested_context, ctx.model_max_context) else ctx.requested_context
    else if (ctx.model_max_context > 0)
        ctx.model_max_context
    else
        16384;

    var target: u32 = base / 2;
    if (ctx.memory_gib > 0 and ctx.weights_gib > 0 and ctx.memory_gib > ctx.weights_gib) {
        const headroom = ctx.memory_gib - ctx.weights_gib;
        if (headroom <= 4) target = @min(target, 4096) else if (headroom <= 8) target = @min(target, 8192) else if (headroom <= 16) target = @min(target, 16384);
    } else if (ctx.memory_gib > 0 and ctx.memory_gib <= 16) {
        target = @min(target, 4096);
    }
    if (ctx.model_max_context > 0) target = @min(target, ctx.model_max_context);

    const tiers = [_]u32{ 65536, 32768, 16384, 8192, 4096, 2048, 1024, 512 };
    for (tiers) |t| {
        if (t > target) continue;
        if (ctx.requested_context > 0 and t >= ctx.requested_context) continue;
        if (ctx.model_max_context > 0 and t > ctx.model_max_context) continue;
        return t;
    }
    return null;
}

/// Returns true when `text` looks like a HuggingFace repo ID (`owner/name[@rev]`), not a local path.
pub fn isHubRepoId(text: []const u8) bool {
    if (text.len < 3) return false;
    if (text[0] == '/' or text[0] == '.' or text[0] == '~' or text[0] == '\\') return false;
    if (text.len >= 2 and std.ascii.isAlphabetic(text[0]) and text[1] == ':') return false;
    for (text) |ch| if (ch <= 0x20 or ch == 0x7f or ch == '\\') return false;
    const base = if (std.mem.indexOfScalar(u8, text, '@')) |at| blk: {
        if (at + 1 >= text.len) return false;
        break :blk text[0..at];
    } else text;
    const slash = std.mem.indexOfScalar(u8, base, '/') orelse return false;
    if (slash == 0 or slash + 1 >= base.len) return false;
    if (std.mem.indexOfScalarPos(u8, base, slash + 1, '/') != null) return false;
    return true;
}

/// Resolves whether `model_id` is an existing path under `base_dir` or a Hub repo ID, matching server/hub.zig.
pub fn resolveLocatorKindInDir(base_dir: std.Io.Dir, io: std.Io, model_id: []const u8) LocatorKind {
    if (model_id.len == 0) return .unknown;
    if (std.mem.startsWith(u8, model_id, "~/") or !isHubRepoId(model_id)) return .local_path;
    if (base_dir.statFile(io, model_id, .{})) |_| {
        return .local_path;
    } else |e| switch (e) {
        error.FileNotFound => return .hub_repo,
        else => return .local_path,
    }
}

/// Resolves whether `model_id` is an existing local path (relative to cwd) or a Hub repo ID.
pub fn resolveLocatorKind(io: std.Io, model_id: []const u8) LocatorKind {
    return resolveLocatorKindInDir(std.Io.Dir.cwd(), io, model_id);
}

fn isConfirmedHubRepo(ctx: Context) bool {
    return ctx.model_locator == .hub_repo and isHubRepoId(ctx.model_id);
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

fn renderCommandAlloc(a: Allocator, os: OsKind, argv: []const []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    for (argv, 0..) |tok, i| {
        if (i > 0) try out.append(a, ' ');
        const q = try shellQuoteAlloc(a, os, tok);
        defer a.free(q);
        try out.appendSlice(a, q);
    }
    return out.toOwnedSlice(a);
}

fn dupArgv(a: Allocator, argv: []const []const u8) Allocator.Error![]const []const u8 {
    const out = try a.alloc([]const u8, argv.len);
    for (argv, 0..) |tok, i| out[i] = try a.dupe(u8, tok);
    return out;
}

fn grammarLibForOs(os: OsKind) []const u8 {
    return switch (os) {
        .macos => "libtfgrammar.dylib",
        .windows => "tfgrammar.dll",
        else => "libtfgrammar.so",
    };
}

fn modelOrPlaceholder(model_id: []const u8) []const u8 {
    return if (model_id.len > 0) model_id else "<model>";
}

/// Builds a refusal Hint directly from a Zig error if it maps to a known category.
pub fn buildFromError(a: Allocator, err: anyerror, ctx: Context) Allocator.Error!?Hint {
    const cat = fromError(err) orelse return null;
    return try build(a, cat, ctx);
}

/// Builds a refusal Hint directly from a raw engine/loader message if it classifies cleanly.
pub fn buildFromMessage(a: Allocator, msg: []const u8, ctx: Context) Allocator.Error!?Hint {
    const cat = classifyMessage(msg) orelse return null;
    return try build(a, cat, ctx);
}

/// Builds an owned, empathetic refusal Hint; caller reclaims all memory via `Hint.deinit()`.
pub fn build(backing: Allocator, category: Category, ctx: Context) Allocator.Error!Hint {
    var arena = std.heap.ArenaAllocator.init(backing);
    errdefer arena.deinit();
    const a = arena.allocator();
    const model = modelOrPlaceholder(ctx.model_id);
    const rec = recommendModel(ctx.backend, ctx.memory_gib, ctx.model_id);

    var what: []const u8 = "";
    var why: []const u8 = "";
    var next_argv: []const []const u8 = &.{};
    var alt_command: ?[]const u8 = null;
    var suggested_context: ?u32 = null;
    var suggested_model: ?[]const u8 = null;

    switch (category) {
        .unsupported_architecture => {
            if (std.mem.eql(u8, ctx.model_type, "deepseek_v41")) {
                what = try a.dupe(u8, "DeepSeek-V4.1 (deepseek_v41) checkpoints are served by the dedicated tensorfold-dsv41 binary.");
                const metal_hint = ctx.backend == .metal or (ctx.backend == .unknown and ctx.os == .macos);
                const cuda_hint = ctx.backend == .cuda or (ctx.backend == .unknown and ctx.os == .linux);
                why = if (metal_hint)
                    try a.dupe(u8, "Official macOS releases (`packaging/install.sh` or Homebrew) bundle tensorfold-dsv41 beside tensorfold for automatic handoff; or build with `zig build dsv41-metal-serve` and set TF_EXPERIMENTAL=deepseek (docs/recipes/deepseek-v41-metal.md).")
                else if (cuda_hint)
                    try a.dupe(u8, "Official Linux CUDA releases (`packaging/install.sh` when bundled) install tensorfold-dsv41 beside tensorfold for automatic handoff; or build with `zig build dsv41-serve` and set TF_EXPERIMENTAL=deepseek (docs/recipes/deepseek-v41-cuda.md).")
                else
                    try a.dupe(u8, "Serve deepseek_v41 with tensorfold-dsv41 and TF_EXPERIMENTAL=deepseek on macOS Metal (docs/recipes/deepseek-v41-metal.md) or Linux CUDA (docs/recipes/deepseek-v41-cuda.md).");
                next_argv = try dupArgv(a, &.{ "tensorfold-dsv41", "serve", model, "--parallel", "1", "--context", "32768", "--prompt-cache-gib", "1" });
                alt_command = if (metal_hint)
                    try a.dupe(u8, "zig build dsv41-metal-serve")
                else if (cuda_hint)
                    try a.dupe(u8, "zig build dsv41-serve")
                else
                    try a.dupe(u8, "zig build dsv41-metal-serve (macOS) / zig build dsv41-serve (Linux CUDA)");
            } else {
                const arch = if (ctx.model_type.len > 0) ctx.model_type else "this model architecture";
                what = try std.fmt.allocPrint(a, "TensorFold cannot serve {s} checkpoints on {s} in this build.", .{ arch, ctx.backend.label() });
                why = try std.fmt.allocPrint(a, "No native serving engine is registered for architecture `{s}` on {s} yet.", .{ arch, ctx.backend.label() });
                if (rec) |r| {
                    next_argv = try dupArgv(a, &.{ "tensorfold", "run", r });
                    suggested_model = try a.dupe(u8, r);
                    alt_command = try renderCommandAlloc(a, ctx.os, &.{ "tensorfold", "info", model });
                } else {
                    next_argv = try dupArgv(a, &.{ "tensorfold", "doctor" });
                    alt_command = try a.dupe(u8, "tensorfold models");
                }
            }
        },
        .tfq_expert_sidecars_unsupported => {
            const shard = if (ctx.shard_path.len > 0) ctx.shard_path else ".tffp6 sidecar files";
            what = try std.fmt.allocPrint(a, "This TFQ checkpoint uses expert sidecar files that are not supported on {s}.", .{ctx.backend.label()});
            why = try std.fmt.allocPrint(a, "Found {s} (a TFQ expert sidecar pack); {s} requires a compatible standard or MLX 4-bit checkpoint.", .{ shard, ctx.backend.label() });
            if (rec) |r| {
                next_argv = try dupArgv(a, &.{ "tensorfold", "run", r });
                suggested_model = try a.dupe(u8, r);
                alt_command = try a.dupe(u8, "tensorfold doctor");
            } else {
                next_argv = try dupArgv(a, &.{ "tensorfold", "doctor" });
            }
        },
        .missing_tensor => {
            what = if (ctx.tensor_name.len > 0)
                try std.fmt.allocPrint(a, "Checkpoint {s} is missing required weight tensor `{s}`.", .{ model, ctx.tensor_name })
            else
                try std.fmt.allocPrint(a, "Checkpoint {s} is missing one or more required weight tensors.", .{model});
            if (isConfirmedHubRepo(ctx)) {
                why = try a.dupe(u8, "The cached download may be incomplete, or this checkpoint uses a layout variant this loader does not expect.");
                next_argv = try dupArgv(a, &.{ "tensorfold", "pull", ctx.model_id });
                alt_command = try renderCommandAlloc(a, ctx.os, &.{ "tensorfold", "info", ctx.model_id });
            } else {
                why = try a.dupe(u8, "The checkpoint directory may be incomplete or use a layout variant this loader does not expect; inspect the directory and verify all weight shards.");
                next_argv = try dupArgv(a, &.{ "tensorfold", "info", model });
                alt_command = try a.dupe(u8, "tensorfold doctor");
            }
        },
        .out_of_memory => {
            const weights_too_big = ctx.memory_gib > 0 and ctx.weights_gib > 0 and ((ctx.weights_gib +| 2) >= ctx.memory_gib);
            const safe_ctx = if (weights_too_big) null else suggestContext(ctx);
            if (safe_ctx) |sc| {
                const ctx_s = try std.fmt.allocPrint(a, "{d}", .{sc});
                what = try std.fmt.allocPrint(a, "Ran out of memory while loading {s} on {s}.", .{ model, ctx.backend.label() });
                why = if (ctx.memory_gib > 0)
                    try std.fmt.allocPrint(a, "Weights plus the KV cache exceed the {d} GiB available memory budget.", .{ctx.memory_gib})
                else
                    try a.dupe(u8, "Weights plus the KV cache exceed available RAM/VRAM on this host.");
                next_argv = try dupArgv(a, &.{ "tensorfold", "run", model, "--context", ctx_s });
                alt_command = try renderCommandAlloc(a, ctx.os, &.{ "tensorfold", "fit", model });
                suggested_context = sc;
            } else {
                what = if (weights_too_big)
                    try std.fmt.allocPrint(a, "{s} needs about {d} GiB of weights, which exceeds your {d} GiB memory budget.", .{ model, ctx.weights_gib, ctx.memory_gib })
                else
                    try std.fmt.allocPrint(a, "Ran out of memory loading {s} and context cannot be reduced further safely.", .{model});
                why = try a.dupe(u8, "The checkpoint requires more memory than this host can spare; switch to a smaller compatible model or add memory.");
                if (rec) |r| {
                    next_argv = try dupArgv(a, &.{ "tensorfold", "run", r });
                    suggested_model = try a.dupe(u8, r);
                    alt_command = try renderCommandAlloc(a, ctx.os, &.{ "tensorfold", "fit", model });
                } else {
                    next_argv = try dupArgv(a, &.{ "tensorfold", "fit", model });
                    alt_command = try a.dupe(u8, "tensorfold doctor");
                }
            }
        },
        .context_too_large => {
            if (suggestContext(ctx)) |sc| {
                const ctx_s = try std.fmt.allocPrint(a, "{d}", .{sc});
                what = if (ctx.requested_context > 0)
                    try std.fmt.allocPrint(a, "Requested context length ({d} tokens) is too large for {s} on this machine.", .{ ctx.requested_context, model })
                else
                    try std.fmt.allocPrint(a, "The requested context length exceeds what {s} can fit in memory.", .{model});
                why = if (ctx.model_max_context > 0 and ctx.requested_context > ctx.model_max_context)
                    try std.fmt.allocPrint(a, "This checkpoint supports at most {d} tokens of context.", .{ctx.model_max_context})
                else
                    try a.dupe(u8, "KV cache memory grows linearly with context length and exceeds available RAM/VRAM headroom.");
                next_argv = try dupArgv(a, &.{ "tensorfold", "run", model, "--context", ctx_s });
                alt_command = try renderCommandAlloc(a, ctx.os, &.{ "tensorfold", "fit", model, "--context", ctx_s });
                suggested_context = sc;
            } else {
                what = try std.fmt.allocPrint(a, "Context for {s} cannot be reduced further within viable model limits.", .{model});
                why = try a.dupe(u8, "The failing context is already at or below the minimum usable window; choose a smaller compatible model or a machine with more memory.");
                if (rec) |r| {
                    next_argv = try dupArgv(a, &.{ "tensorfold", "run", r });
                    suggested_model = try a.dupe(u8, r);
                    alt_command = try renderCommandAlloc(a, ctx.os, &.{ "tensorfold", "fit", model });
                } else {
                    next_argv = try dupArgv(a, &.{ "tensorfold", "fit", model });
                    alt_command = try a.dupe(u8, "tensorfold doctor");
                }
            }
        },
        .missing_grammar_library => {
            const lib = grammarLibForOs(ctx.os);
            what = try std.fmt.allocPrint(a, "Grammar runtime library `{s}` is missing, so structured output and required tool calls cannot run.", .{lib});
            why = try a.dupe(u8, "TensorFold loads the optional grammar library from ../lib, beside the binary, or the OS library search path to enforce JSON schemas and required tool calls.");
            next_argv = try dupArgv(a, &.{ "tensorfold", "doctor" });
            alt_command = try a.dupe(u8, "zig build grammar -Dxgrammar=DIR");
        },
        .driver_too_old => {
            what = if (ctx.driver_version.len > 0)
                try std.fmt.allocPrint(a, "GPU driver {s} is too old to load TensorFold {s} kernels.", .{ ctx.driver_version, ctx.backend.label() })
            else
                try std.fmt.allocPrint(a, "The installed GPU driver is too old to load TensorFold {s} kernels.", .{ctx.backend.label()});
            why = switch (ctx.backend) {
                .metal => try a.dupe(u8, "This kernel path needs a newer macOS / Metal release on Apple Silicon (macOS 26+ enables Metal 4)."),
                .cuda => try a.dupe(u8, "TensorFold CUDA kernels require CUDA 13.0 (NVIDIA driver branch R580 or newer)."),
                .rocm => try a.dupe(u8, "TensorFold ROCm kernels require a current ROCm HIP runtime (libamdhip64) and amdgpu /dev/kfd kernel driver."),
                .vulkan => try a.dupe(u8, "TensorFold Vulkan kernels require an up-to-date Vulkan ICD and GPU driver."),
                .cpu, .unknown => try a.dupe(u8, "The active GPU driver does not meet the minimum runtime version required by this backend."),
            };
            next_argv = try dupArgv(a, &.{ "tensorfold", "doctor" });
            if (ctx.backend == .cuda) {
                alt_command = if (ctx.os == .windows)
                    try a.dupe(u8, "Install NVIDIA driver R580+ from nvidia.com/drivers and reboot")
                else
                    try a.dupe(u8, "Install NVIDIA driver R580+ via your Linux package manager or NVIDIA installer and reboot");
            }
        },
        .corrupt_shard => {
            what = if (ctx.shard_path.len > 0)
                try std.fmt.allocPrint(a, "Checkpoint file `{s}` appears truncated or unreadable.", .{ctx.shard_path})
            else
                try std.fmt.allocPrint(a, "A weight shard in {s} appears truncated or unreadable.", .{model});
            if (isConfirmedHubRepo(ctx)) {
                why = try a.dupe(u8, "An interrupted download, disk-full write, or filesystem error left an incomplete shard header or payload.");
                next_argv = try dupArgv(a, &.{ "tensorfold", "pull", ctx.model_id });
                alt_command = try a.dupe(u8, "tensorfold doctor");
            } else {
                why = try a.dupe(u8, "The checkpoint file is truncated or unreadable; inspect the directory and re-copy or re-verify the checkpoint files from source.");
                next_argv = try dupArgv(a, &.{ "tensorfold", "info", model });
                alt_command = try a.dupe(u8, "tensorfold doctor");
            }
        },
        .checksum_mismatch => {
            what = if (ctx.shard_path.len > 0)
                try std.fmt.allocPrint(a, "File `{s}` failed its integrity checksum check.", .{ctx.shard_path})
            else
                try std.fmt.allocPrint(a, "A shard in {s} failed its integrity checksum check.", .{model});
            if (isConfirmedHubRepo(ctx)) {
                why = try a.dupe(u8, "The bytes on disk do not match the expected digest, usually due to a partial transfer or storage corruption.");
                next_argv = try dupArgv(a, &.{ "tensorfold", "pull", ctx.model_id });
                const rm_cmd = try renderCommandAlloc(a, ctx.os, &.{ "tensorfold", "rm", ctx.model_id });
                if (ctx.os == .windows) {
                    alt_command = rm_cmd;
                } else {
                    const pull_cmd = try renderCommandAlloc(a, ctx.os, &.{ "tensorfold", "pull", ctx.model_id });
                    alt_command = try std.fmt.allocPrint(a, "{s} && {s}", .{ rm_cmd, pull_cmd });
                }
            } else {
                why = try a.dupe(u8, "The checkpoint bytes on disk do not match the expected digest; inspect the directory and re-verify or re-copy from source.");
                next_argv = try dupArgv(a, &.{ "tensorfold", "info", model });
                alt_command = try a.dupe(u8, "tensorfold doctor");
            }
        },
        .slow_or_tmpfs_spill => {
            const loc = if (ctx.spill_path.len > 0) ctx.spill_path else "the spill directory";
            const fs_lbl = if (ctx.spill_fs.len > 0) ctx.spill_fs else "tmpfs or slow storage";
            what = try std.fmt.allocPrint(a, "Refusing unsafe spill storage at {s} ({s}).", .{ loc, fs_lbl });
            why = if (containsIgnoreCase(fs_lbl, "tmpfs") or containsIgnoreCase(fs_lbl, "ramfs"))
                try a.dupe(u8, "Spilling evicted KV states into RAM-backed tmpfs/ramfs consumes system RAM and triggers out-of-memory kills.")
            else
                try a.dupe(u8, "HDD, network, and FUSE mounts stall mmap weight reads and prompt-cache spill I/O.");
            const ssd_hint = if (ctx.os == .windows) "<local-ntfs-ssd-dir>" else "<local-ssd-dir>";
            next_argv = try dupArgv(a, &.{ "tensorfold", "serve", model, "--prompt-cache-disk", ssd_hint });
            alt_command = try renderCommandAlloc(a, ctx.os, &.{ "tensorfold", "doctor", "--spill-dir", ssd_hint });
        },
    }

    const next_command = try renderCommandAlloc(a, ctx.os, next_argv);
    return .{
        .arena = arena,
        .category = category,
        .code = category.code(),
        .what = what,
        .why = why,
        .next_command = next_command,
        .next_argv = next_argv,
        .alt_command = alt_command,
        .suggested_context = suggested_context,
        .suggested_model = suggested_model,
    };
}

/// Formats an actionable smart refusal hint as empathetic, scannable terminal prose.
pub fn formatHuman(h: Hint, out: *std.Io.Writer) !void {
    try out.print("Error: {s}\n", .{h.what});
    try out.print("  Why:  {s}\n", .{h.why});
    try out.print("  Next: {s}\n", .{h.next_command});
    if (h.alt_command) |alt| try out.print("  Also: {s}\n", .{alt});
}

/// Encodes a smart refusal Hint as owned indented JSON; caller frees the slice with `a.free`.
pub fn formatJsonAlloc(a: Allocator, h: Hint) Allocator.Error![]u8 {
    const payload: JsonHint = .{
        .schema_version = schema_version,
        .category = h.code,
        .what = h.what,
        .why = h.why,
        .next_command = h.next_command,
        .next_argv = h.next_argv,
        .alt_command = h.alt_command,
        .suggested_context = h.suggested_context,
        .suggested_model = h.suggested_model,
    };
    return std.json.Stringify.valueAlloc(a, payload, .{ .whitespace = .indent_2 });
}

test {
    _ = @import("refusal_hints_test.zig");
}
