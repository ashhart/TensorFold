//! The drafters made for known targets, and the one serve pairs by itself: found in local files only, never downloaded.
const std = @import("std");
const json = @import("json");
const platform = @import("sys");
const fitq = @import("core").fitq;
const cli = @import("cli.zig");
const hub = @import("hub.zig");
const log = @import("log.zig");

/// The canonical ``model_type`` (``qwen4_moe`` reads ``qwen4_exp``), else ``text_config.model_type``, non-empty.
pub fn modelType(config: json.Value) ?[]const u8 {
    const canon = @import("checkpoint_config").canonicalModelType;
    if (config.get("model_type")) |t| if (t.truthy()) {
        const s = t.str() orelse return null;
        return canon(s);
    };
    const text = config.get("text_config") orelse return null;
    const t = text.get("model_type") orelse return null;
    return canon(t.str() orelse return null);
}

/// A drafter made for one family and shape: the target's hidden size and layer count, and the target to pull with it.
const Known = struct { model_type: []const u8, hidden: i64, layers: i64, repo: []const u8, target: []const u8 };
const known_drafters = [_]Known{.{ .model_type = "qwen3_5", .hidden = 5120, .layers = 64, .repo = "z-lab/Qwen3.8-27B-DFlash2", .target = "TensorFold/Qwen3.8-27B-MLX-4bit" }};

/// The repo ID of the drafter made for this checkpoint's family and shape (Qwen3.8-27B's DFlash2), else null.
pub fn knownDrafter(config: json.Value) ?[]const u8 {
    const kind = modelType(config) orelse return null;
    for (known_drafters) |d| {
        if (!std.mem.eql(u8, kind, d.model_type)) continue;
        for ([_]?json.Value{ config, config.get("text_config") }) |source| {
            const src = source orelse continue;
            const hidden = (src.get("hidden_size") orelse continue).int64() orelse continue;
            const layers = (src.get("num_hidden_layers") orelse continue).int64() orelse continue;
            if (hidden == d.hidden and layers == d.layers) return d.repo;
        }
    }
    return null;
}

/// A DFlash2 drafter's folder (config.json has dflash_config) given as the model: the line serve refuses it with.
pub fn servedAsModel(a: std.mem.Allocator, io: std.Io, model: []const u8, dir: []const u8) !?[]const u8 {
    if (try @import("core").solospec.config.detect(a, io, dir)) {
        return try std.fmt.allocPrint(a, "{s} is a SoloSpec adapter drafter, not a model: serve the base model with --drafter {s}", .{ model, model });
    }
    const bytes = @import("checkpoint_config").optional(a, io, dir) orelse return null;
    const parsed = try json.parse(a, bytes);
    if (parsed != .ok or parsed.ok.get("dflash_config") == null) return null;
    const at_root = try std.fs.path.join(a, &.{ dir, "tokenizer.json" });
    const in_folder = try std.fs.path.join(a, &.{ dir, "tokenizer", "tokenizer.json" });
    const has = for ([_][]const u8{ at_root, in_folder }) |p| {
        if (std.Io.Dir.cwd().access(io, p, .{})) |_| break true else |_| {}
    } else false;
    const missing = if (has) "" else try std.fmt.allocPrint(a, " and holds no tokenizer ({s} or {s})", .{ at_root, in_folder });
    for (known_drafters) |d| {
        const cached = try std.mem.concat(a, u8, &.{ "models--", try std.mem.replaceOwned(u8, a, d.repo, "/", "--") });
        if (!std.mem.eql(u8, model, d.repo) and std.mem.indexOf(u8, dir, cached) == null) continue;
        return try std.fmt.allocPrint(a, "{s} is a DFlash2 drafter, not a model{s}: tensorfold pull {s}, then tensorfold serve {s} --drafter {s}", .{ model, missing, d.target, d.target, model });
    }
    return try std.fmt.allocPrint(a, "{s} is a DFlash2 drafter, not a model{s}: serve the model it drafts for with --drafter {s}", .{ model, missing, model });
}

/// The drafter's directory and the name it was given; `automatic` when serve took it from the table by itself.
pub const Selection = struct { dir: ?[]const u8 = null, name: ?[]const u8 = null, automatic: bool = false };

fn bundledInklingDrafter(a: std.mem.Allocator, io: std.Io, env: ?*const std.process.Environ.Map, target: []const u8) !?Selection {
    const enabled = if (env) |map|
        try platform.environment.value(bool, "TF_INK_AUTO_DRAFTER", map.get("TF_INK_AUTO_DRAFTER"), true)
    else
        try platform.environment.read(bool, "TF_INK_AUTO_DRAFTER", true);
    if (!enabled) return null;
    for ([_][]const u8{ "drafter", "dflash2" }) |sub| {
        const dir = try std.fs.path.join(a, &.{ target, sub });
        const bytes = @import("checkpoint_config").optional(a, io, dir) orelse continue;
        const parsed = try json.parse(a, bytes);
        if (parsed != .ok) continue;
        const df = parsed.ok.get("dflash_config") orelse continue;
        if (df != .object) continue;
        const weights = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
        _ = std.Io.Dir.cwd().statFile(io, weights, .{}) catch continue;
        return .{ .dir = dir, .name = sub, .automatic = true };
    }
    return null;
}

/// Loop CUDA serves plain by default. The mtp keyword opens the target's own head.
pub fn loopSelection(model_type: []const u8, backend: []const u8, name: ?[]const u8, target: []const u8) ?Selection {
    if (!std.mem.eql(u8, model_type, "sensenova_loop") or !std.mem.eql(u8, backend, "cuda")) return null;
    const explicit = name orelse return .{};
    if (std.mem.eql(u8, explicit, "none")) return .{};
    if (!std.mem.eql(u8, explicit, "mtp")) return null;
    return .{ .dir = target, .name = explicit };
}

fn fitqMessage(a: std.mem.Allocator, prefix: []const u8, err: anyerror, why: *const fitq.Why) ![]const u8 {
    const detail = if (why.len > 0) why.text() else @errorName(err);
    return std.fmt.allocPrint(a, "{s}: {s}", .{ prefix, detail });
}

fn expandHome(a: std.mem.Allocator, env: ?*const std.process.Environ.Map, path: []const u8) ![]const u8 {
    if (!std.mem.startsWith(u8, path, "~/")) return path;
    const home = if (env) |e| e.get("HOME") orelse e.get("USERPROFILE") orelse "" else "";
    return std.fs.path.join(a, &.{ home, path[2..] });
}

/// Validates a FITQ model folder (`model.fitq`) before serving; non-FITQ folders pass through untouched.
pub fn validateFitqModel(a: std.mem.Allocator, io: std.Io, dir: []const u8, problem: *[]const u8) !bool {
    if (!fitq.folder.hasModelFile(io, dir)) return true;
    var why: fitq.Why = .{};
    var info = (fitq.folder.detectModel(a, io, dir, .{ .why = &why }) catch |e| {
        if (e == error.OutOfMemory) return e;
        problem.* = try fitqMessage(a, "FITQ model folder refused", e, &why);
        return false;
    }) orelse return true;
    info.deinit();
    return true;
}

fn pairFitqDrafter(
    a: std.mem.Allocator,
    io: std.Io,
    target: []const u8,
    explicit_path: ?[]const u8,
    display_name: []const u8,
    automatic: bool,
    problem: *[]const u8,
) !?Selection {
    var why: fitq.Why = .{};
    var model = (fitq.folder.detectModel(a, io, target, .{ .why = &why }) catch |e| {
        if (e == error.OutOfMemory) return e;
        problem.* = try fitqMessage(a, "FITQ model folder refused", e, &why);
        return null;
    }) orelse {
        problem.* = "FITQ drafter requires a FITQ model folder (model.fitq)";
        return null;
    };
    defer model.deinit();
    why = .{};
    var paired = (fitq.folder.discoverDrafter(a, io, &model, explicit_path, .{ .why = &why }) catch |e| {
        if (e == error.OutOfMemory) return e;
        problem.* = try fitqMessage(a, "FITQ drafter refused", e, &why);
        return null;
    }) orelse return .{};
    defer paired.deinit();
    return .{ .dir = try a.dupe(u8, paired.info.path), .name = display_name, .automatic = automatic };
}

/// --drafter as given (none: no drafter), else a bundled sidecar or known local drafter; null: `problem`.
pub fn select(a: std.mem.Allocator, io: std.Io, env: ?*const std.process.Environ.Map, target: []const u8, explicit: ?[]const u8, no_drafts: bool, backend: []const u8, problem: *[]const u8) !?Selection {
    if (explicit) |name| {
        if (std.mem.eql(u8, name, "none")) return .{};
        const expanded = try expandHome(a, env, name);
        if (std.mem.endsWith(u8, expanded, fitq.file_extension))
            return pairFitqDrafter(a, io, target, expanded, name, false, problem);
        const dir = try hub.resolve(a, io, env, name, problem) orelse return null;
        if (fitq.folder.hasAnyFitqFile(io, dir))
            return pairFitqDrafter(a, io, target, dir, name, false, problem);
        return .{ .dir = dir, .name = name };
    }
    // --no-drafts serves the plain reference, and the HIP engine runs no DFlash2 yet
    if (no_drafts or std.mem.eql(u8, backend, "rocm")) return .{};
    if (fitq.folder.hasModelFile(io, target) and fitq.folder.hasBundledDrafter(io, target))
        return pairFitqDrafter(a, io, target, null, fitq.folder.drafter_filename, true, problem);
    const bytes = @import("checkpoint_config").optional(a, io, target) orelse return .{};
    const parsed = try json.parse(a, bytes);
    if (parsed != .ok) return .{};
    if (std.mem.eql(u8, backend, "metal")) if (modelType(parsed.ok)) |mt| if (std.mem.eql(u8, mt, "inkling2_loop")) {
        if (try bundledInklingDrafter(a, io, env, target)) |bundled| return bundled;
    };
    const name = knownDrafter(parsed.ok) orelse return .{};
    var uncached: []const u8 = "";
    const dir = try hub.resolve(a, io, env, name, &uncached) orelse return .{};
    return .{ .dir = dir, .name = name, .automatic = true };
}

/// `open`'s engine; a drafter serve chose by itself that does not open is dropped, and the target opens alone.
pub fn openOrPlain(open: anytype, head: anytype, args: *cli.Args, automatic: bool, problem: *[]const u8) @typeInfo(@TypeOf(open)).@"fn".return_type.? {
    if (!automatic) return @call(.auto, open, head ++ .{ args.*, problem });
    if (@call(.auto, open, head ++ .{ args.*, problem })) |opened| {
        if (opened != null) return opened;
    } else |e| {
        if (problem.*.len == 0) problem.* = @errorName(e);
    }
    const why = problem.*;
    const name = args.drafter_name orelse "";
    args.drafter = null;
    args.drafter_name = null;
    problem.* = "";
    const plain = (try @call(.auto, open, head ++ .{ args.*, problem })) orelse return null;
    log.line("drafter {s} did not open ({s}): serving without it", .{ name, why });
    return plain;
}
