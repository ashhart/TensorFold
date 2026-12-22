//! `tensorfold run`: resolve alias/HF repo/local path, plan auto-pull, enforce auth/fit, and launch.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const catalog = @import("catalog.zig");
const cli_hints = @import("cli_hints.zig");
const dsv41_handoff = @import("dsv41_handoff.zig");
const interactive_picker = @import("interactive_picker.zig");
const hub = @import("hub.zig");
const model_ref = @import("model_ref.zig");
const models = @import("models.zig");
const pull = @import("pull.zig");
const run_check = @import("run_check.zig");
const run_dsv41 = @import("run_dsv41.zig");
const sys = @import("sys");
const Machine = sys.machine.Machine;

pub const usage =
    \\usage: tensorfold run [MODEL] [--serve] [--host HOST] [--port PORT]
    \\                      [--context N] [--parallel N|auto] [--api-key KEY]
    \\                      [--require-api-key] [--check] [--dry-run] [--json]
    \\
    \\  MODEL may be a short alias (qwen4-35b, gemma4, lfm2.5, inkling2-mini, dsv41),
    \\  a Hugging Face repo id (hf:owner/repo or owner/repo), or a local directory.
    \\  Omit MODEL to pick the top hardware-recommended checkpoint automatically.
    \\
;

pub const Parallel = union(enum) { default, auto, fixed: u32 };
pub const Mode = enum { chat, serve };
pub const PlanSource = enum { recommended, alias, hf_repo, local_dir };
pub const AuthPosture = enum {
    loopback_open,
    key_protected,
    chat_session,

    pub fn label(self: AuthPosture) []const u8 {
        return switch (self) {
            .loopback_open => "loopback-open",
            .key_protected, .chat_session => "key-protected",
        };
    }
};

/// Parsed arguments for `tensorfold run`.
pub const Options = struct {
    model: ?[]const u8 = null,
    serve: bool = false,
    host: []const u8 = "127.0.0.1",
    host_explicit: bool = false,
    port: u16 = 8080,
    port_explicit: bool = false,
    context: ?u32 = null,
    parallel: Parallel = .default,
    api_key: ?[]const u8 = null,
    require_api_key: bool = false,
    check: bool = false,
    dry_run: bool = false,
    json: bool = false,
    help: bool = false,
};

pub const ParseResult = union(enum) { ok: Options, err: []const u8 };

/// Complete execution plan produced before any download or subprocess launch.
pub const Plan = struct {
    source: PlanSource,
    title: []const u8,
    target: []const u8,
    served_name: []const u8,
    repo: ?[]const u8 = null,
    revision: ?[]const u8 = null,
    drafter: ?[]const u8 = null,
    drafter_revision: ?[]const u8 = null,
    local_model_dir: ?[]const u8 = null,
    local_drafter_dir: ?[]const u8 = null,
    format: []const u8,
    fit: model_ref.FitTier = .unknown,
    memory_bytes: ?u64 = null,
    cached: bool,
    needs_pull: bool,
    pull_specs: []const []const u8,
    mode: Mode,
    check: bool,
    delegates_start_check: bool = false,
    uses_dsv41: bool = false,
    dry_run: bool,
    host: []const u8,
    port: u16,
    endpoint: []const u8,
    auth: AuthPosture,
    context: ?u32 = null,
    parallel: Parallel = .default,
    display_command: []const []const u8,
    exec_command: []const []const u8,
};

pub const PlanOutcome = union(enum) {
    ready: Plan,
    not_found: struct { input: []const u8, suggestion: ?[]const u8 },
    invalid: []const u8,
    refused: []const u8,
};

/// Injectable dependencies for deterministic host unit tests.
pub const Deps = struct {
    entries: []const catalog.Entry = &catalog.entries,
    machine: ?Machine = null,
    cache_override: ?[]const u8 = null,
    exe: ?[]const u8 = null,
    dsv41_exe: ?[]const u8 = null,
    is_windows: ?bool = null,
    check_timeout_ms: u64 = 120_000,
    pull_ctx: ?*anyopaque = null,
    pull_fn: ?*const fn (?*anyopaque, Allocator, std.Io, *std.Io.Writer, *std.Io.Writer, ?*const std.process.Environ.Map, ?[]const u8, []const u8) anyerror!u8 = null,
    exec_ctx: ?*anyopaque = null,
    exec_fn: ?*const fn (?*anyopaque, []const []const u8) anyerror!u8 = null,
    check_ctx: ?*anyopaque = null,
    check_fn: ?*const fn (?*anyopaque, []const []const u8, Plan) anyerror!u8 = null,
    picker_ctx: ?*anyopaque = null,
    picker_fn: ?*const fn (?*anyopaque, Allocator, std.Io, *std.Io.Writer, ?*const std.process.Environ.Map) anyerror!?[]const u8 = null,
};

/// Complete set of exclusive low-level runner flags across all engine runner entry points.
pub const low_level_flags = [_][]const u8{
    "--against",        "--ahead",         "--block-lanes",  "--block-weights", "--carveout",
    "--chunk",          "--chunks",        "--copy-max",     "--costs",         "--counts",
    "--device",         "--dump",          "--eager",        "--fixed-depth",   "--force",
    "--gold",           "--gold-file",     "--gpu-round",    "--hand-over",     "--ignore-eos",
    "--kernels",        "--lane-depth",    "--lanes",        "--level-bench",   "--logits",
    "--loops",          "--max-tokens",    "--min-match",    "--min-p",         "--no-copy",
    "--no-drafts",      "--no-stop",       "--no-tail",      "--no-trees",      "--precision",
    "--prefill",        "--prefill-chunk", "--profile",      "--repeat",        "--report",
    "--round-profile",  "--round-split",   "--row-bar",      "--seed",          "--segments",
    "--serial-encoder", "--sibling-bar",   "--siblings",     "--solo",          "--stop-bar",
    "--stop-power",     "--streams",       "--table-prices", "--temperature",   "--tokens",
    "--tokens-file",    "--top-k",         "--top-p",        "--warmup",
};

/// True when argv[1..] uses low-level engine runner flags belonging to main.zig / cuda_main.zig.
pub fn isLowLevelRunnerArgs(args: []const []const u8) bool {
    for (args) |arg| {
        const name = arg[0 .. std.mem.indexOfScalar(u8, arg, '=') orelse arg.len];
        for (low_level_flags) |flag| if (std.mem.eql(u8, name, flag)) return true;
    }
    return false;
}

/// Parses arguments following `tensorfold run`.
pub fn parseArgs(a: Allocator, args: []const []const u8) !ParseResult {
    var out: Options = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const tok = args[i];
        if (std.mem.eql(u8, tok, "--help") or std.mem.eql(u8, tok, "-h")) return .{ .ok = .{ .help = true } };
        if (std.mem.eql(u8, tok, "--serve")) {
            out.serve = true;
        } else if (std.mem.eql(u8, tok, "--check")) {
            out.check = true;
        } else if (std.mem.eql(u8, tok, "--dry-run")) {
            out.dry_run = true;
        } else if (std.mem.eql(u8, tok, "--json")) {
            out.json = true;
        } else if (std.mem.eql(u8, tok, "--require-api-key")) {
            out.require_api_key = true;
        } else if (flagValue(args, &i, tok, "--host")) |res| {
            const v = res orelse return .{ .err = "--host requires a value" };
            if (!validText(v, 253)) return .{ .err = "invalid --host: must be non-empty without whitespace or control characters" };
            out.host = v;
            out.host_explicit = true;
        } else if (flagValue(args, &i, tok, "--port")) |res| {
            const v = res orelse return .{ .err = "--port requires a value" };
            const p = std.fmt.parseInt(u16, v, 10) catch return .{ .err = try std.fmt.allocPrint(a, "invalid --port: '{s}' (expected 1..65535)", .{v}) };
            if (p == 0) return .{ .err = "invalid --port: expected 1..65535" };
            out.port = p;
            out.port_explicit = true;
        } else if (flagValue(args, &i, tok, "--context")) |res| {
            const v = res orelse return .{ .err = "--context requires a value" };
            const c = std.fmt.parseInt(u32, v, 10) catch return .{ .err = try std.fmt.allocPrint(a, "invalid --context: '{s}'", .{v}) };
            if (c == 0 or c > 4_194_304) return .{ .err = "invalid --context: expected 1..4194304" };
            out.context = c;
        } else if (flagValue(args, &i, tok, "--parallel")) |res| {
            const v = res orelse return .{ .err = "--parallel requires a value" };
            if (std.ascii.eqlIgnoreCase(v, "auto")) {
                out.parallel = .auto;
            } else {
                const n = std.fmt.parseInt(u32, v, 10) catch return .{ .err = try std.fmt.allocPrint(a, "invalid --parallel: '{s}' (expected auto or 1..256)", .{v}) };
                if (n == 0 or n > 256) return .{ .err = "invalid --parallel: expected auto or 1..256" };
                out.parallel = .{ .fixed = n };
            }
        } else if (flagValue(args, &i, tok, "--api-key")) |res| {
            const v = res orelse return .{ .err = "--api-key requires a value" };
            if (!validText(v, 256)) return .{ .err = "invalid --api-key: must be non-empty without whitespace or control characters" };
            out.api_key = v;
        } else if (std.mem.startsWith(u8, tok, "-")) {
            return .{ .err = try std.fmt.allocPrint(a, "unknown option: {s}", .{tok}) };
        } else if (out.model != null) {
            return .{ .err = try std.fmt.allocPrint(a, "unexpected extra argument: {s}", .{tok}) };
        } else out.model = tok;
    }
    return .{ .ok = out };
}

fn flagValue(args: []const []const u8, idx: *usize, tok: []const u8, name: []const u8) ??[]const u8 {
    if (std.mem.eql(u8, tok, name)) {
        if (idx.* + 1 >= args.len) return @as(?[]const u8, null);
        idx.* += 1;
        return args[idx.*];
    }
    if (std.mem.startsWith(u8, tok, name) and tok.len > name.len and tok[name.len] == '=') return tok[name.len + 1 ..];
    return null;
}

fn validText(v: []const u8, max_len: usize) bool {
    if (v.len == 0 or v.len > max_len) return false;
    for (v) |ch| if (ch < 0x21 or ch >= 0x7f) return false;
    return true;
}

/// Resolves the model, checks compatibility, local cache, manual-install dirs, and auth posture.
pub fn buildPlan(a: Allocator, io: std.Io, env: ?*const std.process.Environ.Map, opts: Options, deps: Deps) !PlanOutcome {
    const mode: Mode = if (opts.serve) .serve else .chat;
    const is_chat_launch = mode == .chat and !opts.check;
    if (is_chat_launch) {
        if (deps.is_windows orelse (builtin.os.tag == .windows)) {
            return .{ .refused = "interactive 'tensorfold run' chat cannot start a local server on Windows; pass --serve or run 'tensorfold chat --url URL'" };
        }
        if (opts.host_explicit or opts.port_explicit) {
            return .{ .refused = "--host and --port require --serve (or --check); interactive chat manages its own free port on 127.0.0.1" };
        }
        if (opts.api_key != null or opts.require_api_key) {
            return .{ .refused = "--api-key and --require-api-key require --serve (or --check); interactive chat isolates its child with a per-session key" };
        }
    }

    const env_key = hub.envValue(env, "TENSORFOLD_API_KEY") orelse "";
    const has_key = opts.api_key != null or run_check.firstKey(env_key) != null;
    if (!is_chat_launch) {
        if (!has_key and opts.require_api_key) return .{ .refused = "--require-api-key was set, but no API key was provided; pass --api-key or set TENSORFOLD_API_KEY" };
        if (!has_key and !run_check.isLoopbackHost(opts.host)) {
            return .{ .refused = try std.fmt.allocPrint(a, "refusing to bind non-loopback host '{s}' without an API key; pass --api-key or set TENSORFOLD_API_KEY, or bind 127.0.0.1", .{opts.host}) };
        }
    }
    const is_auto_port = is_chat_launch or (opts.check and !opts.port_explicit);
    const auth_posture: AuthPosture = if (is_chat_launch) .chat_session else if (has_key) .key_protected else .loopback_open;
    const endpoint = if (is_chat_launch)
        try a.dupe(u8, "http://127.0.0.1:<auto>/v1")
    else if (is_auto_port)
        try run_check.formatAutoEndpointUrl(a, opts.host)
    else
        try run_check.formatEndpointUrl(a, opts.host, opts.port);
    const mc = deps.machine orelse sys.machine.detect(a, io);
    const exe = deps.exe orelse try run_dsv41.defaultExe(a, io);

    var p: Plan = .{
        .source = .recommended,
        .title = "",
        .target = "",
        .served_name = "",
        .format = "",
        .cached = false,
        .needs_pull = false,
        .pull_specs = &.{},
        .mode = mode,
        .check = opts.check,
        .dry_run = opts.dry_run,
        .host = if (is_chat_launch) "127.0.0.1" else opts.host,
        .port = if (is_auto_port) 0 else opts.port,
        .endpoint = endpoint,
        .auth = auth_posture,
        .context = opts.context,
        .parallel = opts.parallel,
        .display_command = &.{},
        .exec_command = &.{},
    };

    var launch_target: []const u8 = "";
    var matched_alias: ?[]const u8 = null;
    if (opts.model == null) {
        const picked = try models.chooseForStart(a, io, env, deps.cache_override, deps.entries, &mc) orelse {
            return .{ .refused = "no catalog model fits this machine automatically; run 'tensorfold models' or pass a model name" };
        };
        const cached = picked.cached();
        var specs: std.ArrayList([]const u8) = .empty;
        if (!picked.model_cached) try specs.append(a, picked.model);
        if (picked.drafter) |d| if (!picked.drafter_cached) try specs.append(a, d);
        p.title = picked.entry.title;
        p.target = picked.entry.repo;
        p.served_name = servedBase(picked.entry.repo);
        p.repo = picked.entry.repo;
        p.revision = picked.entry.revision;
        p.drafter = if (picked.drafter != null) picked.entry.drafter else null;
        p.drafter_revision = if (picked.drafter != null) picked.entry.drafter_revision else null;
        p.local_model_dir = if (cached) picked.model_dir else null;
        p.local_drafter_dir = if (cached and picked.drafter != null) picked.drafter_dir else null;
        p.format = model_ref.displayFormat(picked.entry.format);
        p.fit = .fits;
        p.memory_bytes = picked.entry.residentBytes();
        p.cached = cached;
        p.pull_specs = specs.items;
        launch_target = if (cached) picked.model_dir else picked.model;
    } else {
        const resolved = switch (try model_ref.resolve(a, opts.model.?, .{ .entries = deps.entries, .machine = mc, .io = io, .env = env })) {
            .resolved => |r| r,
            .not_found => |nf| return .{ .not_found = .{ .input = nf.input, .suggestion = nf.suggestion } },
            .invalid => |inv| return .{ .invalid = inv.reason },
        };
        if (try compatibilityRefusal(a, resolved, &mc)) |why| return .{ .refused = why };
        matched_alias = resolved.matched_alias;
        p.title = resolved.title;
        p.target = resolved.target;
        p.served_name = servedBase(resolved.target);
        p.format = model_ref.displayFormat(resolved.format);
        p.fit = resolved.fit;
        if (resolved.kind == .local_dir) {
            const exists = hub.isDir(io, resolved.target);
            if (!exists and !opts.dry_run) return .{ .refused = try std.fmt.allocPrint(a, "local model directory not found: {s}", .{resolved.target}) };
            p.source = .local_dir;
            p.local_model_dir = if (exists) resolved.target else null;
            p.memory_bytes = if (exists) hub.sizeOf(a, io, resolved.target) catch null else null;
            p.cached = exists;
            launch_target = resolved.target;
        } else {
            const cache_root = try hub.cacheDir(a, env, deps.cache_override);
            var cached_model: ?[]const u8 = null;
            if (resolved.hf_dir) |hf_dir| {
                const home = hub.homeDir(env);
                const manual_dir = if (home) |h| try std.fs.path.join(a, &.{ h, "models", hf_dir }) else null;
                if (manual_dir != null and hub.isDir(io, manual_dir.?)) {
                    cached_model = manual_dir;
                } else {
                    const install_cmd = if (resolved.entry) |e| if (e.revision != null) try models.installLine(a, e) else try std.fmt.allocPrint(a, "hf download {s} --local-dir ~/models/{s}", .{ resolved.target, hf_dir }) else try std.fmt.allocPrint(a, "hf download {s} --local-dir ~/models/{s}", .{ resolved.target, hf_dir });
                    return .{ .refused = try std.fmt.allocPrint(a, "model '{s}' uses a manual recipe install (not 'tensorfold pull'); install first with: {s}", .{ resolved.title, install_cmd }) };
                }
            } else {
                cached_model = try hub.cachedSnapshotRev(a, io, cache_root, resolved.target, resolved.revision);
            }
            const cached_drafter = if (resolved.drafter) |d| try hub.cachedSnapshotRev(a, io, cache_root, d, resolved.drafter_revision) else null;
            var specs: std.ArrayList([]const u8) = .empty;
            if (cached_model == null) try specs.append(a, try formatPullSpec(a, resolved.target, resolved.revision));
            if (resolved.drafter) |d| if (cached_drafter == null) try specs.append(a, try formatPullSpec(a, d, resolved.drafter_revision));
            p.source = if (resolved.kind == .catalog_alias) .alias else .hf_repo;
            p.repo = resolved.target;
            p.revision = resolved.revision;
            p.drafter = resolved.drafter;
            p.drafter_revision = resolved.drafter_revision;
            p.local_model_dir = cached_model;
            p.local_drafter_dir = cached_drafter;
            p.memory_bytes = resolved.resident_bytes;
            p.cached = specs.items.len == 0;
            p.pull_specs = specs.items;
            launch_target = cached_model orelse try formatPullSpec(a, resolved.target, resolved.revision);
        }
    }
    p.needs_pull = p.pull_specs.len > 0;
    var launch_exe = exe;
    if (run_dsv41.isDeepSeekV41Target(a, io, p.local_model_dir, matched_alias, p.target)) {
        if (try run_dsv41.resolveForRun(a, io, env, exe, deps.dsv41_exe)) |dsv41_path| {
            launch_exe = dsv41_path;
            p.uses_dsv41 = true;
        } else if (p.source == .local_dir and !opts.dry_run) {
            return .{ .refused = try dsv41_handoff.missingBinaryMessage(a, builtin.os.tag, p.target) };
        }
    }
    const cmds = try buildCommands(a, launch_exe, mode, opts, launch_target, p.local_drafter_dir, p.repo, p.uses_dsv41, &mc);
    p.delegates_start_check = cmds.delegates_start_check;
    p.display_command = cmds.display;
    p.exec_command = cmds.exec;
    return .{ .ready = p };
}

fn compatibilityRefusal(a: Allocator, r: model_ref.Resolved, mc: *const Machine) !?[]const u8 {
    const recipe_note = if (r.recipe) |rec| try std.fmt.allocPrint(a, "; see {s}", .{rec}) else "";
    return switch (r.fit) {
        .fits, .tight, .unknown => null,
        .other_backend => try std.fmt.allocPrint(a, "model '{s}' ({s}) is not supported on backend '{s}'{s}", .{ r.title, r.target, @tagName(mc.backend), recipe_note }),
        .pair => try std.fmt.allocPrint(a, "model '{s}' ({s}) requires {d} machines (cluster mode){s}", .{ r.title, r.target, r.machines, recipe_note }),
        .untested => try std.fmt.allocPrint(a, "model '{s}' ({s}) is untested on '{s}' (requires Apple M5 or newer){s}", .{ r.title, r.target, mc.chip(), recipe_note }),
        .too_big => blk: {
            var nbuf: [32]u8 = undefined;
            var lbuf: [32]u8 = undefined;
            break :blk try std.fmt.allocPrint(a, "model '{s}' ({s}) needs {s}, exceeding this machine's {s} GPU limit{s}", .{ r.title, r.target, run_dsv41.formatMemory(&nbuf, r.need_bytes), run_dsv41.formatMemory(&lbuf, mc.gpu_limit), recipe_note });
        },
        .raise_limit => blk: {
            var nbuf: [32]u8 = undefined;
            var lbuf: [32]u8 = undefined;
            break :blk try std.fmt.allocPrint(a, "model '{s}' ({s}) needs {s}, above current {s} GPU limit (raise macOS wired limit){s}", .{ r.title, r.target, run_dsv41.formatMemory(&nbuf, r.need_bytes), run_dsv41.formatMemory(&lbuf, mc.gpu_limit), recipe_note });
        },
    };
}

/// Writes the concise 3-line human status summary showing model, format, memory, endpoint, and auth.
pub fn writeSummary(w: *std.Io.Writer, plan: Plan) !void {
    var mem_buf: [32]u8 = undefined;
    const mem = run_dsv41.formatMemory(&mem_buf, plan.memory_bytes);
    const auth_note = switch (plan.auth) {
        .loopback_open => "no API key needed locally",
        .key_protected => "API key required",
        .chat_session => "ephemeral chat session key on 127.0.0.1",
    };
    const mode_text = if (plan.check) "check" else @tagName(plan.mode);
    const action_tail = if (plan.check) "check and stop" else @tagName(plan.mode);
    try w.print("Model:    {s} ({s}) | Format: {s} | Memory: {s}\n", .{ plan.title, plan.target, plan.format, mem });
    try w.print("Endpoint: {s} | Mode: {s} | Auth: {s} ({s})\n", .{ plan.endpoint, mode_text, plan.auth.label(), auth_note });
    if (plan.dry_run) {
        if (plan.needs_pull and plan.pull_specs.len > 0) {
            try w.print("Action:   dry-run (would auto-pull {s} -> {s})\n", .{ plan.pull_specs[0], action_tail });
        } else try w.print("Action:   dry-run (cached locally -> {s})\n", .{action_tail});
    } else if (plan.needs_pull and plan.pull_specs.len > 0) {
        try w.print("Action:   auto-pull {s} -> {s}\n", .{ plan.pull_specs[0], action_tail });
    } else try w.print("Action:   cached locally -> {s}\n", .{action_tail});
}

/// Writes a machine-readable JSON representation of the run plan with secrets redacted.
pub fn writeJson(a: Allocator, w: *std.Io.Writer, plan: Plan) !void {
    const par: ?[]const u8 = switch (plan.parallel) {
        .default => null,
        .auto => "auto",
        .fixed => |n| try std.fmt.allocPrint(a, "{d}", .{n}),
    };
    try std.json.Stringify.value(.{
        .title = plan.title,
        .model = plan.target,
        .source_kind = @tagName(plan.source),
        .repo = plan.repo,
        .revision = plan.revision,
        .drafter = plan.drafter,
        .format = plan.format,
        .fit = @tagName(plan.fit),
        .memory_bytes = plan.memory_bytes,
        .cached = plan.cached,
        .needs_pull = plan.needs_pull,
        .pull_specs = plan.pull_specs,
        .mode = if (plan.check) "check" else @tagName(plan.mode),
        .check = plan.check,
        .dry_run = plan.dry_run,
        .endpoint = plan.endpoint,
        .host = plan.host,
        .port = plan.port,
        .auth = plan.auth.label(),
        .context = plan.context,
        .parallel = par,
        .dsv41_handoff = plan.uses_dsv41,
        .command = plan.display_command,
    }, .{}, w);
    try w.writeByte('\n');
}

/// Entry point used by `cli.zig` and tests: parses args, builds plan, pulls if missing, and launches.
pub fn runWithDeps(a: Allocator, io: std.Io, out: *std.Io.Writer, err_out: *std.Io.Writer, env: ?*const std.process.Environ.Map, args: []const []const u8, deps: Deps) !u8 {
    const opts = switch (try parseArgs(a, args)) {
        .ok => |o| o,
        .err => |msg| {
            try err_out.print("tensorfold run: {s}\n", .{msg});
            return 2;
        },
    };
    if (opts.help) {
        try out.writeAll(usage);
        return 0;
    }
    var run_opts = opts;
    if (run_opts.model == null and !run_opts.dry_run and !run_opts.json and !run_opts.check) {
        if (deps.picker_fn) |pf| {
            run_opts.model = (try pf(deps.picker_ctx, a, io, out, env)) orelse return 0;
        } else if (interactive_picker.isInteractiveTty(io)) {
            const mc = deps.machine orelse sys.machine.detect(a, io);
            run_opts.model = (try interactive_picker.pickForLiveTty(a, io, out, &mc, hub.cachedRepos(a, io, env) catch &.{})) orelse return 0;
        }
    }
    const plan = switch (try buildPlan(a, io, env, run_opts, deps)) {
        .ready => |p| p,
        .not_found => |nf| {
            if (nf.suggestion) |s| try err_out.print("tensorfold run: unknown model '{s}'; did you mean '{s}'?\n", .{ nf.input, s }) else try err_out.print("tensorfold run: unknown model '{s}'; run 'tensorfold models' to see available checkpoints\n", .{nf.input});
            return 2;
        },
        .invalid => |why| {
            try err_out.print("tensorfold run: {s}\n", .{why});
            return 2;
        },
        .refused => |why| {
            try err_out.print("tensorfold run: {s}\n", .{why});
            if (!run_opts.json) {
                const mc = deps.machine orelse sys.machine.detect(a, io);
                _ = try cli_hints.writeForMessage(a, err_out, why, cli_hints.contextFromMachine(&mc, run_opts.model orelse "", run_opts.context orelse 0));
            }
            return 2;
        },
    };
    if (run_opts.json) try writeJson(a, out, plan) else try writeSummary(out, plan);
    if (run_opts.dry_run) return 0;
    if (plan.needs_pull) {
        for (plan.pull_specs) |spec| {
            const code = if (deps.pull_fn) |pf| try pf(deps.pull_ctx, a, io, out, err_out, env, deps.cache_override, spec) else try pull.run(a, io, out, err_out, env, deps.cache_override, spec);
            if (code != 0) return code;
        }
    }
    var final_cmd = plan.exec_command;
    if (plan.needs_pull and plan.repo != null and !plan.delegates_start_check) {
        const cache_root = try hub.cacheDir(a, env, deps.cache_override);
        const dir = try hub.cachedSnapshotRev(a, io, cache_root, plan.repo.?, plan.revision);
        const d_dir = if (plan.drafter) |d| try hub.cachedSnapshotRev(a, io, cache_root, d, plan.drafter_revision) else null;
        if (dir) |resolved_dir| {
            const mc = deps.machine orelse sys.machine.detect(a, io);
            const base_exe = deps.exe orelse try run_dsv41.defaultExe(a, io);
            const prev_exe = if (plan.exec_command.len > 0) plan.exec_command[0] else null;
            const post = try run_dsv41.resolvePostPull(a, io, env, base_exe, deps.dsv41_exe, resolved_dir, plan.target, plan.uses_dsv41, prev_exe);
            final_cmd = (try buildCommands(a, post.exe, plan.mode, run_opts, resolved_dir, d_dir, plan.repo, post.uses_dsv41, &mc)).exec;
        }
    }
    const uses_dsv41_exec = plan.uses_dsv41 or (final_cmd.len > 0 and std.mem.endsWith(u8, final_cmd[0], dsv41_handoff.binary_name));
    if (plan.check and !plan.delegates_start_check) {
        if (deps.check_fn) |cf| return cf(deps.check_ctx, final_cmd, plan);
        const env_key = hub.envValue(env, "TENSORFOLD_API_KEY") orelse "";
        const bearer = opts.api_key orelse run_check.firstKey(env_key);
        var bridged: ?dsv41_handoff.HandoffEnv = if (uses_dsv41_exec) try dsv41_handoff.buildHandoffEnv(a, env, false) else null;
        defer if (bridged) |*b| b.deinit();
        return run_check.runCheckChild(a, io, out, err_out, if (bridged) |*b| &b.environ_map else env, final_cmd, plan.host, plan.port, plan.served_name, bearer, deps.check_timeout_ms);
    }
    return if (deps.exec_fn) |ef| ef(deps.exec_ctx, final_cmd) else run_dsv41.spawnChild(a, io, env, final_cmd, uses_dsv41_exec);
}

/// Production entry point invoked from `zig/src/cli/cli.zig`.
pub fn run(a: Allocator, io: std.Io, out: *std.Io.Writer, err_out: *std.Io.Writer, env: ?*const std.process.Environ.Map, args: []const []const u8) !u8 {
    return runWithDeps(a, io, out, err_out, env, args, .{});
}

const BuiltCommands = struct { display: []const []const u8, exec: []const []const u8, delegates_start_check: bool = false };

fn buildCommands(a: Allocator, exe: []const u8, mode: Mode, opts: Options, target: []const u8, drafter_dir: ?[]const u8, repo: ?[]const u8, uses_dsv41: bool, mc: *const Machine) !BuiltCommands {
    if (opts.check and opts.model == null and !opts.serve and !opts.host_explicit and !opts.port_explicit and opts.context == null and opts.parallel == .default and opts.api_key == null and !opts.require_api_key) {
        const argv = try a.dupe([]const u8, &.{ exe, "start", "--check" });
        return .{ .display = argv, .exec = argv, .delegates_start_check = true };
    }
    var disp: std.ArrayList([]const u8) = .empty;
    var exec: std.ArrayList([]const u8) = .empty;
    const is_serve_child = mode == .serve or opts.check;
    if (!is_serve_child) {
        try appendBoth(a, &disp, &exec, &.{ exe, "chat", target });
        var extra: std.ArrayList([]const u8) = .empty;
        if (repo) |r| if (servedBase(r).len > 0) try extra.appendSlice(a, &.{ "--name", servedBase(r) });
        if (drafter_dir) |d| try extra.appendSlice(a, &.{ "--drafter", d });
        if (opts.context) |ctx| try extra.appendSlice(a, &.{ "--context", try std.fmt.allocPrint(a, "{d}", .{ctx}) });
        switch (opts.parallel) {
            .default => {},
            .auto => try extra.appendSlice(a, &.{ "--parallel", "auto" }),
            .fixed => |n| try extra.appendSlice(a, &.{ "--parallel", try std.fmt.allocPrint(a, "{d}", .{n}) }),
        }
        if (uses_dsv41) try run_dsv41.appendAutoFitFlags(a, &extra, mc, opts.context != null, opts.parallel != .default);
        if (extra.items.len > 0) {
            try appendBoth(a, &disp, &exec, &.{"--"});
            try appendBoth(a, &disp, &exec, extra.items);
        }
        return .{ .display = disp.items, .exec = exec.items };
    }
    const bind_port: u16 = if (opts.check and !opts.port_explicit) 0 else opts.port;
    try appendBoth(a, &disp, &exec, &.{ exe, "serve", target, "--host", opts.host, "--port", try std.fmt.allocPrint(a, "{d}", .{bind_port}) });
    const serve_name = if (repo) |r| servedBase(r) else if (opts.check) servedBase(target) else "";
    if (serve_name.len > 0) try appendBoth(a, &disp, &exec, &.{ "--name", serve_name });
    if (drafter_dir) |d| try appendBoth(a, &disp, &exec, &.{ "--drafter", d });
    if (opts.context) |ctx| try appendBoth(a, &disp, &exec, &.{ "--context", try std.fmt.allocPrint(a, "{d}", .{ctx}) });
    switch (opts.parallel) {
        .default => {},
        .auto => try appendBoth(a, &disp, &exec, &.{ "--parallel", "auto" }),
        .fixed => |n| try appendBoth(a, &disp, &exec, &.{ "--parallel", try std.fmt.allocPrint(a, "{d}", .{n}) }),
    }
    if (uses_dsv41) {
        var fit_flags: std.ArrayList([]const u8) = .empty;
        try run_dsv41.appendAutoFitFlags(a, &fit_flags, mc, opts.context != null, opts.parallel != .default);
        try appendBoth(a, &disp, &exec, fit_flags.items);
    }
    if (opts.require_api_key) try appendBoth(a, &disp, &exec, &.{"--require-api-key"});
    if (opts.api_key) |key| {
        try disp.appendSlice(a, &.{ "--api-key", "<redacted>" });
        try exec.appendSlice(a, &.{ "--api-key", key });
    }
    return .{ .display = disp.items, .exec = exec.items };
}

fn appendBoth(a: Allocator, disp: *std.ArrayList([]const u8), exec: *std.ArrayList([]const u8), items: []const []const u8) !void {
    try disp.appendSlice(a, items);
    try exec.appendSlice(a, items);
}

fn servedBase(target: []const u8) []const u8 {
    const base = std.fs.path.basename(target);
    return if (base.len > 0) base else target;
}

fn formatPullSpec(a: Allocator, repo: []const u8, rev: ?[]const u8) ![]const u8 {
    return if (rev) |r| std.fmt.allocPrint(a, "{s}@{s}", .{ repo, r }) else repo;
}
