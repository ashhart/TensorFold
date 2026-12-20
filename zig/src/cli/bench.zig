//! `tensorfold bench`: 1-command reproducible serving benchmark and SHA-256 exactness witness CLI.

const std = @import("std");
const cli_build_options = @import("cli_build_options");
pub const args_mod = @import("bench_args.zig");
pub const types = @import("bench_types.zig");
pub const client = @import("bench_client.zig");
pub const suites = @import("bench_suites.zig");
pub const render = @import("bench_render.zig");
const Allocator = std.mem.Allocator;

pub const usage = args_mod.usage;
pub const Options = args_mod.Options;
pub const SuiteKind = args_mod.SuiteKind;
pub const parseArgs = args_mod.parseArgs;

const max_key_file_bytes: usize = 4096;

fn currentVersion() []const u8 {
    return cli_build_options.version;
}

fn readKeyFile(a: Allocator, io: std.Io, path: []const u8) ![]const u8 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(max_key_file_bytes));
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0 or args_mod.hasControlChar(trimmed)) return error.InvalidApiKey;
    return trimmed;
}

fn resolveEnvKey(env: *const std.process.Environ.Map) ?[]const u8 {
    const raw = env.get("TENSORFOLD_API_KEY") orelse return null;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t\r\n");
        if (trimmed.len > 0) return trimmed;
    }
    return null;
}

fn writeFileClean(io: std.Io, path: []const u8, bytes: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    if (std.fs.path.dirname(path)) |dir| {
        if (dir.len > 0) try cwd.createDirPath(io, dir);
    }
    try cwd.writeFile(io, .{ .sub_path = path, .data = bytes });
}

/// Runs `tensorfold bench` against caller-supplied transports (used by live CLI and host tests).
pub fn runWithTransports(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err_w: *std.Io.Writer,
    opts: Options,
    primary: client.Transport,
    compare_opt: ?client.Transport,
) !u8 {
    return runWithSecrets(a, io, out, err_w, opts, primary, compare_opt, &.{});
}

pub fn runWithSecrets(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err_w: *std.Io.Writer,
    opts: Options,
    primary: client.Transport,
    compare_opt: ?client.Transport,
    secrets: []const []const u8,
) !u8 {
    const created_s = std.Io.Clock.real.now(io).toSeconds();
    var target = primary.probe(a);
    const resolved_model = opts.model orelse target.model;
    if (resolved_model.len == 0) {
        try err_w.writeAll("tensorfold bench: could not detect served model from /health or /v1/models; pass --model MODEL\n");
        return 1;
    }
    target.model = resolved_model;

    var rand_bytes: [8]u8 = undefined;
    io.random(&rand_bytes);
    const run_nonce = try a.dupe(u8, &std.fmt.bytesToHex(rand_bytes, .lower));
    const run_id = try std.fmt.allocPrint(a, "bench-{d}-{s}", .{ created_s, run_nonce[0..8] });
    const command = try args_mod.formatReproducibleCommandWithSecrets(a, opts, resolved_model, secrets);

    var errors: u32 = 0;
    var notes: std.ArrayList([]const u8) = .empty;
    try notes.append(a, try std.fmt.allocPrint(a, "reproduce: {s}", .{command}));

    const prefill = if (opts.suite.runsPrefill())
        try suites.runPrefill(a, opts, resolved_model, primary, run_nonce, &errors)
    else
        &.{};
    const decode = if (opts.suite.runsDecode())
        try suites.runDecode(a, opts, resolved_model, primary, run_nonce, &errors)
    else
        null;
    const conc = if (opts.suite.runsConcurrency())
        try suites.runConcurrency(a, io, opts, resolved_model, primary, &errors)
    else
        &.{};
    const cache = if (opts.suite.runsCache())
        try suites.runCache(a, opts, resolved_model, primary, run_nonce, &errors, &notes)
    else
        null;
    const exactness = if (opts.suite.runsExactness())
        try suites.runExactness(a, opts, resolved_model, primary, compare_opt, &errors, &notes)
    else
        null;

    // Refresh peak memory from `/health` after the benchmark finishes.
    const post_probe = primary.probe(a);
    if (post_probe.peak_memory_bytes) |peak| target.peak_memory_bytes = peak;
    if (post_probe.active_memory_bytes) |act| target.active_memory_bytes = act;

    var is_exact: ?bool = null;
    if (exactness) |ex| is_exact = ex.exact;
    if (cache) |c| if (c.ok and !c.token_parity) {
        is_exact = false;
        try notes.append(a, "prefix-cache warm turn diverged from cold turn token_sha256");
    };
    const token_sha: []const u8 = if (exactness) |ex|
        ex.token_sha256
    else if (decode) |d|
        d.token_sha256
    else if (prefill.len > 0)
        prefill[0].token_sha256
    else if (cache) |c|
        c.cold_token_sha256
    else
        "";

    const finished_s = std.Io.Clock.real.now(io).toSeconds();
    const pass = errors == 0 and (is_exact orelse true);
    const report = try @import("bench_redact.zig").scrub(types.BenchReport, a, .{
        .run_id = run_id,
        .tensorfold_version = currentVersion(),
        .suite = opts.suite,
        .suite_sha256 = types.computeSuiteSha256(opts),
        .seed = opts.seed,
        .max_tokens = opts.max_tokens,
        .timeout_s = opts.timeout_s,
        .command = command,
        .created_at_s = created_s,
        .finished_at_s = finished_s,
        .target = target,
        .compare_url = opts.compare_url,
        .prefill = prefill,
        .decode = decode,
        .concurrency = conc,
        .cache = cache,
        .exactness = exactness,
        .errors = errors,
        .token_sha256 = token_sha,
        .exact = is_exact,
        .verdict = if (pass) "PASS" else "FAIL",
        .notes = try notes.toOwnedSlice(a),
    }, secrets);

    const json_bytes = try render.encodeJsonAlloc(a, report);
    if (opts.out_path) |path| {
        const with_nl = try std.fmt.allocPrint(a, "{s}\n", .{json_bytes});
        writeFileClean(io, path, with_nl) catch |e| {
            try err_w.print("tensorfold bench: cannot write JSON receipt '<local-path>': {s}\n", .{@errorName(e)});
            return 1;
        };
    }
    if (opts.markdown_path) |path| {
        var md: std.Io.Writer.Allocating = .init(a);
        try render.renderMarkdown(&md.writer, report);
        writeFileClean(io, path, md.written()) catch |e| {
            try err_w.print("tensorfold bench: cannot write Markdown report '<local-path>': {s}\n", .{@errorName(e)});
            return 1;
        };
    }
    if (opts.json) {
        try out.print("{s}\n", .{json_bytes});
    } else {
        try render.renderTerminal(out, report);
    }
    return if (pass) 0 else 1;
}

/// CLI entrypoint for `tensorfold bench`.
pub fn run(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err_w: *std.Io.Writer,
    env: *const std.process.Environ.Map,
    args: []const []const u8,
) !u8 {
    const opts = parseArgs(a, args) orelse {
        try err_w.writeAll(usage);
        return 2;
    };
    if (opts.action == .help) {
        try out.writeAll(usage);
        return 0;
    }
    var secrets: std.ArrayList([]const u8) = .empty;
    const primary_key: ?[]const u8 = if (opts.api_key_file) |p| blk: {
        const k = readKeyFile(a, io, p) catch {
            try err_w.writeAll("tensorfold bench: could not read valid API key from --api-key-file\n");
            return 1;
        };
        try secrets.append(a, k);
        break :blk k;
    } else blk: {
        const k = resolveEnvKey(env);
        if (k) |val| try secrets.append(a, val);
        break :blk k;
    };
    const compare_key: ?[]const u8 = if (opts.compare_api_key_file) |p| blk: {
        const k = readKeyFile(a, io, p) catch {
            try err_w.writeAll("tensorfold bench: could not read valid API key from --compare-api-key-file\n");
            return 1;
        };
        try secrets.append(a, k);
        break :blk k;
    } else null;

    var primary_http: client.HttpTransport = .{
        .io = io,
        .base_url = opts.url,
        .api_key = primary_key,
        .timeout_s = opts.timeout_s,
        .secrets = secrets.items,
    };
    var compare_http: client.HttpTransport = .{
        .io = io,
        .base_url = opts.compare_url orelse opts.url,
        .api_key = compare_key,
        .timeout_s = opts.timeout_s,
        .secrets = secrets.items,
    };
    const cmp_opt: ?client.Transport = if (opts.compare_url != null) compare_http.transport() else null;
    return runWithSecrets(a, io, out, err_w, opts, primary_http.transport(), cmp_opt, secrets.items);
}
