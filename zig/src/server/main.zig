//! `tensorfold-native`: `capabilities --json` for the Python switch, and `serve MODEL [flags]` with no Python.
const std = @import("std");
const json = @import("json");
const cli = @import("cli.zig");
const cli_config = @import("cli_config.zig");
const log = @import("log.zig");
const hub = @import("hub.zig");
const drafter = @import("drafter.zig");
const engines = @import("engines.zig");
const serve = @import("serve.zig");
const serve_listener = @import("serve_listener.zig");
const hf_text = @import("hf_text.zig");
const witness = @import("witness.zig");
const confidential = @import("confidential.zig");
const startup = @import("startup.zig");
const slide_cli = @import("slide_cli.zig");
const slide_key = @import("slide_key.zig");
const api = @import("engine_api");
const recall_open = @import("recall_open.zig");
const benchmark = @import("benchmark.zig");
const checkpoint_cli = @import("checkpoint_cli");
const server_start = @import("start_cli.zig");
const pdf_worker = @import("pdf_worker.zig");
const web_cli = @import("web_cli.zig");
const chat_cli = @import("chat_cli.zig");
const launch_cli = @import("launch_cli.zig");
const device_cli = @import("device_cli.zig");
const mcp = @import("mcp.zig");
const fit_forget = @import("fit_forget.zig");

const usage_line = "usage: tensorfold serve [-h] [--config FILE.toml] [--early-health] [--host HOST] [--port PORT] [--unix-socket PATH] [--listen-fd N] [--name NAME] [--chat-template FILE]" ++
    " [--alias ALIAS] [--allowed-host NAME] [--allowed-origin ORIGIN] [--cors-origin ORIGIN] [--stall-seconds N] [--stall-exit] [--api-key API_KEY] [--api-key-file API_KEY_FILE] [--require-api-key] [--metrics-open] [--dashboard] [--log-json] [--trace-boot]" ++
    " [--max-inflight N] [--max-inflight-per-key N] [--requests-per-second N] [--request-burst N] [--auto-fit]" ++
    " [--max-connections N] [--max-connections-per-address N] [--trusted-proxy ADDRESS]" ++
    " [--vision] [--vision-urls] [--vision-pdf] [--vision-max-images N] [--vision-max-videos N] [--vision-image-tokens N] [--vision-image-share {request,fixed}] [--vision-video-tokens N] [--vision-image-cache-mib N] [--vision-max-side PX] [--vision-max-pixels PX] [--vision-max-image-bytes BYTES]" ++
    " [--context CONTEXT] [--profile stable] [--speed-up SETTINGS] [--prompt-cache-gib PROMPT_CACHE_GIB] [--prompt-cache-disk DIR]" ++
    " [--workspace DIR --workspace-state DIR]" ++
    " [--prompt-cache-over-cap] [--cache-salt-per-key] [--enable-mongrel-kv-dir DIR] [--mongrel-kv-hmac-key-file FILE] [--mongrel-kv-base-fingerprint FILE] [--mongrel-kv-system-prompt-sha256 HEX] [--mongrel-kv-require-base-fingerprint] [--mongrel-kv-require-system-prompt-sha256] [--mongrel-kv-allow-inline] [--mongrel-kv-immutable-page-cache] [--learn] [--learn-dir LEARN_DIR] [--learn-gib LEARN_GIB] [--learn-reclaim-others]" ++
    " [--learn-conversations] [--handover] [--learn-daily-gib LEARN_DAILY_GIB] [--spill-max-age DAYS] [--recall] [--recall-dir RECALL_DIR]" ++
    " [--recall-gib RECALL_GIB] [--recall-read-only] [--max-tokens MAX_TOKENS]" ++
    " [--temperature TEMPERATURE] [--top-p TOP_P] [--top-k TOP_K] [--min-p MIN_P] [--prompt-seed]" ++
    " [--thinking | --no-thinking] [--reasoning-effort {low,medium,high,xhigh}]" ++
    " [--thinking-budget THINKING_BUDGET] [--thinking-reserve THINKING_RESERVE] [--loop-guard] [--loop-guard-stop] [--tool-think-close] [--no-drafts]" ++
    " [--drafter DRAFTER]" ++
    " [--glp FILE] [--glp-alpha ALPHA]" ++
    " [--drafter-bits {0,4}] [--record RECORD] [--record-lens FILE] [--keep-warm SECONDS] [--idle-unload SECONDS] [--allow-switch NAME_OR_DIR]" ++
    " [--silence-floor-dbfs DBFS] [--silence-seconds SECONDS]" ++
    " [--silence-onset-s SECONDS] [--silence-onset-voiced-s SECONDS]" ++
    " [--silence-mid-s SECONDS] [--silence-mid-min-voiced-s SECONDS] [--silence-redraws N]" ++
    " [--silence-redraw-budget-s SECONDS] [--silence-redraw-controls LIST]" ++
    " [--short-reply-ratio R] [--short-reply-chars-per-s CPS]" ++
    " [--register-redraw-st ST] [--register-redraw-high PERCENT] [--register-high-hz HZ]" ++
    " [--compact-at COMPACT_AT] [--compact-keep COMPACT_KEEP]" ++
    " [--compact-memory COMPACT_MEMORY] [--precog-dir DIR] [--slide] [--slide-graph SLIDE_GRAPH] [--slide-drift-gate] [--slide-forget] [--parallel PARALLEL]" ++
    " [--cortheon] [--execution-witness] [--usage-spec] [--myelin] [--myelin-cache-dir DIR] [--myelin-no-cache] [--myelin-day0] [--allow-myelin-install]" ++
    " [--no-pull] [--no-update-check] [--oom-score-adj N] [--backend {auto,mlx,cuda}] [--device DEVICE]" ++
    " [--segments SEGMENTS] model\n";
const not_lanes = "--recall drafts from a record in the lane engine's rounds, " ++
    "which this model's engine does not run: serve it without --recall, --recall-dir, " ++
    "--recall-gib or --recall-read-only";

/// The flags past the common ones this binary's backend serves; cli.zig reads them from the root.
pub const serves = engines.serves;
pub const myelin_contributions = if (@import("myelin_build_options").has_hive_v1) @import("tf_myelin_hive_v1") else void;

pub const std_options = engines.std_options;
pub const mem_governor_budget: u64 = if (@hasDecl(@import("build_options"), "mem_governor_budget")) @import("build_options").mem_governor_budget else 0;

/// Read by the Metal wrapper at compile time: Metal 4 only in a binary whose engines use it.
pub const tf_metal4 = engines.metal4;

pub fn main(init: std.process.Init) !u8 {
    const entry = std.Io.Clock.awake.now(init.io).toNanoseconds();
    var server_gpa: @import("server_gpa.zig").ServerGpa = .{};
    server_gpa.init(init.gpa);
    defer server_gpa.deinit();
    const gpa = server_gpa.allocator();
    const io = init.io;
    const a = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(a);
    if (comptime @import("builtin").os.tag != .windows) if (argv.len == 2 and std.mem.eql(u8, argv[1], pdf_worker.arg)) pdf_worker.serve();
    // These commands must work without a model, driver, GPU or checkout.
    if (argv.len == 2 and std.mem.eql(u8, argv[1], "--version")) {
        try std.Io.File.stdout().writeStreamingAll(io, "tensorfold-native " ++ @import("build_options").version ++ "\n");
        return 0;
    }
    // help and a bare run lead with what this machine runs: the saved profile, or a quick scan with no driver
    if (argv.len == 2 and (std.mem.eql(u8, argv[1], "--help") or std.mem.eql(u8, argv[1], "-h") or std.mem.eql(u8, argv[1], "help"))) {
        try std.Io.File.stdout().writeStreamingAll(io, device_cli.summary(init));
        try std.Io.File.stdout().writeStreamingAll(io, "usage: tensorfold-native --version | capabilities --json | device [--json] [--rescan] | models [--json] | info MODEL | pull REPO[@REVISION] | rm REPO[@REVISION] | delta diff|apply [flags] | tfq3 MODEL [flags] | log [list|show ID|follow] [PATH] | image <build|inspect|verify> [flags] | verify --model MODEL [flags] | bench [--url URL] [flags] | slide rollback FOLDER | slide {pin|unpin} ID [flags] | web [ARGS...] | launch <agent> [args...] | slide audit [flags] | serve MODEL [flags] | serve --router [flags] | fit MODEL [--json] | benchmark MODEL [flags] | chat [MODEL] [flags] | settings hive <status|contribute|fetch|sync|off> | mcp\n" ++ usage_line ++ @import("vision_limits_cli.zig").help_text);
        return 0;
    }
    if (argv.len >= 2 and std.mem.eql(u8, argv[1], "device")) return device_cli.main(init, argv[2..]);
    if (argv.len >= 2 and std.mem.eql(u8, argv[1], "web")) {
        const options = @import("build_options");
        return web_cli.main(init, argv[2..], .{ .version = options.version, .is_release = options.is_release });
    }
    if (argv.len >= 2 and std.mem.eql(u8, argv[1], "launch")) {
        var launch_out: [1024]u8 = undefined;
        var launch_writer = std.Io.File.stdout().writerStreaming(io, &launch_out);
        defer launch_writer.interface.flush() catch {};
        return launch_cli.command(&.{ .a = a, .io = io, .environ = init.environ_map, .out = &launch_writer.interface }, argv[2..]);
    }
    if (argv.len >= 3 and std.mem.eql(u8, argv[1], "serve") and @import("router/args.zig").wanted(@ptrCast(argv[2..]))) {
        // the router runs its children under POSIX signals and process groups; Windows refuses it by name
        if (comptime @import("builtin").os.tag == .windows) {
            std.debug.print("tensorfold serve --router is not supported on Windows yet: run tensorfold serve MODEL for each model\n", .{});
            return 2;
        } else return @import("router/router.zig").main(init, @ptrCast(argv[2..]), .{ .repos = RouterCheckpoints.repos, .memory = RouterCheckpoints.memory }, @import("build_options").version);
    }
    if (argv.len >= 3 and std.mem.eql(u8, argv[1], "serve")) {
        for (argv[2..]) |arg| if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try std.Io.File.stdout().writeStreamingAll(io, usage_line ++ @import("vision_limits_cli.zig").help_text);
            return 0;
        };
    }
    // bare invocation on a live TTY opens the hardware-ranked model picker; non-TTY keeps usage and exit 2
    if (argv.len == 1 and checkpoint_cli.interactive_picker.isInteractiveTty(io)) return checkpoint_cli.runZeroArgInteractive(init);
    // the checkpoint commands need no model, GPU or driver either
    if (argv.len >= 2 and std.mem.eql(u8, argv[1], "start")) return server_start.main(init, argv[2..]);
    if (argv.len >= 2 and checkpoint_cli.wants(@ptrCast(argv[1..]))) return checkpoint_cli.main(init, argv[1..]);
    if (argv.len >= 2 and std.mem.eql(u8, argv[1], "mcp")) {
        log.init(io, true); // stdout carries protocol messages only, so no [tensorfold] line may reach it
        return mcp.main(init, argv[2..], @import("build_options").version, &engines.capabilities);
    }
    if (argv.len >= 2 and std.mem.eql(u8, argv[1], "slide")) return slide_cli.main(init, argv[2..]);
    log.init(io, false);
    if (argv.len == 3 and std.mem.eql(u8, argv[1], "capabilities") and std.mem.eql(u8, argv[2], "--json")) {
        if (try engines.environment(a, .{})) |why| return fail(why);
        var out: std.Io.Writer.Allocating = .init(a);
        var caps = engines.capabilities(a);
        caps.optional_libraries = try @import("core").picture.runtime.probe(a, io);
        caps.p2p = engines.p2p(a);
        try cli.capabilities(&out.writer, caps);
        try std.Io.File.stdout().writeStreamingAll(io, out.written());
        return 0;
    }
    if (argv.len >= 2 and std.mem.eql(u8, argv[1], "benchmark")) {
        // the benchmark runs its serve child under POSIX signals and waits; Windows refuses it by name
        if (comptime @import("builtin").os.tag == .windows) {
            std.debug.print("tensorfold benchmark is not supported on Windows yet: run tensorfold serve and a client against it\n", .{});
            return 2;
        } else return benchmark.main(init, argv[2..], engines.capabilities(a));
    }
    // a chat with a running server works on every platform; chat_cli.zig refuses its own serve child on Windows
    if (argv.len >= 2 and std.mem.eql(u8, argv[1], "chat")) return chat_cli.main(init, argv[2..]);
    if (argv.len < 2 or !std.mem.eql(u8, argv[1], "serve")) {
        std.debug.print("{s}usage: tensorfold-native capabilities --json | device [--json] [--rescan] | models [--json] | info MODEL | pull REPO[@REVISION] | rm REPO[@REVISION] | delta diff|apply [flags] | tfq3 MODEL [flags] | log [list|show ID|follow] [PATH] | image <build|inspect|verify> [flags] | verify --model MODEL [flags] | bench [--url URL] [flags] | slide rollback FOLDER | slide {{pin|unpin}} ID [flags] | launch <agent> [args...] | slide audit [flags] | serve MODEL [flags] | serve --router [flags] | fit MODEL [--json] | benchmark MODEL [flags] | chat [MODEL] [flags] | settings hive <status|contribute|fetch|sync|off> | mcp\n", .{if (argv.len < 2) device_cli.summary(init) else ""});
        return 2;
    }
    const started = std.Io.Clock.awake.now(io).toNanoseconds();
    var u: cli.Usage = .{};
    const expanded = cli_config.expand(a, argv[2..], &u) catch |e| switch (e) {
        error.Usage => {
            std.debug.print("{s}tensorfold serve: error: {s}\n", .{ usage_line, u.message });
            return 2;
        },
        else => |x| return x,
    };
    var args = cli.parse(a, expanded.argv, &u) catch |e| switch (e) {
        error.Usage => {
            std.debug.print("{s}tensorfold serve: error: {s}\n", .{ usage_line, u.message });
            if (try cli_config.note(a, expanded)) |n| std.debug.print("tensorfold serve: {s}\n", .{n});
            return 2;
        },
        else => |x| return x,
    };
    if (expanded.path) |path| log.line("config: {s} ({d} options)", .{ path, expanded.options });
    // before the settings check reads them
    if (try confidential.enforce(a, args, init.environ_map)) |why| return fail(why);
    if (try engines.environment(a, args)) |why| return fail(why);
    if (comptime myelin_contributions != void) myelin_contributions.start(init, args.confidential);
    defer if (comptime myelin_contributions != void) myelin_contributions.stop();
    // TENSORFOLD_PARALLEL names the default lanes once the environment check passed; the flag wins.
    if (try @import("sys").environment.parallel(if (args.parallel_named) args.parallel else null, @import("sys").environment.Process.get(.{}, "TENSORFOLD_PARALLEL"))) |text| args.parallel = text;
    const boot_trace = @import("boot_trace.zig");
    boot_trace.start(io, entry, args.trace_boot, try @import("sys").environment.read(u32, "TF_BOOT_TRACE", 0));
    defer boot_trace.stop();
    const probing = @import("profile").boot_profile.span(.model_probe);
    const receipt = @import("core").startup_receipt;
    receipt.enable(io, entry, try @import("sys").environment.read(bool, "TF_STARTUP_RECEIPT", false));
    defer receipt.disable();
    const discovery = receipt.span(.discovery);
    if (try slide_key.slideKeyless(a, args, init.environ_map.get("TENSORFOLD_API_KEY") orelse "")) |why| {
        std.debug.print("tensorfold: {s}\n", .{why});
        return 2;
    }
    if (@import("listen_fd.zig").keyRefusal(args, init.environ_map.get("TENSORFOLD_API_KEY") orelse "")) |why| {
        std.debug.print("tensorfold: {s}\n", .{why});
        return 2;
    }
    const env_keys = init.environ_map.get("TENSORFOLD_API_KEY") orelse "";
    const early_auth = @import("auth.zig").loopback_policy.evaluateInputs(args.host, args.port, args.api_key, env_keys, args.api_key_file, args.require_api_key, args.listen_fd != null or args.unix_socket != null);
    if (early_auth == .refuse) {
        std.debug.print("tensorfold: {s}\n", .{try @import("auth.zig").loopback_policy.formatRefusal(a, args.host, early_auth.refuse)});
        return 2;
    }
    if (!engines.servesFamily("deepseek_v41")) {
        var handoff_problem: []const u8 = "";
        if (try hub.resolve(a, io, init.environ_map, args.model, &handoff_problem)) |probe_dir| {
            if (try maybeHandoffDsv41(a, io, init.environ_map, argv[1..], probe_dir, args, null, null)) |rc| return rc;
        }
    }
    const managed_startup = (args.early_health or args.unix_socket != null) and @import("early_health.zig").servesSocket(args, init.environ_map);
    if (managed_startup)
        return @import("startup_stop.zig").run(io, serveModel, .{ init, gpa, argv, args, started, discovery, probing, managed_startup });
    return serveModel(init, gpa, argv, args, started, discovery, probing, managed_startup);
}

fn serveModel(init: std.process.Init, gpa: std.mem.Allocator, argv: []const [:0]const u8, initial_args: cli.Args, started: i96, discovery: @import("core").startup_receipt.Span, probing: @import("profile").boot_profile.Span, managed_startup: bool) !u8 {
    if (@import("early_health.zig").servesSocket(initial_args, init.environ_map)) {
        serve.validateEnvironment() catch return 1;
    } else if (witness.refusal(initial_args, witness.keysNamed(init.arena.allocator(), initial_args, init.environ_map.get("TENSORFOLD_API_KEY") orelse ""))) |why| {
        std.debug.print("tensorfold: {s}\n", .{why});
        return 2;
    }
    return serve_listener.withListener(gpa, init.arena.allocator(), init.io, initial_args, init.environ_map, loadModel, .{ init, gpa, argv, initial_args, started, discovery, probing, managed_startup });
}

fn loadModel(
    init: std.process.Init,
    gpa: std.mem.Allocator,
    argv: []const [:0]const u8,
    initial_args: cli.Args,
    started: i96,
    discovery: @import("core").startup_receipt.Span,
    probing: @import("profile").boot_profile.Span,
    managed_startup: bool,
    authorized: ?*serve_listener.Authorized,
    held_listener: *?@import("listener.zig").Listener,
    early: ?*@import("early_health.zig").Early,
) !u8 {
    const io = init.io;
    const a = init.arena.allocator();
    var args = initial_args;
    if (managed_startup) try @import("startup_stop.zig").check();
    api.prompt_cache.status.named.store(args.dashboard, .monotonic); // before any store keeps a state
    if (args.vision) for (@import("core").picture.runtime.warnings(io, a)) |warning| {
        if (warning) |message| log.line("warning: {s}", .{message});
    };
    if (args.vision and !args.vision_video_tokens_set) videoDefault(a, io, &args);
    var problem: []const u8 = "";
    const resolved = if (args.early_health)
        try @import("boot_tracking.zig").resolve(a, io, init.environ_map, args.model, &problem, canAutoPull(args)) orelse return fail(problem)
    else
        try hub.resolve(a, io, init.environ_map, args.model, &problem) orelse blk: {
            if (!canAutoPull(args)) return fail(problem);
            log.line("{s} not in local cache — pulling from Hugging Face...", .{args.model});
            var pull_out_buf: [16 << 10]u8 = undefined;
            var pull_err_buf: [4 << 10]u8 = undefined;
            var pull_out = std.Io.File.stdout().writerStreaming(io, &pull_out_buf);
            var pull_err = std.Io.File.stderr().writerStreaming(io, &pull_err_buf);
            defer pull_out.interface.flush() catch {};
            defer pull_err.interface.flush() catch {};
            const rc = try checkpoint_cli.pull.run(a, io, &pull_out.interface, &pull_err.interface, init.environ_map, null, args.model);
            try pull_out.interface.flush();
            try pull_err.interface.flush();
            if (rc != 0) return rc;
            problem = "";
            break :blk try hub.resolve(a, io, init.environ_map, args.model, &problem) orelse return fail(problem);
        };
    const tfimage_loader = @import("tfimage_loader.zig");
    var tfimage_mount: ?tfimage_loader.Mount = null;
    defer if (tfimage_mount) |*m| m.deinit(io);
    var dir = resolved;
    if (tfimage_loader.isTfimage(resolved)) {
        if (args.slide) return fail("--slide learns into a checkpoint directory; single-file .tfimage checkpoints are read-only");
        var key_slot: [1]tfimage_loader.Ed25519.PublicKey = undefined;
        const trust = try tfimage_loader.loadTrust(a, io, args.image_pubkey, &key_slot, &problem) orelse return fail(problem);
        tfimage_mount = try tfimage_loader.Mount.open(gpa, a, io, resolved, trust, tfimage_loader.defaultStageRoot(init.environ_map), &problem) orelse return fail(problem);
        const id_hex = std.fmt.bytesToHex(tfimage_mount.?.image_id, .lower);
        log.line("tfimage verified: {s} (id {s})", .{ tfimage_mount.?.model_name, id_hex[0..16] });
        dir = tfimage_mount.?.serve_path;
    }
    if (managed_startup) try @import("startup_stop.zig").check();
    if (!engines.servesFamily("deepseek_v41")) {
        if (try maybeHandoffDsv41(a, io, init.environ_map, argv[1..], dir, args, early, held_listener)) |rc| return rc;
    }
    // before its text: it has none
    if (try drafter.servedAsModel(a, io, args.model, dir)) |line| return fail(line);
    if (!try drafter.validateFitqModel(a, io, dir, &problem)) return fail(problem);
    const backend = if (std.mem.eql(u8, args.backend, "auto")) @import("benchmark_server.zig").buildBackend() else args.backend;
    const model_type = modelType(a, io, dir, &problem) catch |e| {
        if (e == error.OutOfMemory) return e;
        return fail(problem);
    };
    const explicit_none = if (args.drafter) |n| std.mem.eql(u8, n, "none") else false;
    const loop_cuda = std.mem.eql(u8, model_type, "sensenova_loop") and std.mem.eql(u8, backend, "cuda");
    const draft = drafter.loopSelection(model_type, backend, args.drafter, dir) orelse
        (try drafter.select(a, io, init.environ_map, dir, args.drafter, args.no_drafts, backend, &problem) orelse return fail(problem));
    if (loop_cuda and draft.dir == null) args.no_drafts = true;
    args.drafter = draft.dir;
    args.drafter_name = if (explicit_none) "none" else draft.name;
    if (draft.automatic) log.line("drafter {s}, found in the local cache (--drafter none serves without it)", .{draft.name.?});
    if (args.silence.refusal(model_type) orelse args.redraw.refusal(model_type)) |why| return fail(why);
    if (try @import("auto_fit_cli.zig").gate(a, io, dir, &args)) |why| return fail(why); // only under --auto-fit
    const ring = init.environ_map.get("TF_STAGE_RANK") != null; // each ring rank holds only its own layers
    const sizing = try fit_forget.resolve(a, io, dir, &args, ring); // omitted --context: measured plan or engine's
    if (sizing == .refused) return fail(sizing.refused);
    // Device profile blocks unrunnable models; on macOS pass "" so family-only refusals reach Day-0.
    if (device_cli.serveRefusal(a, io, init.environ_map, if (comptime @import("builtin").os.tag == .macos) "" else model_type)) |why| return fail(why);
    // model folder held while this process reads it, so a rollback refuses it: exclusive with --slide, else shared
    const is_gguf = @import("gguf_refusal.zig").isGguf(dir);
    const readonly_single = is_gguf or tfimage_mount != null;
    if (is_gguf and args.slide) return fail("--slide learns into a checkpoint directory; single-file GGUF checkpoints are read-only");
    var unheld: []const u8 = "";
    const held = if (readonly_single) null else api.originals.serving(a, dir, args.slide, &unheld) catch |e| switch (e) {
        error.OutOfMemory => |x| return x,
        else => return fail(unheld),
    };
    defer if (held) |h| h.release();
    if (!readonly_single and held == null) log.line("{s}", .{unheld});
    // Followers run rank 0's steps without serving HTTP or loading tokenizer text.
    if (@import("early_health.zig").isFollower(args, init.environ_map)) {
        if (!try engines.follow(a, gpa, io, dir, model_type, args, &problem)) return fail(problem);
        return 0;
    }
    discovery.end();
    probing.end();
    const tool_id_key = @import("tool_id_key.zig");
    var tool_ids = tool_id_key.load(a, init.environ_map.get(tool_id_key.name), &problem) catch |e| switch (e) {
        error.OutOfMemory => |x| return x,
        error.Refused => return fail(problem),
    };
    var text_arena: std.heap.ArenaAllocator = .init(gpa); // the text's problem, written on its own thread
    defer text_arena.deinit();
    var text_problem: []const u8 = "";
    // --execution-witness: running binary and the text files' stamps before the load, hashed once serving is ready
    const witness_binary = if (args.execution_witness) witness.openBinary(a, io) else null;
    defer if (witness_binary) |b| b.close(io);
    const witness_text = if (args.execution_witness) witness.stampText(gpa, io, dir, args.chat_template) else null;
    defer if (witness_text) |w| w.deinit();
    // --allow-switch: backend's own ledger before the model loads: the per-domain baseline a close must return to
    const owned_baseline: ?api.Owned = if (args.switching()) if (engines.owned) |read| read() else null else null;
    if (managed_startup) try @import("startup_stop.zig").check();
    @import("boot_tracking.zig").loading(a, io, dir);
    const up = startup.both(io, loadText, .{ gpa, io, dir, args.chat_template, text_arena.allocator(), &text_problem }, openEngine, .{ a, gpa, io, dir, model_type, &args, draft.automatic, &problem }) catch |e| {
        if (text_problem.len > 0) return fail(text_problem);
        if (problem.len > 0) return fail(problem); // an engine that failed after saying why
        if (args.auto_fit and e == error.OutOfMemory) return fail("--auto-fit: startup ran out of memory after planning; reduce context/cache or stop competing loads");
        if (sizing == .planned and e == error.OutOfMemory) return fail("startup ran out of memory after the fit plan: name --context N or stop competing loads");
        return e;
    } orelse return fail(problem);
    defer up.text.deinit();

    var record: ?*@import("engine_api").recall_store.Store = null;
    defer if (record) |r| r.close(); // after the engine below has stopped reading it
    var closer: Closer = .{ .opened = up.engine };
    defer closer.deinit();
    if (managed_startup) try @import("startup_stop.zig").check();
    if (early) |e| _ = e.state.transition(.warming_up);
    _ = @import("core").startup_receipt.span(.server_setup);
    log.line("chat template: {s}", .{up.text.renderer()});
    const workspace_model: ?[32]u8 = if (args.workspace != null) blk: {
        const checkpoint = try @import("core").checkpoint_identity.fullIdentity(gpa, io, dir);
        const tokenizer = try up.text.identity(a);
        break :blk try @import("workspace.zig").modelIdentity(a, io, dir, checkpoint, tokenizer);
    } else null;
    const served = if (args.name.len > 0) args.name else if (tfimage_mount) |m| m.model_name else hub.servedName(args.name, args.model, dir);
    problem = "";
    record = recall_open.open(gpa, io, a, args, up.text, served, &problem) catch |e| {
        return if (problem.len > 0) fail(problem) else e;
    };
    if (record) |r| if (!up.engine.engine.attachRecall(r)) return fail(not_lanes);
    const info = up.engine.engine.info();
    const penalties = info.capability(.penalties);
    const repetition = try @import("family_sampling.zig").servedRepetition(a, try generationConfig(a, io, dir), info.capability(.repetition_penalty));
    const instruct = try instructSampling(a, io, dir, args, model_type, penalties, repetition, &problem);
    if (problem.len > 0) return fail(problem);
    const default_sampling = try sampling(a, io, dir, args, model_type, penalties, repetition, &problem);
    if (problem.len > 0) return fail(problem);
    if (comptime myelin_contributions != void and @hasDecl(myelin_contributions, "firstRun")) {
        if (args.listen_fd == null and args.check_request == null and up.engine.engine.myelinApi() != null)
            myelin_contributions.firstRun(init, args.confidential);
    }
    fit_forget.announce(a, .{ .served = served, .model_type = model_type, .backend = backend, .sizing = sizing, .context = args.context, .info = info, .sampling = default_sampling, .eos = up.text.eos.len, .no_drafts = args.no_drafts });
    const setup: serve.Setup = .{
        .engine = up.engine.engine,
        .stop = .{ .ctx = &closer, .close = Closer.close, .halt = Closer.halt },
        .text = up.text.text(),
        .served = served,
        .recall = record,
        .model_dir = dir,
        .release_tokenizer_json = up.text.release_tokenizer_json,
        .model_type = model_type,
        .workspace_model = workspace_model,
        .reopen = .{ .ctx = &closer, .open = Reopen.open, .close_held = Reopen.closeHeld, .halt_held = Closer.halt, .replace = Reopen.replace },
        .sampling = default_sampling,
        .instruct = instruct,
        .environ = init.environ_map,
        .started = started,
        .identity = engines.identity(a, args),
        .forget_fail = if (comptime @import("build_options").slide_test_hooks) try forgetFail(init.environ_map) else 0,
        .tool_id_key = if (tool_ids) |*key| key else null,
        .witness_binary = witness_binary,
        .witness_text = witness_text,
        .listener = held_listener.*,
        .authorized = authorized,
        .early = early,
        .managed_startup = managed_startup,
        .family_ok = engines.servesFamily,
        .owned_baseline = owned_baseline,
        .plan_make = engines.plan,
        .owned = engines.owned,
        .released_open = engines.released,
        .text_identity = startup.switchIdentity(args.switching(), up.text, a),
    };
    held_listener.* = null;
    return serve.run(gpa, io, args, setup);
}

/// --vision without --vision-video-tokens: with no video library, floor, so no stream sets rows aside for videos.
fn videoDefault(a: std.mem.Allocator, io: std.Io, args: *cli.Args) void {
    const sys = @import("sys");
    const exe = std.process.executableDirPathAlloc(io, a) catch null;
    const tokens = cli.videoTokens(args.*, sys.optional_libraries.found(sys.optional_libraries.spec(.video), a, sys, exe));
    if (tokens == args.vision_video_tokens) return;
    const was = args.vision_video_tokens;
    log.line("--vision: no video library loads, so --vision-video-tokens defaults to {d}, not {d}", .{ tokens, was });
    args.vision_video_tokens = tokens;
}

/// engines.open; a drafter serve paired by itself that does not open leaves the target serving alone.
fn openEngine(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dir: []const u8, model_type: []const u8, args: *cli.Args, automatic: bool, problem: *[]const u8) !?api.Opened {
    const tracking = @import("core").boot_progress;
    const opened = drafter.openOrPlain(engines.open, .{ a, gpa, io, dir, model_type }, args, automatic, problem) catch |err| {
        if (tracking.active.load(.acquire) != null) try @import("startup_stop.zig").check();
        return err;
    };
    if (tracking.active.load(.acquire) != null and serve.stopping()) {
        if (opened) |engine| engine.close(engine.ctx);
        return error.Canceled;
    }
    return opened;
}

/// The reopen path the idle unload takes: the same open calls `main` made at startup.
const Reopen = struct {
    fn open(ctx: *anyopaque, a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dir: []const u8, mt: []const u8, cargs: cli.Args, problem: *[]const u8) anyerror!?api.Opened {
        _ = ctx;
        return engines.open(a, gpa, io, dir, mt, cargs, problem);
    }
    fn closeHeld(ctx: *anyopaque) void {
        const c: *Closer = @ptrCast(@alignCast(ctx));
        c.closeOnce();
    }
    fn replace(ctx: *anyopaque, opened: api.Opened, scratch: *std.heap.ArenaAllocator) void {
        const c: *Closer = @ptrCast(@alignCast(ctx));
        c.adopt(opened, scratch);
    }
};

/// TF_SLIDE_FORGET_FAIL in a -Dslide-test-hooks build: fact whose check a delete fails, so its put-back is seen.
fn forgetFail(env: *const std.process.Environ.Map) !u32 {
    return @intCast((try @import("sys").environment.parse("TF_SLIDE_FORGET_FAIL", env.get("TF_SLIDE_FORGET_FAIL"))) orelse 0);
}

/// HfText.load with every failure named in `problem`, so main tells the text's failure from the engine's.
fn loadText(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, template: ?[]const u8, pa: std.mem.Allocator, problem: *[]const u8) !*hf_text.HfText {
    const timing = @import("core").startup_receipt.span(.tokenizer);
    defer timing.end();
    const reading = @import("profile").boot_profile.span(.tokenizer_init);
    defer reading.end();
    return hf_text.HfText.load(gpa, io, dir, template, pa, problem) catch |e| {
        if (problem.len == 0) problem.* = @errorName(e);
        return e;
    };
}

fn canAutoPull(args: cli.Args) bool {
    if (args.no_pull or args.confidential) return false;
    const at = std.mem.indexOfScalar(u8, args.model, '@');
    const bare = if (at) |i| args.model[0..i] else args.model;
    if (!hub.isRepoId(bare)) return false;
    if (at) |i| {
        if (!@import("checkpoint_config").index.revisionOk(args.model[i + 1 ..])) return false;
    }
    return true;
}

fn fail(message: []const u8) u8 {
    std.debug.print("tensorfold: {s}\n", .{message});
    return 1;
}

fn maybeHandoffDsv41(
    a: std.mem.Allocator,
    io: std.Io,
    environ: *const std.process.Environ.Map,
    user_args: []const []const u8,
    probe_dir: []const u8,
    args: cli.Args,
    early: ?*@import("early_health.zig").Early,
    held_listener: ?*?@import("listener.zig").Listener,
) !?u8 {
    const flagged = args.experimental != null; // the child reads --experimental itself
    const self_exe = std.process.executablePathAlloc(io, a) catch null;
    const self_dir = if (self_exe) |p| std.fs.path.dirname(p) else (std.process.executableDirPathAlloc(io, a) catch null);
    switch (try checkpoint_cli.dsv41_handoff.decide(a, io, false, probe_dir, args.model, self_dir, self_exe, environ.get("PATH"), @import("builtin").os.tag)) {
        .passthrough => return null,
        .handoff => |exe_path| {
            if (!flagged and environ.get(checkpoint_cli.dsv41_handoff.experimental_env_key) == null) {
                log.line("deepseek_v41: handing off to {s} (experimental backend; auto-enabling TF_EXPERIMENTAL=deepseek)", .{exe_path});
            } else {
                log.line("deepseek_v41: handing off to {s}", .{exe_path});
            }
            if (early) |e| {
                e.release();
                e.listener.keepAcrossExec();
            }
            if (held_listener) |slot| if (slot.*) |listener| {
                if (listener.inherited) {
                    listener.keepAcrossExec();
                } else {
                    listener.close();
                    slot.* = null;
                }
            };
            return checkpoint_cli.dsv41_handoff.exec(a, io, exe_path, user_args, environ, flagged) catch |err|
                fail(try std.fmt.allocPrint(a, "could not hand off deepseek_v41 serve to {s} ({s})", .{ exe_path, @errorName(err) }));
        },
        .missing => |why| return fail(why),
    }
}

fn modelType(a: std.mem.Allocator, io: std.Io, dir: []const u8, problem: *[]const u8) ![]const u8 {
    if (@import("gguf_refusal.zig").isGguf(dir)) {
        return (try @import("gguf_refusal.zig").modelType(a, io, dir, problem)) orelse error.InvalidGguf;
    }
    if (@import("tfimage_loader.zig").isTfimage(dir)) {
        const raw = (try @import("tfimage_loader.zig").modelType(a, io, dir, problem)) orelse return error.InvalidTfimage;
        return @import("checkpoint_config").canonicalModelType(raw);
    }
    const bytes = (try @import("checkpoint_config").read(a, io, dir, problem)) orelse {
        if (@import("checkpoint_config").isMistralLarge5Dir(io, dir)) return "mistral_large5";
        return if (@import("zonos_request").release.present(io, dir)) "zonos3" else "unknown"; // a release without config.json
    };
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch return "unknown";
    if (doc != .object) return "unknown";
    const t = doc.object.get("model_type") orelse return "unknown";
    return if (t == .string) @import("checkpoint_config").canonicalModelType(t.string) else "unknown";
}

/// The family's defaults, generation_config.json's sampling and thinking overlay, then the serve flags.
fn sampling(a: std.mem.Allocator, io: std.Io, dir: []const u8, args: cli.Args, model_type: []const u8, penalties: bool, repetition: ?f64, problem: *[]const u8) !?json.Value {
    const family = @import("family_sampling.zig");
    const config = try generationConfig(a, io, dir);
    const set = family.resolveWithPenalties(a, model_type, config, samplingFlags(args), penalties) catch |e| switch (e) {
        error.InvalidModeSampling => {
            problem.* = "generation_config.json has an invalid mode_sampling block";
            return null;
        },
        else => |x| return x,
    };
    return family.withRepetition(a, set, repetition, true);
}

/// --instruct-sampling or checkpoint mode_sampling.standard for sampled thinking-off chats, or ``problem``.
fn instructSampling(a: std.mem.Allocator, io: std.Io, dir: []const u8, args: cli.Args, model_type: []const u8, penalties: bool, repetition: ?f64, problem: *[]const u8) !?json.Value {
    const family = @import("family_sampling.zig");
    const config = try generationConfig(a, io, dir);
    const got = try family.startupServed(a, model_type, config, samplingFlags(args), penalties, args.instruct_sampling, repetition);
    if (got.note) |n| log.line("{s}", .{n});
    if (got.problem) |p| problem.* = p;
    return family.withRepetition(a, got.set, repetition, false);
}

fn generationConfig(a: std.mem.Allocator, io: std.Io, dir: []const u8) !?[]const u8 {
    const path = try std.fs.path.join(a, &.{ dir, "generation_config.json" });
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch null;
}

fn samplingFlags(args: cli.Args) @import("family_sampling.zig").Flags {
    return .{ .temperature = args.temperature, .top_p = args.top_p, .top_k = args.top_k, .min_p = args.min_p };
}

const Closer = @import("idle_unload_closer.zig").Closer;

/// What the router reads through ``tensorfold models`` and ``tensorfold info``, from the checkpoint commands.
const RouterCheckpoints = struct {
    fn repos(a: std.mem.Allocator, io: std.Io, env: ?*const std.process.Environ.Map) anyerror![]const []const u8 {
        return checkpoint_cli.cachedRepos(a, io, env);
    }
    fn memory(a: std.mem.Allocator, io: std.Io, dir: []const u8) ?@import("router/catalog.zig").Memory {
        const m = checkpoint_cli.memory(a, io, dir) orelse return null;
        return .{ .floor = m.floor, .weights = m.weights };
    }
};
