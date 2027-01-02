//! Server lifetime: keys, socket, startup and live lines, and a clean stop on SIGTERM or SIGINT.
const std = @import("std");
const platform = @import("sys");
const api = @import("engine_api");
const json = @import("json");
const auth = @import("auth.zig");
const cli = @import("cli.zig");
const log = @import("log.zig");
const sampling_display = @import("serve_sampling.zig");
const live = @import("live.zig");
const listener_mod = @import("listener.zig");
const serve_listener = @import("serve_listener.zig");
const model_text = @import("model_text.zig");
const server_mod = @import("server.zig");
const idle_unload = @import("idle_unload.zig");
const hf_text = @import("hf_text.zig");
const routes = @import("routes.zig");
const recall_routes = @import("recall_routes.zig");
const witness = @import("witness.zig");
const Allocator = std.mem.Allocator;
const posix = platform.posix;
const signals = @import("stop_signals.zig");
pub const installSignals = signals.installSignals;
pub const stopOnHangup = signals.stopOnHangup;
pub const stopping = signals.stopping;
pub const stopName = signals.stopName;

/// What a server needs besides its flags.
pub const Setup = struct {
    early: ?*@import("early_health.zig").Early = null,
    managed_startup: bool = false,
    engine: api.Engine,
    text: model_text.Text,
    served: []const u8,
    /// Checkpoint folder: structured output reads tokenizer.json and config.json; /slide shows its shards.
    model_dir: []const u8 = "",
    release_tokenizer_json: ?[]const u8 = null,
    /// The checkpoint's model_type, as `engines.open` read at startup; the idle reload opens with it.
    model_type: []const u8 = "",
    workspace_model: ?[32]u8 = null,
    /// How the idle unload reopens the engine and its text; null keeps the manager off even with --idle-unload.
    reopen: ?idle_unload.Reopen = null,
    /// Sampling defaults from generation_config.json and the flags, as a JSON object; null: greedy.
    sampling: ?json.Value = null,
    /// --instruct-sampling for sampled chats without thinking (family_sampling.resolveInstruct); null: none.
    instruct: ?json.Value = null,
    environ: ?*const std.process.Environ.Map = null,
    started: i96 = 0,
    /// The release, backend and GPU the open /health names.
    identity: server_mod.Identity = .{},
    /// A test build's TF_SLIDE_FORGET_FAIL: the fact whose check a delete fails (0: none, as in every release).
    forget_fail: u32 = 0,
    /// Called once the socket listens, with its port (tests read it).
    on_listen: ?*const fn (port: u16) void = null,
    /// Recall's record, attached to the engine already (--recall); null: off.
    recall: ?*api.recall_store.Store = null,
    /// Run by `run` so the engine stops before the server is freed; null: the caller closes it after `run`.
    stop: ?EngineStop = null,
    /// TENSORFOLD_TOOL_ID_KEY_FILE's key, read by `main` before the model, for the server to take; null: its own.
    tool_id_key: ?*@import("ids.zig").Key = null,
    /// --execution-witness: the binary `main` opened and the text stamps it took before the load (null: unknown).
    witness_binary: ?@import("witness_parts.zig").Binary = null,
    witness_text: ?*const @import("witness_parts.zig").Text = null,
    /// Owned by run on entry. Early health hands off its own listener after server initialization.
    listener: ?listener_mod.Listener = null,
    /// The auth store and address validated before the model load; null for direct callers.
    authorized: ?*serve_listener.Authorized = null,
    /// A model switch the caller built (`--allow-switch` tests read its state); null: `run` builds one.
    switch_state: ?*@import("model_switch.zig").Switch = null,
    /// The build's family limit for a switch's candidate (`engines.servesFamily`); null: the open decides.
    family_ok: ?*const fn (model_type: []const u8) bool = null,
    /// The backend's per-domain ledger before the load: a switch's and the park's release rule compares with it.
    owned_baseline: ?api.Owned = null,
    /// The backend planner and ledger a switch and the idle park consume; null: the engines module provides them.
    plan_make: ?*const fn (a: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) anyerror!?api.Plan = null,
    owned: ?*const fn () api.Owned = null,
    released_open: ?*const fn (a: std.mem.Allocator, io: std.Io, dir: []const u8, model_type: []const u8, args: cli.Args) anyerror!api.Open = null,
    /// The live tokenizer's identity `main` built the served text from; a switch's candidate must match it.
    text_identity: ?[32]u8 = null,
    /// A host test's fully resolved text identity, which stands in for the live text (`--allow-switch` tests).
    switch_identity: ?@import("model_switch_text.zig").Identity = null,
    /// A host test's stand-in allocator for the idle manager; null allocates one.
    idle_stub_make: ?@import("idle_unload.zig").StubMake = null,
    allow_open_network_fixture: bool = false,
};
/// `halt` ends rounds at the drain deadline, so `close` never meets a running round; null: no halt hook.
pub const EngineStop = struct {
    ctx: *anyopaque,
    halt: ?*const fn (ctx: *anyopaque, reason: []const u8) void = null,
    close: *const fn (ctx: *anyopaque) void,
};
fn env(s: Setup, name: []const u8) ?[]const u8 {
    const m = s.environ orelse return null;
    return m.get(name);
}
const ProfileEnvironment = struct {
    pub fn get(_: @This(), name: [:0]const u8) ?[]const u8 {
        return platform.getenv(name);
    }
};
pub fn validateEnvironment() !void {
    _ = try @import("tool_grammar.zig").autoAllEnv();
}
/// Serves until a stop signal; the process exit status.
pub fn run(gpa: Allocator, io: std.Io, args: cli.Args, s: Setup) u8 {
    return runWithAccept(gpa, io, args, s, startAccept);
}

fn startAccept(srv: *server_mod.Server, listener: listener_mod.Listener, stop: *const std.atomic.Value(bool)) !std.Thread {
    return std.Thread.spawn(.{}, server_mod.Server.serve, .{ srv, listener, stop });
}

fn runWithAccept(gpa: Allocator, io: std.Io, args: cli.Args, s: Setup, comptime start: anytype) u8 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var owned_listener = if (s.early == null) s.listener else null;
    defer if (owned_listener) |listener| listener.close();
    const a = arena.allocator();
    // Every entry point refuses and hardens before a settings check, key file or log line can expose a value.
    if (@import("confidential.zig").enforce(a, args, s.environ) catch return 1) |why| {
        std.debug.print("tensorfold: {s}\n", .{why});
        return 2;
    }
    if (s.authorized == null) validateEnvironment() catch return 1;
    log.setJson(args.log_json);
    if (args.confidential) {
        if (args.confidential_keep_seconds > 0)
            log.line("--confidential: per-request memory keeps on, bounded by --confidential-keep-seconds; checkpoints stay off", .{})
        else
            log.line("--confidential: prompt cache and checkpoint states are off", .{});
    }
    const managed_startup = s.managed_startup or s.early != null;
    signals.prepare(managed_startup);
    var own_auth: serve_listener.Authorized = undefined;
    const authorized = s.authorized orelse blk: {
        const held = if (s.early) |e| e.listener else s.listener;
        own_auth = switch (serve_listener.authorize(gpa, a, io, args, s.environ, held, s.allow_open_network_fixture)) {
            .ready => |ready| ready,
            .failed => |code| return code,
        };
        break :blk &own_auth;
    };
    defer if (s.authorized == null) own_auth.keys.deinit();
    const store = &authorized.keys;
    var ids: std.ArrayList([]const u8) = .empty;
    for ([_][]const []const u8{ &.{s.served}, args.alias }) |group| for (group) |raw| {
        const id = std.mem.trim(u8, raw, " \t\r\n");
        if (id.len == 0) continue;
        for (ids.items) |seen| {
            if (std.mem.eql(u8, seen, id)) break;
        } else ids.append(a, id) catch return 1;
    };
    var bad_id: []const u8 = "";
    const backgrounds = namedBackgrounds(a, args.name_priority, ids.items, &bad_id) catch |err| switch (err) {
        error.OutOfMemory => return 1,
        error.UnknownId => {
            std.debug.print("tensorfold: --name-priority names '{s}', not --name or an --alias\n", .{bad_id});
            return 1;
        },
    };
    const take_out_check = takeOutCheck(args.slide, env(s, "TF_SLIDE_TAKE_OUT_CHECK")) catch return 1;
    const salt = if (env(s, "TENSORFOLD_SEED_SALT")) |t| std.fmt.parseInt(i64, std.mem.trim(u8, t, " "), 10) catch {
        std.debug.print("tensorfold: TENSORFOLD_SEED_SALT={s}: an integer\n", .{t});
        return 1;
    } else 0;
    const drain_s = seconds(env(s, "TF_DRAIN_S"), 20) orelse {
        std.debug.print("tensorfold: TF_DRAIN_S: seconds, a number >= 0\n", .{});
        return 1;
    };
    const keepalive_s = seconds(env(s, "TF_SSE_KEEPALIVE_S"), 15) orelse {
        std.debug.print("tensorfold: TF_SSE_KEEPALIVE_S: seconds, a number >= 0\n", .{});
        return 1;
    };
    const spark_stats = @import("spark_wire.zig").enabled(s.model_type, env(s, "TENSORFOLD_WIRE")) orelse {
        std.debug.print("tensorfold: TENSORFOLD_WIRE: expected spark or native\n", .{});
        return 1;
    };
    const journal = if (env(s, "TENSORFOLD_REQUEST_JOURNAL")) |path| @import("request_journal.zig").Journal.open(gpa, io, path) catch |e| {
        std.debug.print("tensorfold: TENSORFOLD_REQUEST_JOURNAL {s}: {s}\n", .{ path, @import("request_journal.zig").why(e) });
        return 1;
    } else null;
    defer if (journal) |j| j.close(); // after the server's own deinit, which runs first
    const config: server_mod.Config = .{
        .browser = .{ .allowed_hosts = args.allowed_host, .allowed_origins = args.allowed_origin, .cors_origins = args.cors_origin },
        .allowed_controls = args.allowed_controls,
        .redraw = args.redraw,
        .served_name = s.served,
        .model_dir = s.model_dir,
        .release_tokenizer_json = s.release_tokenizer_json,
        .voice = .{ .dir = args.voices, .default = args.default_voice, .inline_voices = args.voice.inline_voices, .manage = args.voice.manage },
        .zonos = args.zonos,
        .model_ids = ids.items,
        .background_ids = backgrounds,
        .default_max_tokens = args.max_tokens,
        .clamp_max_tokens = args.clamp_max_tokens,
        .enable_thinking = args.thinking,
        .reasoning_effort = args.reasoning_effort,
        .thinking_budget = args.thinking_budget,
        .thinking_reserve = args.thinking_reserve,
        .loop_guard = args.loop_guard or args.loop_guard_stop,
        .loop_stop = args.loop_guard_stop,
        .tool_think_close = args.tool_think_close,
        .keep_warm_s = args.keep_warm,
        .idle_unload_s = args.idle_unload,
        .admission = args.admission,
        .queue_depth = args.queue_depth,
        .max_connections = args.connections.max,
        .peering = args.connections.peering,
        .default_sampling = s.sampling,
        .instruct_sampling = s.instruct,
        .use_drafts = !args.no_drafts,
        .responses_strict = args.responses_strict,
        .usage_spec = args.usage_spec,
        .vision_urls = args.vision_urls,
        .vision_pdf = args.vision_pdf,
        .vision_image_cache_mib = args.vision_image_cache_mib,
        .vision_limits = args.vision_limits,
        .video_store_mib = args.video_store_mib,
        .video_ttl_seconds = args.video_ttl_seconds,
        .video_max_jobs = args.video_max_jobs,
        .video_queue_depth = args.video_queue_depth,
        .seed_salt = salt,
        .silence_mid = args.silence.mid_seconds != null,
        .silence_guard = args.silence.enabled(),
        .speech = args.speech,
        .cfg = args.cfg.options(),
        .prompt_seed = args.prompt_seed,
        .cache_salt_per_key = args.cache_salt_per_key,
        .mongrel_kv = .{
            .allowed_dirs = args.mongrel_kv_dirs,
            .hmac_key_file = args.mongrel_kv_hmac_key_file,
            .base_fingerprint_file = args.mongrel_kv_base_fingerprint,
            .expected_system_prompt_sha256 = args.mongrel_kv_system_prompt_sha256,
            .require_base_fingerprint = args.mongrel_kv_require_base_fingerprint,
            .require_system_prompt_sha256 = args.mongrel_kv_require_system_prompt_sha256,
            .allow_inline = args.mongrel_kv_allow_inline,
            .immutable_page_cache = args.mongrel_kv_immutable_page_cache,
        },
        .sse_keepalive_s = keepalive_s,
        .sse_keepalive_delta = if (env(s, "TF_SSE_KEEPALIVE_DELTA")) |v| std.mem.eql(u8, v, "1") else false,
        .request_log = env(s, "TENSORFOLD_REQUEST_LOG"),
        .request_log_replies = if (env(s, "TENSORFOLD_REQUEST_LOG_REPLIES")) |v| std.mem.eql(u8, v, "1") else false,
        .journal = journal,
        .phase_metrics = if (env(s, "TENSORFOLD_PHASE_METRICS")) |v| std.mem.eql(u8, v, "1") else false,
        .cache_why = @import("sys").environment.value(bool, "TF_CACHE_WHY", env(s, "TF_CACHE_WHY"), false) catch return 1,
        .pass_unoffered_tools = @import("sys").environment.value(bool, "TF_PASS_UNOFFERED_TOOLS", env(s, "TF_PASS_UNOFFERED_TOOLS"), false) catch return 1,
        .session_auto_park_ms = @import("sys").environment.value(u32, "TF_SESSION_AUTO_PARK_MS", env(s, "TF_SESSION_AUTO_PARK_MS"), 0) catch return 1,
        .spark_stats = spark_stats,
        .dashboard = args.dashboard,
        .compact_at = if (args.compact_auto) .{ .auto = {} } else if (args.compact_fraction) |f| .{ .fraction = f } else null,
        .compact_keep = args.compact_keep,
        .compact_memory = args.compact_memory,
        .precog_dir = args.precog_dir,
        .slide_graph = args.slide_graph,
        .slide_drift_gate = args.slide_drift_gate,
        .slide_forget = args.slide and args.slide_forget,
        .slide_take_out_check = take_out_check,
        .slide_forget_fail = s.forget_fail,
        .cortheon = args.cortheon,
        .allow_myelin_install = args.allow_myelin_install,
        .session_dir = args.session_dir,
        .cortheon_search_key = env(s, "BRAVE_SEARCH_API_KEY"),
        .saved_conversations = cli.savedConversations(args),
        .confidential = args.confidential,
        .confidential_keep_seconds = @intCast(@max(args.confidential_keep_seconds, 0)),
        .dsv41_assets = args.dsv41_assets,
        .dsv41_engram_dir = args.dsv41_engram_dir,
        .experimental = args.experimental,
        .handover = args.handover,
        .identity = s.identity,
        .environ = s.environ,
        .tool_id_key = s.tool_id_key,
    };
    const srv = server_mod.Server.init(gpa, io, s.engine, s.text, config, if (store.enabled()) store else null) catch |err| {
        if (err == error.InvalidVisionMarkers)
            std.debug.print("tensorfold: --vision requires added-token markers; image and video input cannot be served safely with this tokenizer\n", .{})
        else if (err == error.HandoverPlatform)
            std.debug.print("tensorfold: --handover is not supported on Windows (HandoverPlatform): its bundles need POSIX links and modes\n", .{})
        else
            std.debug.print("tensorfold: the server could not start: {s}\n", .{@errorName(err)});
        return 1;
    };
    defer srv.deinit();
    srv.witness = if (args.execution_witness) witness.State.init(gpa, io, srv, args, s.witness_binary, s.witness_text) catch {
        std.debug.print("tensorfold: --execution-witness could not start\n", .{});
        return 1;
    } else null;
    defer if (srv.witness) |w| w.deinit();
    if (!@import("workspace.zig").startFromArgs(srv, gpa, io, args, s.workspace_model, s.text)) return 1;
    if (!srv.media_jobs.startFromArgs(srv, args.media_jobs_dir) or !@import("precog_param.zig").admitStartup(args.precog_dir, srv.info.external_splice == .supported)) return 1;
    srv.load.attach(srv.engine);
    srv.recall = s.recall;
    switch (idle_unload.startServer(srv, args, s.reopen, s.model_dir, s.model_type, s.owned_baseline, s.owned, s.idle_stub_make)) {
        .disabled, .enabled => {},
        .no_reopen => log.line("idle unload off: this server has no reopen path", .{}),
        .out_of_memory => log.line("out of memory: idle unload stays off", .{}),
    }
    defer idle_unload.stopServer(srv);
    // --allow-switch: the switch route and the state the status routes add; without it, null and no change
    if (args.switching()) if (s.reopen) |re|
        @import("model_switch_install.zig").install(srv, s.switch_state, args, re, .{ .served = s.served, .dir = s.model_dir, .model_type = s.model_type, .text = s.text, .text_identity = s.text_identity, .identity = s.switch_identity, .family_ok = s.family_ok, .environ = s.environ, .owned_baseline = s.owned_baseline, .plan_make = s.plan_make, .owned = s.owned, .released_open = s.released_open })
    else
        log.line("--allow-switch: this server has no reopen path; the switch route stays off", .{});
    defer @import("model_switch_install.zig").detach(srv);
    if (srv.config.loop_guard and !srv.info.capability(.loop_guard)) {
        std.debug.print("tensorfold: {s} is not supported by this native engine\n", .{if (args.loop_guard_stop) "--loop-guard-stop" else "--loop-guard"});
        return 2;
    }
    if (args.cache_salt_per_key and !srv.info.capability(.cache_salt)) {
        std.debug.print("tensorfold: --cache-salt-per-key is not supported by backend '{s}': its prompt cache does not key requests by salt\n", .{srv.backendName()});
        return 2;
    }
    if (args.confidential_keep_seconds > 0 and !srv.info.capability(.confidential_keep)) {
        std.debug.print("tensorfold: --confidential-keep-seconds is not supported by backend '{s}': its prompt cache keeps states with no deadline, wipe or per-key salt\n", .{srv.backendName()});
        return 2;
    }
    if (!@import("serve_capacity.zig").start(srv, args)) return 2; // --decode-gap the engine took; --queue-depth
    if (args.check_request) |path| return @import("request_check.zig").run(srv, a, io, path); // no socket
    if (args.cache_salt_per_key and !store.enabled()) log.line("--cache-salt-per-key: no API keys are set, so no request is salted by one", .{});
    if (@import("serve_limits.zig").raiseOpenFileLimit()) |r| log.line("open-file limit raised: soft {d} -> {d}", .{ r[0], r[1] });
    if (s.early == null and owned_listener == null) owned_listener = serve_listener.open(a, args, authorized.address) orelse return 1;
    if (owned_listener) |*listener| if (!serve_listener.activate(args.host, listener)) return 1;
    const lis = if (s.early) |e| e.listener else owned_listener.?;
    installSignals(store.enabled());
    const port = lis.port();
    platform.optional_libraries.warnMissing(.grammar, a, io, platform);
    if (args.vision_pdf) @import("pdf.zig").logStartup(a, io);
    if (managed_startup) @import("startup_stop.zig").serving.store(true, .release);
    if (s.early) |e| {
        e.handoff();
        owned_listener = lis;
    }
    if (s.on_listen) |f| f(port);
    const window = srv.info.context_window;
    if (srv.info.startup.len > 0) log.line("{s}", .{srv.info.startup});
    @import("serve_capacity.zig").logLine(srv, args.queue_depth);
    if (args.learn_conversations) {
        const root = args.learn_dir orelse api.prompt_imprint.defaultRoot(a) catch "";
        if (root.len > 0) log.line("{f}", .{@import("prompt_cache_line.zig").shown(root, srv.info)});
    }
    const now = std.Io.Clock.awake.now(io).toNanoseconds();
    const loaded = if (s.started > 0) @as(f64, @floatFromInt(now - s.started)) / 1e9 else 0;
    var window_text: [24]u8 = undefined;
    const profile_line = @import("profile_line.zig").format(a, args.profile, s.model_type, s.identity.backend, ProfileEnvironment{}) catch
        "profile: stable; registered overrides: unavailable (out of memory)";
    log.line("{s}", .{profile_line});
    const sampling = sampling_display.shownSampling(a, s.sampling);
    const instruct = sampling_display.shownInstruct(a, s.instruct);
    const drafts = @import("draft_line.zig").shown(args.no_drafts, srv.info);
    const context = if (window > 0) std.fmt.bufPrint(&window_text, "{d}", .{window}) catch "?" else "unlimited";
    // the TCP line keeps its exact form: the benchmark server reads the port from it (benchmark_server_test.zig)
    if (lis.unix_path) |path| {
        log.line("serving {s} on Unix socket {s}, /v1 (sampling: {s}{s}; drafts: {f}; context: {s}; loaded in {d:.1}s)", .{ s.served, path, sampling, instruct, drafts, context, loaded });
    } else if (lis.inherited) {
        log.line("serving {s} on --listen-fd {d} to its parent, /v1 (sampling: {s}{s}; drafts: {f}; context: {s}; loaded in {d:.1}s)", .{ s.served, lis.fd, sampling, instruct, drafts, context, loaded });
    } else {
        log.line("serving {s} at http://{s}:{d}/v1 (sampling: {s}{s}; drafts: {f}; context: {s}; loaded in {d:.1}s)", .{ s.served, args.host, port, sampling, instruct, drafts, context, loaded });
    }
    if (authorized.decision == .allow) {
        if (auth.loopback_policy.formatBannerLine(a, args.host, port, authorized.local_socket, authorized.decision.allow)) |banner| log.line("{s}", .{banner}) else |_| {}
    }
    // /v1/models
    log.line("{f}", .{@import("request_limits.zig").Limits.of(srv.info, srv.config.default_max_tokens, srv.video_decoder)});
    const reserved = args.thinking_reserve > 0 and srv.info.capability(.answer_limit);
    if (args.thinking_reserve > 0 and !srv.info.capability(.answer_limit)) log.line("--thinking-reserve is not applied: this engine cannot limit the answer apart from the reasoning", .{});
    if (args.thinking and srv.info.capability(.reasoning) and std.mem.indexOf(u8, s.text.templateSource(), "enable_thinking") != null)
        log.line("thinking on (the chat template's default): replies reason in reasoning_content before the answer in content, and max_tokens {s}. --no-thinking turns it off; a request can send chat_template_kwargs {{\"enable_thinking\": false}}", .{if (reserved) "limits the answer, the reasoning taking up to --thinking-reserve tokens more" else "counts both"});
    if (s.recall) |r| recall_routes.line(r);
    if (srv.idle_manager != null) log.line("idle unload on: the engine closes after {d} s idle and the next request reloads it (a full model load)", .{args.idle_unload});
    if (srv.switch_state) |sw| log.line("model switch on: POST {s} swaps this server's checkpoint, {d} s drain (its state rides /health, /v1/load and /metrics)", .{ @import("model_switch.zig").path, sw.drain_s });
    if (srv.cortheon) |c| log.line("cortheon on: chat requests get Cortheon's reasoning program, web research before building, and cortheon_search/cortheon_fetch run here ({s}); a request can send \"cortheon\": false", .{c.engine});
    if (srv.witness) |w| log.line("execution witness on: GET {s} with a read key{s}{s}", .{ witness.path, if (w.excluded != null) "; unknown while serving with " else "", w.excluded orelse "" });
    if (args.myelin and srv.engine.myelinApi() != null) {
        if (lis.unix_path == null)
            log.line("myelin on: live Metal 4 runtime (exact only) at http://{s}:{d}/myelin", .{ args.host, port })
        else
            log.line("myelin on: live Metal 4 runtime (exact only) at /myelin", .{});
    }
    live.columns_env = env(s, "COLUMNS");
    var ticker: live.Ticker = .{ .read_status = readCurrentStatus, .ctx = srv };
    const drawing = live.wanted(io, if (env(s, "TENSORFOLD_NO_LIVE")) |v| std.mem.eql(u8, v, "1") else false);
    if (drawing) ticker.start();
    // the listener stays open through the drain: new requests get 503 + Retry-After, /health "draining"
    var accept_stop: std.atomic.Value(bool) = .init(false);
    const accept = start(srv, lis, &accept_stop) catch {
        if (s.early) |e| _ = e.state.fail(.startup_failed);
        if (drawing) ticker.finish();
        return 1;
    };
    if (s.early) |e| _ = e.state.transition(.ready);
    @import("startup_receipt.zig").ready(port);
    if (srv.witness) |w| w.start(srv); // hashing starts after ready, on its own thread, never on the startup path
    // --listen-fd: the parent's exit stops the server at once, ending the connections it had already taken
    const ended = @import("peer_stop.zig").wait(srv, lis, io, &signals.requested);
    const orphaned = ended.orphaned;
    if (ended.pair) |why| log.line("pair hold rank ended: {s}; stopping", .{why});
    if (orphaned) log.line("--listen-fd: the process that passed the socket exited; stopping without a drain", .{});
    srv.video_jobs.stop(srv); // admission closed and workers joined before the engine drains or closes
    drain(srv, io, s.stop, if (orphaned or ended.pair != null) 0 else drain_s);
    if (journal) |j| j.stopped(); // a stop, not a crash: requests still open are not quarantined
    accept_stop.store(true, .release);
    accept.join();
    lis.close();
    owned_listener = null;
    if (drawing) ticker.finish();
    if (srv.idle_manager) |m| idle_unload.stopTimer(m);
    // a model switch still running owns the engine: wait for it, then drain only what it left resident
    if (@import("model_switch_install.zig").settle(srv, io)) srv.engine.drain() else log.line("shutting down: a model switch is still running; its engine is left to the process exit", .{});
    var waited: u32 = 0;
    while (srv.open_connections.load(.acquire) > 0 and waited < 40) : (waited += 1) std.Io.sleep(io, .fromMilliseconds(50), .awake) catch {};
    if (!closeIdle(srv, s.stop)) {
        log.line("shutting down: exiting with {d} idle connection(s) still open", .{srv.open_connections.load(.acquire)});
        std.process.exit(0); // connections still open: end without freeing what they read
    }
    if (api.retained_backing.load(.acquire)) { // a pair teardown kept GPU backing: freeing it would report leaks
        log.line("shutting down: stopped; GPU backing kept after a pair failure is left to the process exit", .{});
        std.process.exit(0);
    }
    log.line("shutting down: stopped", .{});
    return 0;
}

pub const openTcpAddress = serve_listener.openTcpAddress;
/// Give current work `drain_s` to finish while new work gets 503; a second signal cuts the drain short.
fn drain(srv: *server_mod.Server, io: std.Io, stop: ?EngineStop, drain_s: f64) void {
    // a running switch sees this before any teardown and aborts with the model resident
    srv.draining.store(true, .seq_cst);
    // a switch owns the engine while it runs: let it finish before this shutdown halts or closes anything
    if (!@import("model_switch_install.zig").settle(srv, io)) {
        // the switch still owns the engine and its unload boundary: halting here would race that teardown
        log.line("shutting down: a model switch is still running; its engine is left to the switch and the process exit", .{});
        return;
    }
    const signal_count = signals.count.load(.acquire);
    log.line("shutting down ({s}): draining: new requests get 503; {d} request(s) in progress may finish within {d:.1} s", .{ signals.name(signals.signal.load(.acquire)), srv.generating.load(.seq_cst), drain_s });
    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
    const deadline = t0 + @as(i96, @intFromFloat(drain_s * 1e9));
    while (srv.generating.load(.seq_cst) > 0 and std.Io.Clock.awake.now(io).toNanoseconds() < deadline and signals.count.load(.acquire) == signal_count)
        std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
    const left = srv.generating.load(.seq_cst);
    if (left == 0) {
        log.line("shutting down: drained", .{});
        return;
    }
    const cut = if (signals.count.load(.acquire) != signal_count) "a second stop signal" else "the drain deadline (TF_DRAIN_S)";
    log.line("shutting down: {s}: {d} request(s) still in progress end \"{s}\" at the next round boundary", .{ cut, left, routes.restarting });
    if (stop) |st| if (st.halt) |h| {
        // a halt goes only to a resident engine: the park closed the startup one, a reload's Closer owns the rest
        if (srv.idle_manager) |m| idle_unload.haltHeld(m, routes.restarting) else h(st.ctx, routes.restarting);
    };
    var waited: u32 = 0;
    while (srv.generating.load(.seq_cst) > 0 and waited < 100) : (waited += 1) std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
}
/// A seconds setting (TF_DRAIN_S, TF_SSE_KEEPALIVE_S): unset or blank keeps the default; null: not a number >= 0.
fn seconds(raw: ?[]const u8, default: f64) ?f64 {
    const t = std.mem.trim(u8, raw orelse "", " \t");
    if (t.len == 0) return default;
    const x = std.fmt.parseFloat(f64, t) catch return null;
    const limit = @as(f64, @floatFromInt(std.math.maxInt(i64))) / std.time.ns_per_s;
    return if (std.math.isFinite(x) and x >= 0 and x < limit) x else null;
}
pub const resolveHost = serve_listener.resolveHost;
/// The live ticker's status reader: the CURRENT engine (the idle unload and a model switch swap engines).
fn readCurrentStatus(ctx: *anyopaque, out: *api.Status, stream_tokens: []u32) void {
    const srv: *server_mod.Server = @ptrCast(@alignCast(ctx));
    @import("model_switch_install.zig").readStatus(srv, out, stream_tokens);
}
test {
    _ = @import("serve_limits.zig");
}
/// TF_SLIDE_TAKE_OUT_CHECK, read once at start and only with --slide: a malformed value is refused here, by name.
fn takeOutCheck(slide: bool, raw: ?[]const u8) !bool {
    return slide and try @import("sys").environment.value(bool, "TF_SLIDE_TAKE_OUT_CHECK", raw, false);
}
test "Failure boundaries: TF_SLIDE_TAKE_OUT_CHECK is read once at start, only with --slide" {
    try std.testing.expect(try takeOutCheck(true, "1"));
    for ([_]?[]const u8{ null, "", "0" }) |raw| try std.testing.expect(!try takeOutCheck(true, raw));
    try std.testing.expect(!try takeOutCheck(false, "1"));
    for ([_][]const u8{ "yes", "2", "on" }) |raw| try std.testing.expectError(error.InvalidEnvironment, takeOutCheck(true, raw));
}
test "Failure boundaries: drain and SSE duration settings refuse non-finite or unrepresentable values" {
    try std.testing.expectEqual(@as(?f64, null), seconds("inf", 20));
    try std.testing.expectEqual(@as(?f64, null), seconds("1e300", 20));
    try std.testing.expectEqual(@as(?f64, null), seconds("nan", 20));
}
fn closeIdle(srv: *server_mod.Server, stop: ?EngineStop) bool {
    if (srv.open_connections.load(.acquire) != 0 or srv.generating.load(.seq_cst) != 0) return false;
    srv.media_jobs.deinit(); // cancels and joins detached generation before the engine leaves
    srv.stopKeepalive();
    srv.load.detach(false); // the engine stops writing to the ledger before it closes
    if (stop) |st| st.close(st.ctx);
    return true;
}

test "serve reservation: fallback Unix socket is removed when starting accept fails" {
    if (comptime platform.windows) return error.SkipZigTest;
    const t = std.testing;
    const Fixture = struct {
        var attempted = false;

        fn reject(_: *server_mod.Server, listener: listener_mod.Listener, _: *const std.atomic.Value(bool)) !std.Thread {
            try t.expect(listener.unix_path != null);
            attempted = true;
            return error.SystemResources;
        }
    };
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path: [80]u8 = undefined;
    const endpoint = try std.fmt.bufPrintSentinel(&path, ".zig-cache/tmp/{s}/fallback.sock", .{tmp.sub_path}, 0);
    const health = @import("health_test.zig");
    var engine: health.Idle = .{};
    var text: health.Bytes = .{};
    Fixture.attempted = false;
    defer signals.reset();
    try t.expectEqual(@as(u8, 1), runWithAccept(t.allocator, t.io, .{ .unix_socket = endpoint }, .{
        .engine = engine.engine(),
        .text = text.text(),
        .served = "prebind-test",
    }, Fixture.reject));
    try t.expect(Fixture.attempted);
    try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "fallback.sock", .{}));
}
test "Failure boundaries: engine close waits for handlers and connections to leave" {
    const Count = struct {
        fn close(p: *anyopaque) void {
            const count: *usize = @ptrCast(@alignCast(p));
            count.* += 1;
        }
    };
    var count: usize = 0;
    var server: server_mod.Server = undefined;
    server.open_connections = .init(1);
    server.generating = .init(0);
    server.media_jobs = .{};
    server.keepalive = null;
    server.load = .init(std.testing.io);
    const stop: EngineStop = .{ .ctx = &count, .close = Count.close };
    try std.testing.expect(!closeIdle(&server, stop));
    server.open_connections.store(0, .seq_cst);
    server.generating.store(1, .seq_cst);
    try std.testing.expect(!closeIdle(&server, stop));
    try std.testing.expectEqual(@as(usize, 0), count);
    server.generating.store(0, .seq_cst);
    try std.testing.expect(closeIdle(&server, stop));
    try std.testing.expectEqual(@as(usize, 1), count);
}
test "idle deadline: a counted request waits for reload before its drain halt on every cycle" {
    try @import("idle_unload_deadline_test.zig").loadingDrain(drain);
}
/// --name-priority's ids that name a served id, in order; the first unknown one is named in `bad`.
pub fn namedBackgrounds(allocator: std.mem.Allocator, entries: []const []const u8, ids: []const []const u8, bad: *[]const u8) error{ UnknownId, OutOfMemory }![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    errdefer out.deinit(allocator);
    for (entries) |entry| {
        const eq = std.mem.indexOfScalar(u8, entry, '=') orelse {
            bad.* = entry;
            return error.UnknownId;
        };
        const id = std.mem.trim(u8, entry[0..eq], " \t");
        var known = false;
        for (ids) |seen| if (std.mem.eql(u8, seen, id)) {
            known = true;
            break;
        };
        if (!known) {
            bad.* = id;
            return error.UnknownId;
        }
        try out.append(allocator, id);
    }
    return out.toOwnedSlice(allocator);
}
