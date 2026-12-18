//! `tensorfold top`: live terminal telemetry HUD polling /health, /metrics, /v1/models, and optional /v1/status.

const std = @import("std");
const render = @import("top_hud_render.zig");
const Allocator = std.mem.Allocator;

pub const schema_version = render.schema_version;
pub const max_json_depth = render.max_json_depth;
pub const checkJsonDepth = render.checkJsonDepth;
pub const ExactStatus = render.ExactStatus;
pub const Snapshot = render.Snapshot;
pub const normalizeFormat = render.normalizeFormat;
pub const inferFormatFromModel = render.inferFormatFromModel;
pub const parseHealthJson = render.parseHealthJson;
pub const parseModelsJson = render.parseModelsJson;
pub const roofline = render.roofline;
pub const SealState = roofline.SealState;
pub const RooflineState = roofline.State;
pub const parseStatusJson = roofline.parseStatusJson;

pub const default_host = "127.0.0.1";
pub const default_port: u16 = 8080;
pub const default_url = "http://127.0.0.1:8080";
pub const default_interval_ms: u32 = 1000;
pub const min_interval_ms: u32 = 100;
pub const max_interval_ms: u32 = 60_000;
pub const default_timeout_s: u32 = 5;
pub const max_body_bytes: usize = 2 << 20;
pub const user_agent = "TensorFold-top/1";

pub const usage =
    \\usage: tensorfold top [--url URL | --host HOST --port PORT] [options]
    \\       tensorfold top --help
    \\
    \\options:
    \\  --url URL          Server base URL (HTTPS or loopback HTTP; default http://127.0.0.1:8080)
    \\  --host HOST        Loopback host when not using --url (default: 127.0.0.1)
    \\  --port PORT        Server port 1..65535 when not using --url (default: 8080)
    \\  --interval MS      Poll interval in milliseconds, 100..60000 (default: 1000)
    \\  --once             Poll once, print HUD or JSON, and exit
    \\  --json             Emit strict schema_version 1 JSON telemetry snapshots
    \\  --no-color         Disable ANSI color output (also enabled when NO_COLOR is non-empty)
    \\  --help, -h         Show this help text
    \\
;

pub const Action = enum { help, run };
pub const ParseError = error{ OutOfMemory, InvalidArgs, InvalidUrl, NonLoopbackHttp, InvalidHost, InvalidPort, InvalidInterval, ConflictingTarget };
pub const FetchResult = struct { status: u16, body: []u8 };
pub const FetchError = error{ OutOfMemory, InvalidUrl, ConnectFailed, Timeout, DeadlineUnavailable, ResponseTooLarge, InvalidApiKey };

pub const Options = struct {
    action: Action = .run,
    url: []u8,
    interval_ms: u32 = default_interval_ms,
    once: bool = false,
    json: bool = false,
    no_color: bool = false,
    timeout_s: u32 = default_timeout_s,

    pub fn deinit(self: *Options, a: Allocator) void {
        a.free(self.url);
        self.url = &.{};
    }
};

pub const Fetcher = struct {
    ctx: *anyopaque,
    get_fn: *const fn (*anyopaque, Allocator, []const u8) FetchError!FetchResult,

    pub fn get(self: Fetcher, a: Allocator, path: []const u8) FetchError!FetchResult {
        return self.get_fn(self.ctx, a, path);
    }
};

/// True when `host` is `localhost` or a loopback IPv4/IPv6 literal.
pub fn isLoopbackHost(host: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(host, "localhost")) return true;
    const ip = std.Io.net.IpAddress.parse(std.mem.trim(u8, host, "[]"), 0) catch return false;
    return switch (ip) {
        .ip4 => |v| v.bytes[0] == 127,
        .ip6 => |v| std.mem.eql(u8, &v.bytes, &(@as([15]u8, @splat(0)) ++ [1]u8{1})),
    };
}

/// Validates a server base URL: HTTPS or loopback HTTP, with no credentials, query, fragment, or control bytes.
pub fn validateUrl(raw: []const u8) ParseError![]const u8 {
    const trimmed = std.mem.trimEnd(u8, raw, "/");
    if (trimmed.len == 0) return error.InvalidUrl;
    for (trimmed) |ch| if (ch <= 0x20 or ch == 0x7f) return error.InvalidUrl;
    const uri = std.Uri.parse(trimmed) catch return error.InvalidUrl;
    if (uri.user != null or uri.password != null) return error.InvalidUrl;
    if (uri.query != null and !uri.query.?.isEmpty()) return error.InvalidUrl;
    if (uri.fragment != null and !uri.fragment.?.isEmpty()) return error.InvalidUrl;
    const host = (uri.host orelse return error.InvalidUrl).percent_encoded;
    if (host.len == 0) return error.InvalidUrl;
    if (std.ascii.eqlIgnoreCase(uri.scheme, "https")) return trimmed;
    if (std.ascii.eqlIgnoreCase(uri.scheme, "http")) return if (isLoopbackHost(host)) trimmed else error.NonLoopbackHttp;
    return error.InvalidUrl;
}

fn takeFlagValue(args: []const []const u8, i: *usize, name: []const u8, err: ParseError) ParseError!?[]const u8 {
    const arg = args[i.*];
    if (std.mem.eql(u8, arg, name)) {
        if (i.* + 1 >= args.len) return err;
        i.* += 1;
        return args[i.*];
    }
    if (std.mem.startsWith(u8, arg, name) and arg.len > name.len and arg[name.len] == '=') return arg[name.len + 1 ..];
    return null;
}

fn validateHost(raw: []const u8) ParseError![]const u8 {
    if (raw.len == 0 or raw.len > 255) return error.InvalidHost;
    for (raw) |ch| if (ch <= 0x20 or ch == 0x7f or ch == '/' or ch == '?' or ch == '#' or ch == '@') return error.InvalidHost;
    return if (isLoopbackHost(raw)) raw else error.NonLoopbackHttp;
}

/// Parses CLI arguments for `tensorfold top` and respects non-empty `NO_COLOR` in `env`.
pub fn parseArgs(a: Allocator, args: []const []const u8, env: ?*const std.process.Environ.Map) ParseError!Options {
    var action: Action = .run;
    var url_arg: ?[]const u8 = null;
    var host_arg: ?[]const u8 = null;
    var port_arg: ?u16 = null;
    var interval_ms: u32 = default_interval_ms;
    var once = false;
    var json = false;
    var no_color = false;
    if (env) |e| if (std.zig.EnvVar.NO_COLOR.get(e)) |v| if (v.len > 0) {
        no_color = true;
    };

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            action = .help;
        } else if (std.mem.eql(u8, arg, "--once")) {
            once = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            json = true;
        } else if (std.mem.eql(u8, arg, "--no-color")) {
            no_color = true;
        } else if (try takeFlagValue(args, &i, "--url", error.InvalidUrl)) |v| {
            url_arg = try validateUrl(v);
        } else if (try takeFlagValue(args, &i, "--host", error.InvalidHost)) |v| {
            host_arg = try validateHost(v);
        } else if (try takeFlagValue(args, &i, "--port", error.InvalidPort)) |v| {
            const p = std.fmt.parseInt(u16, v, 10) catch return error.InvalidPort;
            if (p == 0) return error.InvalidPort;
            port_arg = p;
        } else if (try takeFlagValue(args, &i, "--interval", error.InvalidInterval)) |v| {
            const ms = std.fmt.parseInt(u32, v, 10) catch return error.InvalidInterval;
            if (ms < min_interval_ms or ms > max_interval_ms) return error.InvalidInterval;
            interval_ms = ms;
        } else return error.InvalidArgs;
    }

    if (action == .help) return .{ .action = .help, .url = try a.dupe(u8, default_url), .no_color = no_color };
    if (url_arg != null and (host_arg != null or port_arg != null)) return error.ConflictingTarget;
    const final_url = if (url_arg) |u| try a.dupe(u8, u) else blk: {
        const bare = std.mem.trim(u8, host_arg orelse default_host, "[]");
        const p = port_arg orelse default_port;
        break :blk if (std.mem.indexOfScalar(u8, bare, ':') != null)
            try std.fmt.allocPrint(a, "http://[{s}]:{d}", .{ bare, p })
        else
            try std.fmt.allocPrint(a, "http://{s}:{d}", .{ bare, p });
    };
    return .{ .action = .run, .url = final_url, .interval_ms = interval_ms, .once = once, .json = json, .no_color = no_color };
}

/// Returns the first valid bearer key from `TENSORFOLD_API_KEY`, or null if absent or malformed.
pub fn resolveApiKey(env: *const std.process.Environ.Map) ?[]const u8 {
    const raw = env.get("TENSORFOLD_API_KEY") orelse return null;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t\r\n");
        if (trimmed.len == 0) continue;
        if (trimmed.len > 256) return null;
        for (trimmed) |ch| if (ch <= 0x20 or ch == 0x7f) return null;
        return trimmed;
    }
    return null;
}

fn findLabelValue(labels: []const u8, key: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (i < labels.len) {
        while (i < labels.len and (labels[i] == ' ' or labels[i] == ',' or labels[i] == '\t')) : (i += 1) {}
        const kstart = i;
        while (i < labels.len and labels[i] != '=' and labels[i] != ',') : (i += 1) {}
        const k = std.mem.trim(u8, labels[kstart..i], " \t");
        if (i >= labels.len or labels[i] != '=' or i + 1 >= labels.len or labels[i + 1] != '"') {
            while (i < labels.len and labels[i] != ',') : (i += 1) {}
            continue;
        }
        i += 2;
        const vstart = i;
        while (i < labels.len) : (i += 1) {
            if (labels[i] == '\\' and i + 1 < labels.len) {
                i += 1;
            } else if (labels[i] == '"') break;
        }
        const val = labels[vstart..@min(i, labels.len)];
        if (i < labels.len and labels[i] == '"') i += 1;
        if (std.mem.eql(u8, k, key)) return val;
    }
    return null;
}

fn parseMetricSample(line: []const u8) ?struct { name: []const u8, labels: []const u8, val: f64 } {
    const trimmed = std.mem.trim(u8, line, " \t\r");
    if (trimmed.len == 0 or trimmed[0] == '#') return null;
    var idx: usize = 0;
    while (idx < trimmed.len and trimmed[idx] != '{' and trimmed[idx] != ' ' and trimmed[idx] != '\t') : (idx += 1) {}
    const name = trimmed[0..idx];
    if (name.len == 0) return null;
    var labels: []const u8 = "";
    if (idx < trimmed.len and trimmed[idx] == '{') {
        idx += 1;
        const lstart = idx;
        var in_str = false;
        while (idx < trimmed.len) : (idx += 1) {
            if (in_str) {
                if (trimmed[idx] == '\\' and idx + 1 < trimmed.len) {
                    idx += 1;
                } else if (trimmed[idx] == '"') in_str = false;
            } else if (trimmed[idx] == '"') {
                in_str = true;
            } else if (trimmed[idx] == '}') break;
        }
        if (idx >= trimmed.len or trimmed[idx] != '}') return null;
        labels = trimmed[lstart..idx];
        idx += 1;
    }
    const rest = std.mem.trimStart(u8, trimmed[idx..], " \t");
    if (rest.len == 0) return null;
    const vend = std.mem.indexOfAny(u8, rest, " \t") orelse rest.len;
    const val = std.fmt.parseFloat(f64, rest[0..vend]) catch return null;
    return if (std.math.isFinite(val) and val >= 0) .{ .name = name, .labels = labels, .val = val } else null;
}

fn optU64(v: ?f64) ?u64 {
    const x = v orelse return null;
    return if (std.math.isFinite(x) and x >= 0 and x <= 9.0e18) @intFromFloat(x) else null;
}

fn safeDiv(num: ?f64, den: ?f64, scale: f64) ?f64 {
    if (num == null or den == null or den.? <= 0) return null;
    const r = (num.? / den.?) * scale;
    return if (std.math.isFinite(r)) r else null;
}

const MetricKey = enum {
    server_info,
    running,
    waiting,
    lanes,
    parked,
    prompt_total,
    prompt_cached,
    prefix_queries,
    prefix_hits,
    sched_tokens,
    prefill_busy_s,
    gen_total,
    decode_s_sum,
    prefill_s_sum,
    tpot_sum,
    tpot_count,
    drafted,
    accepted,
    rounds,
    mean_draft,
    restore_ms,
    restore_sum,
    restore_cnt,
    attn_ms,
    attn_sum,
    attn_cnt,
    dev_mem,
    dev_peak,
    foot_mem,
    foot_peak,
    rss_mem,
    rss_peak,
    cache_bytes,
    exact_verified,
    exact_failed,
};

const metric_map = std.StaticStringMap(MetricKey).initComptime(.{
    .{ "server_info", .server_info },                            .{ "requests_running", .running },                               .{ "num_requests_running", .running },
    .{ "requests_waiting", .waiting },                           .{ "num_requests_waiting", .waiting },                           .{ "lanes", .lanes },
    .{ "engine_parked", .parked },                               .{ "prompt_tokens_total", .prompt_total },                       .{ "prompt_tokens_cached_total", .prompt_cached },
    .{ "prefix_cache_queries_total", .prefix_queries },          .{ "prefix_cache_hits_total", .prefix_hits },                    .{ "scheduler_tokens_total", .sched_tokens },
    .{ "prefill_busy_seconds_total", .prefill_busy_s },          .{ "generation_tokens_total", .gen_total },                      .{ "request_decode_seconds_sum", .decode_s_sum },
    .{ "request_decode_time_seconds_sum", .decode_s_sum },       .{ "request_prefill_seconds_sum", .prefill_s_sum },              .{ "request_prefill_time_seconds_sum", .prefill_s_sum },
    .{ "request_time_per_output_token_seconds_sum", .tpot_sum }, .{ "request_time_per_output_token_seconds_count", .tpot_count }, .{ "mtp_drafted_total", .drafted },
    .{ "spec_decode_num_draft_tokens_total", .drafted },         .{ "mtp_accepted_total", .accepted },                            .{ "spec_decode_num_accepted_tokens_total", .accepted },
    .{ "decode_rounds_total", .rounds },                         .{ "mtp_mean_draft_length", .mean_draft },                       .{ "cache_restore_ms", .restore_ms },
    .{ "prompt_cache_restore_ms", .restore_ms },                 .{ "cache_restore_seconds_sum", .restore_sum },                  .{ "prompt_cache_restore_seconds_sum", .restore_sum },
    .{ "cache_restore_seconds_count", .restore_cnt },            .{ "prompt_cache_restore_seconds_count", .restore_cnt },         .{ "attention_ms", .attn_ms },
    .{ "decode_attention_ms", .attn_ms },                        .{ "attention_seconds_sum", .attn_sum },                         .{ "decode_attention_seconds_sum", .attn_sum },
    .{ "attention_seconds_count", .attn_cnt },                   .{ "decode_attention_seconds_count", .attn_cnt },                .{ "device_memory_bytes", .dev_mem },
    .{ "device_memory_peak_bytes", .dev_peak },                  .{ "process_footprint_bytes", .foot_mem },                       .{ "process_footprint_peak_bytes", .foot_peak },
    .{ "process_resident_bytes", .rss_mem },                     .{ "process_resident_peak_bytes", .rss_peak },                   .{ "prompt_cache_bytes", .cache_bytes },
    .{ "exact_verified", .exact_verified },                      .{ "exactness_verified", .exact_verified },                      .{ "pair_failed", .exact_failed },
    .{ "exact_drift_total", .exact_failed },
});

/// Parses TensorFold's Prometheus `/metrics` text into `snap`, deriving throughput and cache ratios safely.
pub fn parseMetricsText(a: Allocator, snap: *Snapshot, body: []const u8) Allocator.Error!bool {
    var vals: [@typeInfo(MetricKey).@"enum".field_names.len]?f64 = @splat(null);
    var sched_compute: ?f64 = null;
    var sched_cache: ?f64 = null;
    var parsed_any = false;
    var lines = std.mem.splitScalar(u8, body, '\n');
    while (lines.next()) |line| {
        const s = parseMetricSample(line) orelse continue;
        parsed_any = true;
        const name = if (std.mem.startsWith(u8, s.name, "tensorfold:")) s.name["tensorfold:".len..] else s.name;
        const k = metric_map.get(name) orelse continue;
        if (k == .server_info) {
            if (render.isUnknown(snap.model)) if (findLabelValue(s.labels, "model")) |m| if (m.len > 0) try render.replaceOwned(a, &snap.model, m);
            if (render.isUnknown(snap.backend)) if (findLabelValue(s.labels, "backend")) |b| if (b.len > 0) try render.replaceOwned(a, &snap.backend, b);
            if (snap.version.len == 0) if (findLabelValue(s.labels, "version")) |ver| if (ver.len > 0) try render.replaceOwned(a, &snap.version, ver);
        } else if (k == .sched_tokens) {
            if (findLabelValue(s.labels, "mode")) |mode| {
                if (std.mem.eql(u8, mode, "prefill_compute")) sched_compute = s.val;
                if (std.mem.eql(u8, mode, "prefill_cache")) sched_cache = s.val;
            }
        } else vals[@backingInt(k)] = s.val;
    }
    if (!parsed_any) return false;
    snap.metrics_ok = true;

    const get = struct {
        fn f(arr: *const [@typeInfo(MetricKey).@"enum".field_names.len]?f64, k: MetricKey) ?f64 {
            return arr[@backingInt(k)];
        }
    }.f;

    if (optU64(get(&vals, .running))) |n| snap.active_streams = n;
    if (optU64(get(&vals, .waiting))) |n| snap.queued_streams = n;
    if (optU64(get(&vals, .lanes))) |n| snap.max_lanes = n;
    if (get(&vals, .parked)) |p| snap.parked = p >= 1.0;
    if (get(&vals, .mean_draft)) |m| snap.mean_draft_len = m;
    if (get(&vals, .restore_ms)) |m| snap.cache_restore_ms = m;
    if (get(&vals, .attn_ms)) |m| snap.attention_ms = m;
    if (snap.memory_cache_bytes == null) snap.memory_cache_bytes = optU64(get(&vals, .cache_bytes));
    if (get(&vals, .exact_verified)) |v| if (snap.exact_status != .failed) {
        snap.exact_status = if (v >= 1.0) .verified else .unverified;
    };
    if (get(&vals, .exact_failed)) |v| if (v > 0) {
        snap.exact_status = .failed;
    };
    if (snap.prefill_tok_s == null) snap.prefill_tok_s = safeDiv(sched_compute, get(&vals, .prefill_busy_s), 1.0) orelse safeDiv(get(&vals, .prompt_total), get(&vals, .prefill_s_sum), 1.0);
    if (snap.decode_tok_s == null) snap.decode_tok_s = safeDiv(get(&vals, .gen_total), get(&vals, .decode_s_sum), 1.0) orelse safeDiv(get(&vals, .tpot_count), get(&vals, .tpot_sum), 1.0);
    if (snap.prefix_cache_hit_pct == null) {
        const sched_sum: ?f64 = if (sched_compute != null and sched_cache != null) sched_compute.? + sched_cache.? else null;
        if (safeDiv(get(&vals, .prefix_hits), get(&vals, .prefix_queries), 100.0) orelse safeDiv(get(&vals, .prompt_cached), get(&vals, .prompt_total), 100.0) orelse safeDiv(sched_cache, sched_sum, 100.0)) |pct| {
            snap.prefix_cache_hit_pct = @min(100.0, pct);
        }
    }
    if (snap.cache_restore_ms == null) snap.cache_restore_ms = safeDiv(get(&vals, .restore_sum), get(&vals, .restore_cnt), 1000.0);
    if (snap.attention_ms == null) snap.attention_ms = safeDiv(get(&vals, .attn_sum), get(&vals, .attn_cnt), 1000.0);
    if (snap.draft_acceptance_pct == null) if (safeDiv(get(&vals, .accepted), get(&vals, .drafted), 100.0)) |pct| {
        snap.draft_acceptance_pct = @min(100.0, pct);
    };
    if (snap.mean_draft_len == null and get(&vals, .drafted) != null and get(&vals, .drafted).? > 0) snap.mean_draft_len = safeDiv(get(&vals, .drafted), get(&vals, .rounds), 1.0);
    const dev_mem = optU64(get(&vals, .dev_mem));
    const foot_mem = optU64(get(&vals, .foot_mem));
    const rss_mem = optU64(get(&vals, .rss_mem));
    if (snap.memory_used_bytes == null) snap.memory_used_bytes = dev_mem orelse foot_mem orelse rss_mem;
    if (snap.memory_peak_bytes == null) snap.memory_peak_bytes = optU64(get(&vals, .dev_peak)) orelse optU64(get(&vals, .foot_peak)) orelse optU64(get(&vals, .rss_peak));
    if (render.isUnknown(snap.format)) {
        const inferred = inferFormatFromModel(snap.model);
        if (!render.isUnknown(inferred)) try render.replaceOwned(a, &snap.format, inferred);
    }
    snap.memory_kind = render.memoryKindForBackend(snap.backend, dev_mem != null, foot_mem != null, rss_mem != null);
    return true;
}

/// Combines optional `/health`, `/metrics`, and `/v1/models` bodies into one normalized Snapshot.
pub fn buildSnapshot(a: Allocator, health_body: ?[]const u8, metrics_body: ?[]const u8, models_body: ?[]const u8) Allocator.Error!Snapshot {
    return buildSnapshotWithStatus(a, health_body, metrics_body, models_body, null);
}

/// Combines optional `/health`, `/metrics`, `/v1/models`, and `/v1/status` bodies into one Snapshot.
pub fn buildSnapshotWithStatus(
    a: Allocator,
    health_body: ?[]const u8,
    metrics_body: ?[]const u8,
    models_body: ?[]const u8,
    status_body: ?[]const u8,
) Allocator.Error!Snapshot {
    var snap = try Snapshot.initEmpty(a);
    errdefer snap.deinit(a);
    if (health_body) |b| _ = try parseHealthJson(a, &snap, b);
    if (models_body) |b| _ = try parseModelsJson(a, &snap, b);
    if (metrics_body) |b| _ = try parseMetricsText(a, &snap, b);
    if (status_body) |b| _ = try parseStatusJson(a, &snap, b);
    if (!snap.health_ok and (snap.metrics_ok or snap.models_ok or snap.status_ok)) try render.replaceOwned(a, &snap.status, "degraded");
    return snap;
}

const Exchange = struct {
    a: Allocator,
    io: std.Io,
    uri: std.Uri,
    auth: std.http.Client.Request.Headers.Value,
    done: std.atomic.Value(bool) = .init(false),
    out: FetchError!FetchResult = error.ConnectFailed,

    fn run(x: *Exchange) void {
        defer x.done.store(true, .release);
        x.out = x.send();
    }

    fn send(x: *Exchange) FetchError!FetchResult {
        var client: std.http.Client = .{ .allocator = x.a, .io = x.io };
        client.connection_pool.free_size = 0;
        defer client.deinit();
        var req = client.request(.GET, x.uri, .{
            .redirect_behavior = .unhandled,
            .headers = .{
                .accept_encoding = .{ .override = "identity" },
                .user_agent = .{ .override = user_agent },
                .authorization = x.auth,
            },
        }) catch return error.ConnectFailed;
        defer req.deinit();
        req.sendBodiless() catch return error.ConnectFailed;
        var resp = req.receiveHead(&.{}) catch return error.ConnectFailed;
        var transfer: [16 << 10]u8 = undefined;
        const body = resp.reader(&transfer).allocRemaining(x.a, .limited(max_body_bytes)) catch |err| switch (err) {
            error.StreamTooLong => return error.ResponseTooLarge,
            else => return error.ConnectFailed,
        };
        return .{ .status = @backingInt(resp.head.status), .body = body };
    }
};

fn nowNs(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).toNanoseconds();
}

/// Real HTTP fetcher with strict URL validation, monotonic deadline enforcement, and optional Bearer auth.
pub const HttpFetcher = struct {
    io: std.Io,
    base_url: []const u8,
    api_key: ?[]const u8 = null,
    timeout_s: u32 = default_timeout_s,
    timeout_ms: ?u32 = null,

    pub fn fetcher(self: *HttpFetcher) Fetcher {
        return .{ .ctx = self, .get_fn = getImpl };
    }

    fn getImpl(ctx: *anyopaque, a: Allocator, path: []const u8) FetchError!FetchResult {
        const self: *HttpFetcher = @ptrCast(@alignCast(ctx));
        const budget_ms: u64 = if (self.timeout_ms) |ms| ms else @as(u64, self.timeout_s) * 1000;
        if (budget_ms == 0) return error.DeadlineUnavailable;
        const clean_base = validateUrl(self.base_url) catch return error.InvalidUrl;
        const full_url = try std.fmt.allocPrint(a, "{s}{s}", .{ clean_base, path });
        defer a.free(full_url);
        const uri = std.Uri.parse(full_url) catch return error.InvalidUrl;

        var auth_buf: [520]u8 = undefined;
        var auth_header: std.http.Client.Request.Headers.Value = .default;
        if (self.api_key) |key| if (key.len > 0) {
            for (key) |ch| if (ch <= 0x20 or ch == 0x7f) return error.InvalidApiKey;
            const bearer = std.fmt.bufPrint(&auth_buf, "Bearer {s}", .{key}) catch return error.InvalidApiKey;
            auth_header = .{ .override = bearer };
        };

        var x: Exchange = .{ .a = a, .io = self.io, .uri = uri, .auth = auth_header };
        const deadline = nowNs(self.io) + @as(i96, budget_ms) * std.time.ns_per_ms;
        var future = self.io.concurrent(Exchange.run, .{&x}) catch return error.DeadlineUnavailable;
        while (!x.done.load(.acquire)) {
            if (nowNs(self.io) >= deadline) {
                future.cancel(self.io);
                if (x.out) |r| a.free(r.body) else |_| {}
                return error.Timeout;
            }
            self.io.sleep(.fromMilliseconds(10), .awake) catch {
                future.cancel(self.io);
                if (x.out) |r| a.free(r.body) else |_| {}
                return error.Timeout;
            };
        }
        future.await(self.io);
        return x.out;
    }
};

/// Polls `/health`, `/metrics`, `/v1/models`, and optional `/v1/status`, degrading gracefully on failures.
pub fn pollOnce(a: Allocator, fetcher: Fetcher) Allocator.Error!Snapshot {
    var bodies: [4]?[]u8 = .{ null, null, null, null };
    defer for (bodies) |mb| if (mb) |b| a.free(b);
    for ([_][]const u8{ "/health", "/metrics", "/v1/models", "/v1/status" }, 0..) |path, idx| {
        if (fetcher.get(a, path)) |r| {
            if (r.status >= 200 and r.status < 300) bodies[idx] = r.body else a.free(r.body);
        } else |_| {}
    }
    return buildSnapshotWithStatus(a, bodies[0], bodies[1], bodies[2], bodies[3]);
}

/// Runs the `tensorfold top` render loop against a Fetcher; `max_ticks` bounds loop tests.
pub fn runWithFetcher(a: Allocator, io: std.Io, out: *std.Io.Writer, err_w: *std.Io.Writer, opts: Options, fetcher: Fetcher, max_ticks: ?u32) !u8 {
    const limit: ?u32 = if (opts.once) 1 else max_ticks;
    var tick: u32 = 0;
    var last_ok = false;
    while (limit == null or tick < limit.?) : (tick += 1) {
        var snap = try pollOnce(a, fetcher);
        defer snap.deinit(a);
        last_ok = snap.health_ok or snap.metrics_ok or snap.models_ok or snap.status_ok;
        if (opts.json) {
            const payload = render.renderJson(a, snap) catch {
                try err_w.writeAll("tensorfold top: refused to serialize non-finite telemetry\n");
                return 1;
            };
            defer a.free(payload);
            try out.print("{s}\n", .{payload});
        } else {
            if (!opts.once and !opts.no_color and tick > 0) try out.writeAll("\x1b[2J\x1b[H");
            try render.renderHud(out, snap, !opts.no_color);
        }
        try out.flush();
        if (limit != null and tick + 1 >= limit.?) break;
        io.sleep(.fromMilliseconds(opts.interval_ms), .awake) catch break;
    }
    if (!last_ok) {
        try err_w.print("tensorfold top: unable to reach telemetry endpoints at {s}\n", .{opts.url});
        return 1;
    }
    return 0;
}

/// CLI entrypoint for `tensorfold top`.
pub fn run(a: Allocator, io: std.Io, out: *std.Io.Writer, err_w: *std.Io.Writer, env: *const std.process.Environ.Map, args: []const []const u8) !u8 {
    var opts = parseArgs(a, args, env) catch |err| {
        try err_w.print("tensorfold top: {s}\n{s}", .{ @errorName(err), usage });
        return 2;
    };
    defer opts.deinit(a);
    if (opts.action == .help) {
        try out.writeAll(usage);
        return 0;
    }
    var http: HttpFetcher = .{ .io = io, .base_url = opts.url, .api_key = resolveApiKey(env), .timeout_s = opts.timeout_s };
    return runWithFetcher(a, io, out, err_w, opts, http.fetcher(), null);
}
