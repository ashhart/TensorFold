//! Myelin Hive sync controller & zero-logs HTTP transport: zero traffic when off, local 0-ULP + timing gate.
const std = @import("std");
const settings_mod = @import("hive_settings.zig");
const schema = @import("hive_schema.zig");
const verify = @import("hive_verify.zig");
const Allocator = std.mem.Allocator;

pub const max_response_bytes: usize = schema.max_manifest_bytes;
pub const default_timeout_ms: u64 = 15_000;
pub const min_push_gain_delta_pct: f64 = schema.min_client_push_gain_pct;

/// Pinned production Ed25519 public key (`tensorfold.dev`); zero key is explicitly rejected fail-closed.
pub const default_pinned_pub_key: [32]u8 = schema.default_pinned_pub_key;
pub const unconfigured_pinned_pub_key: [32]u8 = @splat(0);

pub const SyncError = error{
    HiveDisabled,
    ConfidentialBlocked,
    OfflineBlocked,
    InvalidChipSku,
    RedirectRefused,
    HttpStatusError,
    ResponseTooLarge,
    Timeout,
    NetworkError,
    InvalidEndpoint,
};

pub const TransportRequest = struct {
    method: std.http.Method,
    url: []const u8,
    body: ?[]const u8 = null,
    max_response_bytes: usize = max_response_bytes,
    timeout_ms: u64 = default_timeout_ms,
    allow_loopback_http: bool = false,
};

pub const TransportResponse = struct {
    status: u16,
    body: []u8,

    pub fn deinit(self: TransportResponse, a: Allocator) void {
        a.free(self.body);
    }
};

pub const Transport = struct {
    ctx: *anyopaque,
    send_fn: *const fn (ctx: *anyopaque, a: Allocator, req: TransportRequest) anyerror!TransportResponse,

    pub fn send(self: Transport, a: Allocator, req: TransportRequest) !TransportResponse {
        return self.send_fn(self.ctx, a, req);
    }
};

pub const VerifyDecision = union(enum) {
    verified_faster: struct {
        local_baseline_us: f64,
        local_candidate_us: f64,
    },
    rejected_not_exact,
    rejected_not_faster,
    rejected_compile_failed,
};

/// Zero-trust local gate: remote winners MUST pass local 0-ULP bit-exactness + A-B-B-A speedup before promotion.
pub const LocalGate = struct {
    ctx: *anyopaque,
    verify_0ulp_and_abba: *const fn (ctx: *anyopaque, chip_sku: []const u8, winner: *const schema.ManifestEntry) VerifyDecision,
    promote: *const fn (ctx: *anyopaque, chip_sku: []const u8, winner: *const schema.ManifestEntry, local_baseline_us: f64, local_candidate_us: f64) anyerror!void,
};

pub const SyncOutcome = struct {
    skipped: bool = false,
    effective_mode: settings_mod.Mode = .off,
    manifest_revision: u64 = 0,
    winners_seen: u32 = 0,
    winners_promoted: u32 = 0,
    winners_rejected: u32 = 0,
    pushed: u32 = 0,
    push_skipped: u32 = 0,
};

pub const StatusView = struct {
    mode: settings_mod.Mode = .off,
    effective_mode: settings_mod.Mode = .off,
    interval_minutes: u32 = settings_mod.default_interval_minutes,
    last_revision: u64 = 0,
    zero_logs: bool = true,
    sync_count: u64 = 0,
    promoted_count: u64 = 0,
    rejected_count: u64 = 0,
    pushed_count: u64 = 0,
};

pub const Controller = struct {
    settings: settings_mod.Settings = .{},
    confidential: bool = false,
    hub_offline: bool = false,
    allow_loopback_http: bool = false,
    chip_sku_buf: [64]u8 = @splat(0),
    chip_sku_len: usize = 0,
    pinned_pub_key: [32]u8 = default_pinned_pub_key,
    last_seen_revision: u64 = 0,
    last_sync_ms: i64 = 0,
    sync_count: u64 = 0,
    promoted_count: u64 = 0,
    rejected_count: u64 = 0,
    pushed_count: u64 = 0,
    best_by_slot: std.StringHashMapUnmanaged(f64) = .empty,

    pub fn init(
        chip_sku: []const u8,
        settings: settings_mod.Settings,
        confidential: bool,
        hub_offline: bool,
        pinned_pub_key: [32]u8,
    ) !Controller {
        if (!schema.isValidChipSku(chip_sku)) return error.InvalidChipSku;
        var c: Controller = .{
            .settings = settings,
            .confidential = confidential,
            .hub_offline = hub_offline,
            .pinned_pub_key = pinned_pub_key,
            .chip_sku_len = chip_sku.len,
        };
        @memcpy(c.chip_sku_buf[0..chip_sku.len], chip_sku);
        return c;
    }

    pub fn deinit(self: *Controller, a: Allocator) void {
        var it = self.best_by_slot.keyIterator();
        while (it.next()) |k| a.free(k.*);
        self.best_by_slot.deinit(a);
        self.settings.deinit(a);
    }

    pub fn chipSku(self: *const Controller) []const u8 {
        return self.chip_sku_buf[0..self.chip_sku_len];
    }

    /// Always returns `.off` under `--confidential` or `HF_HUB_OFFLINE`.
    pub fn effectiveMode(self: *const Controller) settings_mod.Mode {
        return settings_mod.effectiveMode(self.settings.mode, self.confidential, self.hub_offline);
    }

    pub fn statusView(self: *const Controller) StatusView {
        return .{
            .mode = self.settings.mode,
            .effective_mode = self.effectiveMode(),
            .interval_minutes = settings_mod.clampInterval(self.settings.interval_minutes),
            .last_revision = self.last_seen_revision,
            .zero_logs = true,
            .sync_count = self.sync_count,
            .promoted_count = self.promoted_count,
            .rejected_count = self.rejected_count,
            .pushed_count = self.pushed_count,
        };
    }

    /// Returns true only when opted-in AND the configured polling interval has elapsed.
    pub fn shouldPoll(self: *const Controller, now_ms: i64) bool {
        if (self.effectiveMode() == .off) return false;
        if (self.last_sync_ms == 0) return true;
        const interval_ms: i64 = @as(i64, settings_mod.clampInterval(self.settings.interval_minutes)) * 60_000;
        return now_ms - self.last_sync_ms >= interval_ms;
    }

    /// Periodic poll entry point: guarantees ZERO transport calls when `.off` or interval not elapsed.
    pub fn tick(
        self: *Controller,
        a: Allocator,
        now_ms: i64,
        transport: Transport,
        gate: ?LocalGate,
        local_winners: []const schema.Submission,
    ) !SyncOutcome {
        if (!self.shouldPoll(now_ms)) {
            return .{
                .skipped = true,
                .effective_mode = self.effectiveMode(),
                .manifest_revision = self.last_seen_revision,
            };
        }
        return self.runSync(a, now_ms, transport, gate, local_winners);
    }

    /// Explicit immediate sync trigger: refuses cleanly when effective mode is `.off`.
    pub fn forceSyncNow(
        self: *Controller,
        a: Allocator,
        now_ms: i64,
        transport: Transport,
        gate: ?LocalGate,
        local_winners: []const schema.Submission,
    ) !SyncOutcome {
        if (self.confidential) return error.ConfidentialBlocked;
        if (self.hub_offline) return error.OfflineBlocked;
        if (self.settings.mode == .off) return error.HiveDisabled;
        return self.runSync(a, now_ms, transport, gate, local_winners);
    }

    fn runSync(
        self: *Controller,
        a: Allocator,
        now_ms: i64,
        transport: Transport,
        gate: ?LocalGate,
        local_winners: []const schema.Submission,
    ) !SyncOutcome {
        const eff = self.effectiveMode();
        if (eff == .off) {
            return .{ .skipped = true, .effective_mode = .off, .manifest_revision = self.last_seen_revision };
        }
        const endpoint = settings_mod.validateEndpointUrl(self.settings.endpoint, self.allow_loopback_http) catch {
            return error.InvalidEndpoint;
        };
        const chip = self.chipSku();
        const manifest_url = try std.fmt.allocPrint(a, "{s}/chips/{s}.json", .{ endpoint, chip });
        defer a.free(manifest_url);

        const resp = try transport.send(a, .{
            .method = .GET,
            .url = manifest_url,
            .body = null,
            .max_response_bytes = max_response_bytes,
            .timeout_ms = default_timeout_ms,
            .allow_loopback_http = self.allow_loopback_http,
        });
        defer resp.deinit(a);

        if (resp.status >= 300 and resp.status < 400) return error.RedirectRefused;
        if (resp.status < 200 or resp.status >= 300) return error.HttpStatusError;

        var manifest = try verify.verifyEnvelope(a, resp.body, chip, self.pinned_pub_key, self.last_seen_revision);
        defer manifest.deinit(a);

        self.last_seen_revision = manifest.revision;
        self.last_sync_ms = now_ms;
        self.sync_count += 1;

        var outcome: SyncOutcome = .{
            .skipped = false,
            .effective_mode = eff,
            .manifest_revision = manifest.revision,
            .winners_seen = @intCast(manifest.winners.len),
        };

        for (manifest.winners) |*winner| {
            try self.recordHiveBest(a, winner.codegen_rev, winner.quantization, winner.op_kind, winner.shape_key, winner.gain_pct);
            if (gate) |g| {
                switch (g.verify_0ulp_and_abba(g.ctx, chip, winner)) {
                    .verified_faster => |timing| {
                        try g.promote(g.ctx, chip, winner, timing.local_baseline_us, timing.local_candidate_us);
                        outcome.winners_promoted += 1;
                        self.promoted_count += 1;
                    },
                    .rejected_not_exact, .rejected_not_faster, .rejected_compile_failed => {
                        outcome.winners_rejected += 1;
                        self.rejected_count += 1;
                    },
                }
            }
        }

        if (eff == .contribute and local_winners.len > 0) {
            try self.pushQualifiedWinners(a, endpoint, transport, local_winners, &outcome);
        }
        return outcome;
    }

    fn pushQualifiedWinners(
        self: *Controller,
        a: Allocator,
        endpoint: []const u8,
        transport: Transport,
        local_winners: []const schema.Submission,
        outcome: *SyncOutcome,
    ) !void {
        const submit_url = try std.fmt.allocPrint(a, "{s}/submit", .{endpoint});
        defer a.free(submit_url);

        for (local_winners) |cand| {
            if (!std.mem.eql(u8, cand.chip_sku, self.chipSku())) {
                outcome.push_skipped += 1;
                continue;
            }
            const gain_pct = schema.validateSubmission(cand, min_push_gain_delta_pct) catch {
                outcome.push_skipped += 1;
                continue;
            };
            const hive_best = try self.lookupHiveBest(a, cand.codegen_rev, cand.quantization, cand.op_kind, cand.shape_key);
            if (hive_best) |best| {
                if (gain_pct < best + min_push_gain_delta_pct) {
                    outcome.push_skipped += 1;
                    continue;
                }
            }

            const body = schema.serializeSubmissionJsonAlloc(a, cand, min_push_gain_delta_pct) catch {
                outcome.push_skipped += 1;
                continue;
            };
            defer a.free(body);

            const resp = try transport.send(a, .{
                .method = .POST,
                .url = submit_url,
                .body = body,
                .max_response_bytes = 64 * 1024,
                .timeout_ms = default_timeout_ms,
                .allow_loopback_http = self.allow_loopback_http,
            });
            defer resp.deinit(a);

            if (resp.status >= 300 and resp.status < 400) return error.RedirectRefused;
            if (resp.status >= 200 and resp.status < 300) {
                outcome.pushed += 1;
                self.pushed_count += 1;
                try self.recordHiveBest(a, cand.codegen_rev, cand.quantization, cand.op_kind, cand.shape_key, gain_pct);
            } else {
                outcome.push_skipped += 1;
            }
        }
    }

    fn slotKeyAlloc(a: Allocator, codegen_rev: []const u8, quant: []const u8, op_kind: []const u8, shape_key: []const u8) ![]u8 {
        return std.fmt.allocPrint(a, "{s}|{s}|{s}|{s}", .{ codegen_rev, quant, op_kind, shape_key });
    }

    fn recordHiveBest(self: *Controller, a: Allocator, codegen_rev: []const u8, quant: []const u8, op_kind: []const u8, shape_key: []const u8, gain_pct: f64) !void {
        const key = try slotKeyAlloc(a, codegen_rev, quant, op_kind, shape_key);
        if (self.best_by_slot.getPtr(key)) |existing| {
            a.free(key);
            if (gain_pct > existing.*) existing.* = gain_pct;
            return;
        }
        errdefer a.free(key);
        try self.best_by_slot.put(a, key, gain_pct);
    }

    fn lookupHiveBest(self: *const Controller, a: Allocator, codegen_rev: []const u8, quant: []const u8, op_kind: []const u8, shape_key: []const u8) !?f64 {
        const key = try slotKeyAlloc(a, codegen_rev, quant, op_kind, shape_key);
        defer a.free(key);
        return self.best_by_slot.get(key);
    }
};

/// Zero-logs HTTP transport: omits UA/cookies/auth, refuses redirects, enforces direct TLS, caps size/timeout.
pub const HttpTransport = struct {
    io: std.Io,

    pub fn transport(self: *HttpTransport) Transport {
        return .{ .ctx = self, .send_fn = sendFn };
    }

    fn sendFn(ctx: *anyopaque, a: Allocator, req: TransportRequest) anyerror!TransportResponse {
        const self: *HttpTransport = @ptrCast(@alignCast(ctx));
        return executeHttp(self.io, a, req);
    }
};

const HttpExchange = struct {
    a: Allocator,
    io: std.Io,
    req: TransportRequest,
    done: std.atomic.Value(bool) = .init(false),
    result: anyerror!TransportResponse = error.NetworkError,

    fn run(x: *HttpExchange) void {
        defer x.done.store(true, .release);
        x.result = x.exchange();
    }

    fn exchange(x: *HttpExchange) !TransportResponse {
        const clean_url = settings_mod.validateEndpointUrl(x.req.url, x.req.allow_loopback_http) catch {
            return error.InvalidEndpoint;
        };
        const uri = std.Uri.parse(clean_url) catch return error.InvalidEndpoint;
        const is_https = std.ascii.eqlIgnoreCase(uri.scheme, "https");
        if (!is_https and !x.req.allow_loopback_http) return error.InvalidEndpoint;

        var client: std.http.Client = .{ .allocator = x.a, .io = x.io };
        // Direct connection only: never read proxy env vars or pool cross-request state.
        client.connection_pool.free_size = 0;
        defer client.deinit();

        var http_req = client.request(x.req.method, uri, .{
            .keep_alive = false,
            .redirect_behavior = .unhandled,
            .headers = .{
                .user_agent = .omit,
                .authorization = .omit,
                .accept_encoding = .{ .override = "identity" },
                .content_type = if (x.req.body != null) .{ .override = "application/json" } else .omit,
            },
            .extra_headers = &.{.{ .name = "accept", .value = "application/json" }},
        }) catch return error.NetworkError;
        defer http_req.deinit();

        if (is_https) {
            const conn = http_req.connection orelse return error.NetworkError;
            if (conn.protocol != .tls or conn.proxied) return error.NetworkError;
        }

        if (x.req.body) |body| {
            http_req.sendBodyComplete(@constCast(body)) catch return error.NetworkError;
        } else {
            http_req.sendBodiless() catch return error.NetworkError;
        }

        var resp = http_req.receiveHead(&.{}) catch return error.NetworkError;
        const status_code: u16 = @backingInt(resp.head.status);
        if (status_code >= 300 and status_code < 400) return error.RedirectRefused;

        const limit = @min(x.req.max_response_bytes, max_response_bytes);
        var transfer: [16 << 10]u8 = undefined;
        const reader = resp.reader(&transfer);
        const body = reader.allocRemaining(x.a, .limited(limit)) catch |err| switch (err) {
            error.StreamTooLong => return error.ResponseTooLarge,
            else => return error.NetworkError,
        };
        return .{ .status = status_code, .body = body };
    }
};

fn executeHttp(io: std.Io, a: Allocator, req: TransportRequest) !TransportResponse {
    // Validate URL synchronously before spawning any network task.
    _ = settings_mod.validateEndpointUrl(req.url, req.allow_loopback_http) catch return error.InvalidEndpoint;

    var ex: HttpExchange = .{ .a = a, .io = io, .req = req };
    const start_ns = std.Io.Clock.awake.now(io).toNanoseconds();
    const timeout_ns: i96 = @as(i96, @intCast(@min(req.timeout_ms, 120_000))) * std.time.ns_per_ms;
    const deadline_ns = start_ns + timeout_ns;

    var future = io.concurrent(HttpExchange.run, .{&ex}) catch return error.NetworkError;
    while (!ex.done.load(.acquire)) {
        if (std.Io.Clock.awake.now(io).toNanoseconds() >= deadline_ns) {
            future.cancel(io);
            if (ex.result) |ok| ok.deinit(a) else |_| {}
            return error.Timeout;
        }
        io.sleep(.fromMilliseconds(10), .awake) catch {
            future.cancel(io);
            if (ex.result) |ok| ok.deinit(a) else |_| {}
            return error.Timeout;
        };
    }
    future.await(io);
    return ex.result;
}
