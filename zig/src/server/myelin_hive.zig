//! Server-side Myelin Hive status projection and `POST /v1/myelin/hive/sync` route.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const hive_settings = core.myelin_hive_settings;
const hive_schema = core.myelin_hive_schema;
const hive_sync = core.myelin_hive_sync;
const http_body = @import("http_body.zig");
const keyless_local = @import("keyless_local.zig");
const routes = @import("routes.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

/// Per-server Myelin Hive runtime state (read-only status tracking + testable overrides).
pub const State = struct {
    config_path_override: ?[]const u8 = null,
    chip_sku_override: ?[]const u8 = null,
    hub_offline_override: ?bool = null,
    transport_override: ?hive_sync.Transport = null,
    pinned_pub_key: [32]u8 = hive_sync.default_pinned_pub_key,
    allow_loopback_http: bool = false,
    last_revision: std.atomic.Value(u64) = .init(0),
    sync_count: std.atomic.Value(u64) = .init(0),
};

/// Returns the live read-only Hive status snapshot for `GET /v1/myelin/status`.
pub fn statusSnapshot(srv: *const Server, a: Allocator) hive_sync.StatusView {
    const hub_offline = srv.myelin_hive.hub_offline_override orelse hive_settings.isHubOfflineProcess();
    var loaded = loadServerSettings(srv, a);
    defer loaded.deinit(a);
    return .{
        .mode = loaded.settings.mode,
        .effective_mode = hive_settings.effectiveMode(loaded.settings.mode, srv.config.confidential, hub_offline),
        .interval_minutes = hive_settings.clampInterval(loaded.settings.interval_minutes),
        .last_revision = srv.myelin_hive.last_revision.load(.acquire),
        .zero_logs = true,
        .sync_count = srv.myelin_hive.sync_count.load(.acquire),
    };
}

/// Ensures `GET /v1/myelin/status` JSON includes the live read-only `"hive"` object.
pub fn injectHiveBlock(srv: *const Server, a: Allocator, raw_json: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, raw_json, "\"hive\":") != null) return a.dupe(u8, raw_json);
    const trimmed = std.mem.trimEnd(u8, raw_json, " \t\r\n");
    if (trimmed.len < 2 or trimmed[0] != '{' or trimmed[trimmed.len - 1] != '}') {
        return a.dupe(u8, raw_json);
    }
    const view = statusSnapshot(srv, a);
    const is_empty_obj = std.mem.trim(u8, trimmed[1 .. trimmed.len - 1], " \t\r\n").len == 0;
    const prefix = trimmed[0 .. trimmed.len - 1];
    return std.fmt.allocPrint(
        a,
        "{s}{s}\"hive\":{{\"mode\":\"{s}\",\"effective_mode\":\"{s}\",\"interval_minutes\":{d},\"last_revision\":{d},\"zero_logs\":{}}}}}",
        .{
            prefix,
            if (is_empty_obj) "" else ",",
            view.mode.name(),
            view.effective_mode.name(),
            view.interval_minutes,
            view.last_revision,
            view.zero_logs,
        },
    );
}

/// `POST /v1/myelin/hive/sync`: explicit opt-in Hive sync trigger with auth and fail-closed safety gates.
pub fn syncRoute(srv: *Server, conn: *Conn, a: Allocator) void {
    const body = http_body.read(conn, a, http_body.limit) catch {
        conn.close = true;
        conn.sendJson(500, "{\"error\":\"out of memory\"}");
        return;
    };
    switch (body) {
        .ok => {},
        .refused => |msg| {
            conn.sendError(a, 400, msg, null) catch {};
            return;
        },
    }
    if (srv.draining.load(.seq_cst)) return routes.sendDraining(conn, "{\"status\":\"draining\"}");

    // Respect API key auth when configured; require loopback on keyless servers.
    if (conn.auth_enabled) {
        if (!conn.key_scopes.admin) {
            return conn.sendJson(403, "{\"error\":{\"code\":\"admin_required\",\"message\":\"triggering a Myelin Hive sync needs an admin key\"}}");
        }
    } else if (!keyless_local.allows(srv, conn)) {
        return keyless_local.refuse(conn, a, "trigger a Myelin Hive sync", false);
    }

    if (srv.engine.myelinApi() == null) {
        return conn.sendJson(501, "{\"error\":{\"code\":\"myelin_disabled\",\"message\":\"Start tensorfold serve with --myelin to use Myelin Hive routes.\"},\"zero_logs\":true}");
    }
    if (srv.config.confidential) {
        return conn.sendJson(409, "{\"error\":{\"code\":\"hive_confidential_blocked\",\"message\":\"Myelin Hive is disabled under --confidential.\"},\"zero_logs\":true}");
    }

    const hub_offline = srv.myelin_hive.hub_offline_override orelse hive_settings.isHubOfflineProcess();
    if (hub_offline) {
        return conn.sendJson(409, "{\"error\":{\"code\":\"hive_offline_blocked\",\"message\":\"Myelin Hive is disabled while HF_HUB_OFFLINE is set.\"},\"zero_logs\":true}");
    }

    var loaded = loadServerSettings(srv, a);
    defer loaded.deinit(a);
    if (loaded.settings.mode == .off) {
        return conn.sendJson(409, "{\"error\":{\"code\":\"hive_mode_off\",\"message\":\"Myelin Hive is off by default (both fetch and push). Opt in with `tensorfold settings hive fetch` or `tensorfold settings hive contribute`.\"},\"zero_logs\":true}");
    }

    const chip_sku = srv.myelin_hive.chip_sku_override orelse defaultServerChipSku();
    var cloned: hive_settings.Settings = .{
        .mode = loaded.settings.mode,
        .interval_minutes = loaded.settings.interval_minutes,
    };
    cloned.setEndpoint(a, loaded.settings.endpoint, srv.myelin_hive.allow_loopback_http) catch {
        return conn.sendJson(409, "{\"error\":{\"code\":\"hive_invalid_endpoint\",\"message\":\"Invalid Myelin Hive endpoint configuration.\"},\"zero_logs\":true}");
    };

    var ctrl = hive_sync.Controller.init(
        chip_sku,
        cloned,
        srv.config.confidential,
        hub_offline,
        srv.myelin_hive.pinned_pub_key,
    ) catch {
        cloned.deinit(a);
        return conn.sendJson(500, "{\"error\":{\"code\":\"hive_init_failed\",\"message\":\"Invalid Hive controller parameters.\"},\"zero_logs\":true}");
    };
    ctrl.allow_loopback_http = srv.myelin_hive.allow_loopback_http;
    ctrl.last_seen_revision = srv.myelin_hive.last_revision.load(.acquire);
    defer ctrl.deinit(a);

    var http_tr: hive_sync.HttpTransport = .{ .io = srv.io };
    const tr = srv.myelin_hive.transport_override orelse http_tr.transport();
    const now_ms: i64 = @intCast(@divTrunc(std.Io.Clock.real.now(srv.io).toNanoseconds(), std.time.ns_per_ms));

    const res = ctrl.forceSyncNow(a, now_ms, tr, null, &.{}) catch |err| {
        const msg = std.fmt.allocPrint(
            a,
            "{{\"ok\":false,\"error\":{{\"code\":\"hive_sync_failed\",\"reason\":\"{s}\"}},\"zero_logs\":true}}",
            .{@errorName(err)},
        ) catch return conn.sendJson(502, "{\"ok\":false,\"error\":\"hive_sync_failed\",\"zero_logs\":true}");
        return conn.sendJson(502, msg);
    };

    _ = srv.myelin_hive.last_revision.fetchMax(res.manifest_revision, .acq_rel);
    _ = srv.myelin_hive.sync_count.fetchAdd(1, .acq_rel);

    const out = std.fmt.allocPrint(
        a,
        "{{\"ok\":true,\"mode\":\"{s}\",\"interval_minutes\":{d},\"last_revision\":{d},\"winners_seen\":{d},\"zero_logs\":true}}",
        .{ res.effective_mode.name(), hive_settings.clampInterval(loaded.settings.interval_minutes), res.manifest_revision, res.winners_seen },
    ) catch return conn.sendJson(500, "{\"error\":\"out of memory\"}");
    conn.sendJson(200, out);
}

fn loadServerSettings(srv: *const Server, a: Allocator) hive_settings.LoadResult {
    const owned_path: ?[]u8 = if (srv.myelin_hive.config_path_override == null)
        hive_settings.defaultConfigPathProcess(a) catch null
    else
        null;
    defer if (owned_path) |p| a.free(p);
    const path = srv.myelin_hive.config_path_override orelse (owned_path orelse return .{ .settings = .{}, .status = .not_found });
    return hive_settings.loadWithOptions(a, srv.io, path, srv.myelin_hive.allow_loopback_http);
}

fn defaultServerChipSku() []const u8 {
    return switch (builtin.os.tag) {
        .macos => "apple-silicon",
        .linux => if (builtin.cpu.arch == .aarch64) "linux-aarch64" else "linux-x86_64",
        .windows => "windows-x86_64",
        else => "generic-host",
    };
}
