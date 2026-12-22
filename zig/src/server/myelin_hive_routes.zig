//! Pure-Zig HTTP route dispatcher and bounded JSON codec for the Myelin Hive operator console.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
pub const Role = enum { owner, member, anonymous };
pub const max_body_bytes: usize = 64 * 1024;
pub const max_path_bytes: usize = 256;
pub const max_genome_id_bytes: usize = 64;
pub const max_registry_url_bytes = @import("myelin_hive_registry_url.zig").max_bytes;
pub const max_response_bytes: usize = 512 * 1024;
pub const idle_cadence_min_s: f64 = 2.0;
pub const idle_cadence_max_s: f64 = 600.0;
pub const thermal_budget_min_ms_per_min: f64 = 200.0;
pub const thermal_budget_max_ms_per_min: f64 = 60000.0;
pub const default_idle_cadence_s: f64 = 30.0;
pub const default_thermal_budget_ms_per_min: f64 = 1500.0;
const Route = enum { status, config, tick, sync, publish, verify };
const ConfigError = error{ InvalidConfig, InvalidRegistryUrl };
const Text = struct {
    s: []const u8,
    pub fn jsonStringify(self: Text, jws: *std.json.Stringify) !void {
        try jws.beginWriteRaw();
        if (std.unicode.utf8ValidateSlice(self.s)) {
            try std.json.Stringify.encodeJsonString(self.s, .{}, jws.writer);
        } else {
            try jws.writer.writeAll("\"\\ufffd\"");
        }
        jws.endWriteRaw();
    }
};
fn text(s: []const u8) Text {
    return .{ .s = s };
}
fn writeField(jws: *std.json.Stringify, name: []const u8, value: anytype) !void {
    try jws.objectField(name);
    try jws.write(value);
}
const TextList = struct {
    items: []const []const u8,
    pub fn jsonStringify(self: TextList, jws: *std.json.Stringify) !void {
        try jws.beginArray();
        for (self.items) |item| try jws.write(text(item));
        try jws.endArray();
    }
};
pub const Config = struct {
    registry_url: []const u8 = "",
    auto_pull: bool = false,
    auto_publish: bool = false,
    auto_activate_verified: bool = false,
    idle_cadence_s: f64 = default_idle_cadence_s,
    thermal_budget_ms_per_min: f64 = default_thermal_budget_ms_per_min,
    pub fn jsonStringify(self: Config, jws: *std.json.Stringify) !void {
        try jws.beginObject();
        try writeField(jws, "registry_url", text(self.registry_url));
        try writeField(jws, "auto_pull", self.auto_pull);
        try writeField(jws, "auto_publish", self.auto_publish);
        try writeField(jws, "auto_activate_verified", self.auto_activate_verified);
        try writeField(jws, "idle_cadence_s", self.idle_cadence_s);
        try writeField(jws, "thermal_budget_ms_per_min", self.thermal_budget_ms_per_min);
        try jws.endObject();
    }
};
pub const DaemonStatus = struct {
    running: bool = false,
    ticks: u64 = 0,
    last_tick_ts: i64 = 0,
    last_sync_ts: i64 = 0,
    auto_activated: u64 = 0,
    auto_published: u64 = 0,
    budget_used_ms_last_60s: f64 = 0,
    budget_cap_ms_per_min: f64 = default_thermal_budget_ms_per_min,
    budget_throttled: bool = false,
    last_error: []const u8 = "",
    last_model_key: []const u8 = "",
    pub fn jsonStringify(self: DaemonStatus, jws: *std.json.Stringify) !void {
        try jws.beginObject();
        try writeField(jws, "running", self.running);
        try writeField(jws, "ticks", self.ticks);
        try writeField(jws, "last_tick_ts", self.last_tick_ts);
        try writeField(jws, "last_sync_ts", self.last_sync_ts);
        try writeField(jws, "auto_activated", self.auto_activated);
        try writeField(jws, "auto_published", self.auto_published);
        try writeField(jws, "budget_used_ms_last_60s", self.budget_used_ms_last_60s);
        try writeField(jws, "budget_cap_ms_per_min", self.budget_cap_ms_per_min);
        try writeField(jws, "budget_throttled", self.budget_throttled);
        try writeField(jws, "last_error", text(self.last_error));
        try writeField(jws, "last_model_key", text(self.last_model_key));
        try jws.endObject();
    }
};
pub const Genome = struct {
    genome_id: []const u8 = "",
    published_at: i64 = 0,
    publisher_pubkey: []const u8 = "",
    signed: bool = false,
    dna: []const u8 = "",
    code_sha256: []const u8 = "",
    verifications: u64 = 0,
    source_origin: []const u8 = "local",
    matches_live: bool = false,
    pub fn jsonStringify(self: Genome, jws: *std.json.Stringify) !void {
        try jws.beginObject();
        try writeField(jws, "genome_id", text(self.genome_id));
        try writeField(jws, "published_at", self.published_at);
        try writeField(jws, "publisher_pubkey", text(self.publisher_pubkey));
        try writeField(jws, "signed", self.signed);
        try writeField(jws, "dna", text(self.dna));
        try writeField(jws, "code_sha256", text(self.code_sha256));
        try writeField(jws, "verifications", self.verifications);
        try writeField(jws, "source_origin", text(self.source_origin));
        try writeField(jws, "matches_live", self.matches_live);
        try jws.endObject();
    }
};
pub const Verification = struct {
    ts: i64 = 0,
    genome_id: []const u8 = "",
    target: []const u8 = "",
    outcome: []const u8 = "",
    installed: bool = false,
    bit_exact: bool = false,
    compile_ms: f64 = 0,
    total_ms: f64 = 0,
    gain_pct: f64 = 0,
    tx_id: i64 = 0,
    pub fn jsonStringify(self: Verification, jws: *std.json.Stringify) !void {
        try jws.beginObject();
        try writeField(jws, "ts", self.ts);
        try writeField(jws, "genome_id", text(self.genome_id));
        try writeField(jws, "target", text(self.target));
        try writeField(jws, "outcome", text(self.outcome));
        try writeField(jws, "installed", self.installed);
        try writeField(jws, "bit_exact", self.bit_exact);
        try writeField(jws, "compile_ms", self.compile_ms);
        try writeField(jws, "total_ms", self.total_ms);
        try writeField(jws, "gain_pct", self.gain_pct);
        try writeField(jws, "tx_id", self.tx_id);
        try jws.endObject();
    }
};
pub const Snapshot = struct {
    enabled: bool = false,
    message: []const u8 = "",
    publisher_pubkey: []const u8 = "",
    pinned_publishers: []const []const u8 = &.{},
    config: Config = .{},
    daemon: DaemonStatus = .{},
    peers_connected: usize = 0,
    genomes: []const Genome = &.{},
    recent_verifications: []const Verification = &.{},
};
pub const ConfigPatch = struct {
    registry_url: ?[]const u8 = null,
    auto_pull: ?bool = null,
    auto_publish: ?bool = null,
    auto_activate_verified: ?bool = null,
    idle_cadence_s: ?f64 = null,
    thermal_budget_ms_per_min: ?f64 = null,
};
pub const PublishSpec = struct { shape_id: u32 = 0, open_id: u32 = 0, all: bool = false };
pub const TickResult = struct {
    ok: bool = true,
    error_message: []const u8 = "",
    skipped: []const u8 = "",
    idle: bool = false,
    chip: []const u8 = "",
    backend: []const u8 = "",
    auto_activated: []const []const u8 = &.{},
    auto_published: []const []const u8 = &.{},
    budget_throttled: bool = false,
    budget_used_ms: f64 = 0,
    pub fn jsonStringify(self: TickResult, jws: *std.json.Stringify) !void {
        try jws.beginObject();
        try writeField(jws, "ok", self.ok);
        if (self.error_message.len > 0) try writeField(jws, "error", text(self.error_message));
        if (self.skipped.len > 0) try writeField(jws, "skipped", text(self.skipped));
        try writeField(jws, "idle", self.idle);
        try writeField(jws, "chip", text(self.chip));
        try writeField(jws, "backend", text(self.backend));
        try writeField(jws, "auto_activated", TextList{ .items = self.auto_activated });
        try writeField(jws, "auto_published", TextList{ .items = self.auto_published });
        try writeField(jws, "budget_throttled", self.budget_throttled);
        try writeField(jws, "budget_used_ms", self.budget_used_ms);
        try jws.endObject();
    }
};
pub const SyncResult = struct {
    ok: bool = true,
    error_message: []const u8 = "",
    imported: u64 = 0,
    rejected_tampered: u64 = 0,
    sources_checked: []const []const u8 = &.{},
    pub fn jsonStringify(self: SyncResult, jws: *std.json.Stringify) !void {
        try jws.beginObject();
        try writeField(jws, "ok", self.ok);
        if (self.error_message.len > 0) try writeField(jws, "error", text(self.error_message));
        try writeField(jws, "imported", self.imported);
        try writeField(jws, "rejected_tampered", self.rejected_tampered);
        try writeField(jws, "sources_checked", TextList{ .items = self.sources_checked });
        try jws.endObject();
    }
};
pub const PublishResult = struct {
    ok: bool = true,
    error_message: []const u8 = "",
    published_count: u64 = 0,
    genome_id: []const u8 = "",
    pub fn jsonStringify(self: PublishResult, jws: *std.json.Stringify) !void {
        try jws.beginObject();
        try writeField(jws, "ok", self.ok);
        if (self.error_message.len > 0) try writeField(jws, "error", text(self.error_message));
        try writeField(jws, "published_count", self.published_count);
        try writeField(jws, "genome_id", text(self.genome_id));
        try jws.endObject();
    }
};
pub const VerifyResult = struct {
    ok: bool = true,
    error_message: []const u8 = "",
    verification: ?Verification = null,
    pub fn jsonStringify(self: VerifyResult, jws: *std.json.Stringify) !void {
        try jws.beginObject();
        try writeField(jws, "ok", self.ok);
        if (self.error_message.len > 0) try writeField(jws, "error", text(self.error_message));
        if (self.verification) |v| try writeField(jws, "verification", v);
        try jws.endObject();
    }
};
pub const VTable = struct {
    snapshot: *const fn (ctx: *anyopaque) Snapshot,
    configure: *const fn (ctx: *anyopaque, patch: ConfigPatch) anyerror!void,
    tick: *const fn (ctx: *anyopaque, force_sync: bool) anyerror!TickResult,
    sync: *const fn (ctx: *anyopaque, chip: []const u8, backend: []const u8) anyerror!SyncResult,
    publish: *const fn (ctx: *anyopaque, spec: PublishSpec) anyerror!PublishResult,
    verify: *const fn (ctx: *anyopaque, genome_id: []const u8, force_if_exact: bool) anyerror!VerifyResult,
};
pub const Handler = struct { ctx: *anyopaque, vtable: *const VTable };
pub const Request = struct {
    method: []const u8,
    path: []const u8,
    role: Role = .anonymous,
    auth_enabled: bool = false,
    body: []const u8 = "",
};
pub const Response = struct {
    status: u16,
    body: []u8,
    pub fn deinit(self: *Response, gpa: Allocator) void {
        gpa.free(self.body);
        self.* = .{ .status = 0, .body = @constCast(&[_]u8{}) };
    }
};
const StatusWire = struct {
    snap: Snapshot,
    redact: bool,
    pub fn jsonStringify(self: StatusWire, jws: *std.json.Stringify) !void {
        const s = self.snap;
        var daemon = s.daemon;
        var config = s.config;
        if (self.redact) {
            daemon.last_error = "";
            daemon.last_model_key = "";
            config.registry_url = "";
        }
        var matched: usize = 0;
        for (s.genomes) |g| matched += @intFromBool(g.matches_live);
        try jws.beginObject();
        try writeField(jws, "enabled", s.enabled);
        try writeField(jws, "message", text(if (self.redact) "" else s.message));
        try writeField(jws, "publisher_pubkey", text(s.publisher_pubkey));
        try writeField(jws, "pinned_publishers", TextList{ .items = s.pinned_publishers });
        try writeField(jws, "config", config);
        try writeField(jws, "daemon", daemon);
        try writeField(jws, "peers_connected", s.peers_connected);
        try writeField(jws, "total_genomes", s.genomes.len);
        try writeField(jws, "matched_genomes", matched);
        try writeField(jws, "genomes", s.genomes);
        try writeField(jws, "recent_verifications", if (self.redact) &.{} else s.recent_verifications);
        try jws.endObject();
    }
};
const ErrorWire = struct { ok: bool, @"error": Text };
fn encode(gpa: Allocator, status: u16, payload: anytype) Allocator.Error!Response {
    const buffer = try gpa.alloc(u8, max_response_bytes);
    defer gpa.free(buffer);
    var writer = std.Io.Writer.fixed(buffer);
    std.json.Stringify.value(payload, .{}, &writer) catch return errorResponse(gpa, 500, "response_too_large");
    return .{ .status = status, .body = try gpa.dupe(u8, writer.buffered()) };
}
fn errorResponse(gpa: Allocator, status: u16, message: []const u8) Allocator.Error!Response {
    const body = try std.json.Stringify.valueAlloc(gpa, ErrorWire{ .ok = false, .@"error" = text(message) }, .{});
    return .{ .status = status, .body = body };
}
pub fn dispatch(gpa: Allocator, handler: Handler, req: Request) Allocator.Error!Response {
    var pbuf: [max_path_bytes]u8 = undefined;
    const path = normalizePath(req.path, &pbuf) orelse return errorResponse(gpa, 400, "invalid_path");
    const route = routeOf(path) orelse return errorResponse(gpa, 404, "not_found");
    const want = if (route == .status) "GET" else "POST";
    if (!std.mem.eql(u8, req.method, want)) return errorResponse(gpa, 405, "method_not_allowed");
    if (route == .status) {
        const redact = req.auth_enabled and req.role != .owner;
        return encode(gpa, 200, StatusWire{ .snap = handler.vtable.snapshot(handler.ctx), .redact = redact });
    }
    if (req.role != .owner) return errorResponse(gpa, 403, "owner_required");
    if (req.body.len > max_body_bytes) return errorResponse(gpa, 413, "body_too_large");
    if (!handler.vtable.snapshot(handler.ctx).enabled) return errorResponse(gpa, 409, "hive_disabled");
    return mutation(gpa, handler, route, req.body);
}
fn mutation(gpa: Allocator, handler: Handler, route: Route, body: []const u8) Allocator.Error!Response {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const root: Value = if (body.len == 0)
        .{ .object = std.json.ObjectMap.empty }
    else blk: {
        if (!try validJson(a, body)) return errorResponse(gpa, 400, "invalid_json");
        break :blk std.json.parseFromSliceLeaky(Value, a, body, .{ .parse_numbers = true }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return errorResponse(gpa, 400, "invalid_json"),
        };
    };
    if (root != .object) return errorResponse(gpa, 400, "expected_object");
    const obj = root.object;
    switch (route) {
        .status => unreachable,
        .config => {
            const patch = parseConfigPatch(obj) catch |err| return switch (err) {
                error.InvalidRegistryUrl => errorResponse(gpa, 400, "invalid_registry_url"),
                error.InvalidConfig => errorResponse(gpa, 400, "invalid_config"),
            };
            handler.vtable.configure(handler.ctx, patch) catch return errorResponse(gpa, 500, "internal_error");
            return encode(gpa, 200, StatusWire{ .snap = handler.vtable.snapshot(handler.ctx), .redact = false });
        },
        .tick => {
            const force = fieldBool(obj, "force_sync", false) catch return errorResponse(gpa, 400, "invalid_request");
            const result = handler.vtable.tick(handler.ctx, force) catch return errorResponse(gpa, 500, "internal_error");
            return encode(gpa, 200, result);
        },
        .sync => {
            const chip = fieldString(obj, "chip", "") catch return errorResponse(gpa, 400, "invalid_request");
            const backend = fieldString(obj, "backend", "") catch return errorResponse(gpa, 400, "invalid_request");
            const result = handler.vtable.sync(handler.ctx, chip, backend) catch return errorResponse(gpa, 500, "internal_error");
            return encode(gpa, 200, result);
        },
        .publish => {
            const all = fieldBool(obj, "all", false) catch return errorResponse(gpa, 400, "invalid_request");
            var spec = PublishSpec{ .all = all };
            if (!all) {
                const sid = fieldKernelId(obj, "shape_id") catch return errorResponse(gpa, 200, "shape_id and open_id must be whole numbers");
                const oid = fieldKernelId(obj, "open_id") catch return errorResponse(gpa, 200, "shape_id and open_id must be whole numbers");
                spec.shape_id = sid;
                spec.open_id = oid;
                if (sid == 0 and oid == 0) return errorResponse(gpa, 200, "expected shape_id, open_id, or all=true");
            }
            const result = handler.vtable.publish(handler.ctx, spec) catch return errorResponse(gpa, 500, "internal_error");
            return encode(gpa, 200, result);
        },
        .verify => {
            const id = fieldString(obj, "genome_id", "") catch return errorResponse(gpa, 400, "invalid_genome_id");
            if (id.len == 0) return errorResponse(gpa, 400, "missing_genome_id");
            if (!validGenomeId(id)) return errorResponse(gpa, 400, "invalid_genome_id");
            const force = fieldBool(obj, "force_if_exact", false) catch return errorResponse(gpa, 400, "invalid_request");
            const result = handler.vtable.verify(handler.ctx, id, force) catch return errorResponse(gpa, 500, "internal_error");
            return encode(gpa, 200, result);
        },
    }
}
fn validJson(a: Allocator, s: []const u8) Allocator.Error!bool {
    var sc = std.json.Scanner.initCompleteInput(a, s);
    defer sc.deinit();
    var depth: usize = 0;
    var values: usize = 0;
    while (true) {
        const tok = sc.next() catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return false,
        };
        switch (tok) {
            .end_of_document => return depth == 0 and values == 1,
            .object_begin, .array_begin => {
                if (depth == 0) values += 1;
                depth += 1;
            },
            .object_end, .array_end => {
                if (depth == 0) return false;
                depth -= 1;
            },
            else => if (depth == 0) {
                values += 1;
            },
        }
    }
}

fn normalizePath(raw: []const u8, buf: *[max_path_bytes]u8) ?[]const u8 {
    if (raw.len == 0 or raw.len > buf.len or raw[0] != '/') return null;
    for (raw) |c| if (c == 0 or c < 0x20 or c == 0x7f or c == '\\') return null;
    var end = std.mem.indexOfScalar(u8, raw, '?') orelse raw.len;
    if (std.mem.indexOf(u8, raw[0..end], "..") != null or
        std.mem.indexOfScalar(u8, raw[0..end], '%') != null or
        std.mem.indexOfScalar(u8, raw, '#') != null) return null;
    while (end > 1 and raw[end - 1] == '/') end -= 1;
    var n: usize = 0;
    var prev_slash = false;
    for (raw[0..end]) |c| {
        if (c == '/') {
            if (prev_slash) continue;
            prev_slash = true;
        } else prev_slash = false;
        buf[n] = c;
        n += 1;
    }
    return buf[0..n];
}
fn routeOf(raw: []const u8) ?Route {
    var alias: [max_path_bytes]u8 = undefined;
    const path = if (std.mem.startsWith(u8, raw, "/api/myelin/hive/"))
        std.fmt.bufPrint(&alias, "/v1{s}", .{raw[4..]}) catch return null
    else
        raw;
    const routes = [_]struct { []const u8, Route }{
        .{ "/v1/myelin/hive/status", .status },
        .{ "/v1/myelin/hive/config", .config },
        .{ "/v1/myelin/hive/tick", .tick },
        .{ "/v1/myelin/hive/sync", .sync },
        .{ "/v1/myelin/hive/publish", .publish },
        .{ "/v1/myelin/hive/verify", .verify },
    };
    for (routes) |r| if (std.mem.eql(u8, path, r[0])) return r[1];
    return null;
}
fn fieldBool(obj: std.json.ObjectMap, key: []const u8, default: bool) !bool {
    const v = obj.get(key) orelse return default;
    return if (v == .bool) v.bool else error.InvalidRequest;
}
fn fieldString(obj: std.json.ObjectMap, key: []const u8, default: []const u8) ![]const u8 {
    const v = obj.get(key) orelse return default;
    return if (v == .string) v.string else error.InvalidRequest;
}
fn fieldKernelId(obj: std.json.ObjectMap, key: []const u8) !u32 {
    const v = obj.get(key) orelse return 0;
    return switch (v) {
        .null => 0,
        .bool => |b| if (b) error.InvalidId else 0,
        .integer => |i| if (i < 0 or i > @as(i64, std.math.maxInt(u32))) error.InvalidId else @intCast(i),
        .float => |f| blk: {
            if (!std.math.isFinite(f) or f < 0 or f > @as(f64, @floatFromInt(std.math.maxInt(u32))) or @floor(f) != f) return error.InvalidId;
            break :blk @intFromFloat(f);
        },
        .string => |s| std.fmt.parseInt(u32, s, 10) catch error.InvalidId,
        else => error.InvalidId,
    };
}
fn parseConfigPatch(obj: std.json.ObjectMap) ConfigError!ConfigPatch {
    var patch = ConfigPatch{};
    if (obj.get("auto_pull")) |v| patch.auto_pull = try patchBool(v);
    if (obj.get("auto_publish")) |v| patch.auto_publish = try patchBool(v);
    if (obj.get("auto_activate_verified")) |v| patch.auto_activate_verified = try patchBool(v);
    if (obj.get("idle_cadence_s")) |v| patch.idle_cadence_s = clampCadence(try finiteNumber(v));
    if (obj.get("thermal_budget_ms_per_min")) |v| patch.thermal_budget_ms_per_min = clampThermalBudget(try finiteNumber(v));
    if (obj.get("registry_url")) |v| {
        if (v != .string) return error.InvalidConfig;
        if (v.string.len > max_registry_url_bytes) return error.InvalidRegistryUrl;
        const url = std.mem.trimEnd(u8, v.string, "/");
        if (!registryUrlAllowed(url)) return error.InvalidRegistryUrl;
        patch.registry_url = url;
    }
    return patch;
}
fn patchBool(v: Value) ConfigError!bool {
    return if (v == .bool) v.bool else error.InvalidConfig;
}
fn finiteNumber(v: Value) ConfigError!f64 {
    const n: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return error.InvalidConfig,
    };
    if (!std.math.isFinite(n)) return error.InvalidConfig;
    return n;
}
pub fn clampCadence(value: f64) f64 {
    return std.math.clamp(value, idle_cadence_min_s, idle_cadence_max_s);
}
pub fn clampThermalBudget(value: f64) f64 {
    return std.math.clamp(value, thermal_budget_min_ms_per_min, thermal_budget_max_ms_per_min);
}
pub fn validGenomeId(id: []const u8) bool {
    if (id.len == 0 or id.len > max_genome_id_bytes) return false;
    for (id) |c| if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-')) return false;
    return true;
}
pub const registryUrlAllowed = @import("myelin_hive_registry_url.zig").allowed;
