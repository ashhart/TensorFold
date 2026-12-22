const std = @import("std");
const routes = @import("myelin_hive_routes.zig");
const t = std.testing;
const Allocator = std.mem.Allocator;

pub const Fake = struct {
    enabled: bool = true,
    config: routes.Config = .{},
    message: []const u8 = "ready",
    publisher_pubkey: []const u8 = "publisher",
    pinned: [1][]const u8 = .{"pinned-key"},
    daemon: routes.DaemonStatus = .{
        .running = true,
        .ticks = 2,
        .last_tick_ts = 10,
        .last_sync_ts = 9,
        .auto_activated = 3,
        .auto_published = 4,
        .budget_used_ms_last_60s = 12.5,
        .budget_cap_ms_per_min = 1500,
        .budget_throttled = false,
        .last_error = "internal secret",
        .last_model_key = "m",
    },
    genomes: [1]routes.Genome = .{.{
        .genome_id = "g1",
        .published_at = 100,
        .publisher_pubkey = "publisher",
        .signed = true,
        .dna = "dna",
        .code_sha256 = "sha",
        .verifications = 1,
        .source_origin = "local",
        .matches_live = true,
    }},
    verifications: [1]routes.Verification = .{.{
        .ts = 5,
        .genome_id = "g1",
        .target = "matmul",
        .outcome = "ok",
        .installed = true,
        .bit_exact = true,
        .compile_ms = 1.5,
        .total_ms = 2.5,
        .gain_pct = 3.5,
        .tx_id = 9,
    }},
    url_buf: [routes.max_registry_url_bytes]u8 = undefined,
    configured: bool = false,
    fail: bool = false,
    tick_calls: u32 = 0,
    tick_force: bool = false,
    sync_calls: u32 = 0,
    sync_buf: [routes.max_body_bytes]u8 = undefined,
    sync_chip: []const u8 = "",
    sync_backend: []const u8 = "",
    publish_calls: u32 = 0,
    publish_spec: routes.PublishSpec = .{},
    verify_calls: u32 = 0,
    verify_force: bool = false,
    verify_buf: [routes.max_genome_id_bytes]u8 = undefined,
    verify_id: []const u8 = "",

    pub fn handler(self: *Fake) routes.Handler {
        return .{ .ctx = self, .vtable = &vtable };
    }
    fn snapshot(ctx: *anyopaque) routes.Snapshot {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        return .{
            .enabled = f.enabled,
            .message = f.message,
            .publisher_pubkey = f.publisher_pubkey,
            .pinned_publishers = f.pinned[0..],
            .config = f.config,
            .daemon = f.daemon,
            .peers_connected = 2,
            .genomes = f.genomes[0..],
            .recent_verifications = f.verifications[0..],
        };
    }
    fn configure(ctx: *anyopaque, patch: routes.ConfigPatch) anyerror!void {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        if (f.fail) return error.PrivateBackendDetail;
        if (patch.registry_url) |url| {
            @memcpy(f.url_buf[0..url.len], url);
            f.config.registry_url = f.url_buf[0..url.len];
        }
        if (patch.auto_pull) |v| f.config.auto_pull = v;
        if (patch.auto_publish) |v| f.config.auto_publish = v;
        if (patch.auto_activate_verified) |v| f.config.auto_activate_verified = v;
        if (patch.idle_cadence_s) |v| f.config.idle_cadence_s = v;
        if (patch.thermal_budget_ms_per_min) |v| f.config.thermal_budget_ms_per_min = v;
        f.configured = true;
    }
    fn tick(ctx: *anyopaque, force: bool) anyerror!routes.TickResult {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        if (f.fail) return error.PrivateBackendDetail;
        f.tick_calls += 1;
        f.tick_force = force;
        return .{ .ok = true, .idle = !force, .chip = "metal", .backend = "metal", .auto_activated = &.{"g1"}, .auto_published = &.{"g2"}, .budget_used_ms = 4.5 };
    }
    fn sync(ctx: *anyopaque, chip: []const u8, backend: []const u8) anyerror!routes.SyncResult {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        if (f.fail) return error.PrivateBackendDetail;
        f.sync_calls += 1;
        @memcpy(f.sync_buf[0..chip.len], chip);
        @memcpy(f.sync_buf[chip.len..][0..backend.len], backend);
        f.sync_chip = f.sync_buf[0..chip.len];
        f.sync_backend = f.sync_buf[chip.len..][0..backend.len];
        return .{ .ok = true, .imported = 2, .rejected_tampered = 1, .sources_checked = &.{ "peer:a", "registry:b" } };
    }
    fn publish(ctx: *anyopaque, spec: routes.PublishSpec) anyerror!routes.PublishResult {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        if (f.fail) return error.PrivateBackendDetail;
        f.publish_calls += 1;
        f.publish_spec = spec;
        return .{ .ok = true, .published_count = 1, .genome_id = "gen-1" };
    }
    fn verify(ctx: *anyopaque, genome_id: []const u8, force: bool) anyerror!routes.VerifyResult {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        if (f.fail) return error.PrivateBackendDetail;
        f.verify_calls += 1;
        f.verify_force = force;
        @memcpy(f.verify_buf[0..genome_id.len], genome_id);
        f.verify_id = f.verify_buf[0..genome_id.len];
        return .{ .ok = true, .verification = .{ .genome_id = genome_id, .outcome = "verified", .installed = true, .bit_exact = true, .total_ms = 7.5, .gain_pct = 12.5, .tx_id = 3 } };
    }
    const vtable: routes.VTable = .{ .snapshot = snapshot, .configure = configure, .tick = tick, .sync = sync, .publish = publish, .verify = verify };
};

pub const Answer = struct { status: u16, body: []u8 };

pub fn call(fake: *Fake, a: Allocator, req: routes.Request) !Answer {
    var resp = try routes.dispatch(a, fake.handler(), req);
    const status = resp.status;
    const body = try a.dupe(u8, resp.body);
    resp.deinit(a);
    return .{ .status = status, .body = body };
}

pub fn parse(a: Allocator, body: []const u8) !std.json.Value {
    return std.json.parseFromSliceLeaky(std.json.Value, a, body, .{});
}

pub fn field(v: std.json.Value, key: []const u8) !std.json.Value {
    if (v != .object) return error.NotObject;
    return v.object.get(key) orelse error.MissingField;
}

pub fn str(v: std.json.Value) ![]const u8 {
    return if (v == .string) v.string else error.NotString;
}

pub fn num(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => error.NotNumber,
    };
}

pub fn expectErrorBody(ans: Answer, status: u16, message: []const u8) !void {
    try t.expectEqual(status, ans.status);
    const want = try std.fmt.allocPrint(t.allocator, "{{\"ok\":false,\"error\":\"{s}\"}}", .{message});
    defer t.allocator.free(want);
    try t.expectEqualStrings(want, ans.body);
}
