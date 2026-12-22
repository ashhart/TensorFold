//! Live router wiring tests for auto_router_policy, exact/404 preservation, and pinned LRU hot-swap.
const std = @import("std");
const cli = @import("../cli.zig");
const listener_mod = @import("../listener.zig");
const fake = @import("../benchmark_fake.zig");
const policy_mod = @import("../auto_router_policy.zig");
const tc = @import("test_child.zig");
const catalog = @import("catalog.zig");
const config = @import("config.zig");
const pool_mod = @import("pool.zig");
const front = @import("front.zig");
const t = std.testing;

const ModelCase = struct {
    id: []const u8,
    aliases: []const []const u8 = &.{},
    capabilities: policy_mod.CapabilitySet = .empty,
    priority: i32 = 0,
    floor: ?u64 = null,
    pinned: bool = false,
    reply_json: []const u8,
};

const RouterHarness = struct {
    arena: std.heap.ArenaAllocator = .init(t.allocator),
    tmp: std.testing.TmpDir = undefined,
    children: std.ArrayList(tc.Child) = .empty,
    pool: *pool_mod.Pool = undefined,
    front: *front.Front = undefined,
    lis: listener_mod.Listener = undefined,
    stop: std.atomic.Value(bool) = .init(false),
    accept: ?std.Thread = null,

    fn start(h: *RouterHarness, cases: []const ModelCase, options: pool_mod.Options) !void {
        const a = h.arena.allocator();
        h.tmp = std.testing.tmpDir(.{});
        var entries: std.ArrayList(catalog.Entry) = .empty;
        for (cases) |c| {
            const reply = try fake.jsonReply(a, "200 OK", c.reply_json);
            const route: fake.Route = .{ .method = "POST", .path = "/v1/chat/completions", .replies = try a.dupe([]const fake.Write, &.{reply}) };
            const child = try tc.start(a, c.id, c.aliases, &.{route});
            try h.children.append(a, child);
            var entry = child.entry;
            entry.capabilities = c.capabilities;
            entry.priority = c.priority;
            entry.floor = c.floor;
            entry.pinned = c.pinned;
            try entries.append(a, entry);
        }
        h.pool = try tc.pool(a, &h.tmp, entries.items, options);
        h.front = try a.create(front.Front);
        h.front.* = .{ .gpa = t.allocator, .io = t.io, .pool = h.pool, .entries = h.pool.entries, .keys = null, .version = "0.0.0-test" };
        h.lis = try listener_mod.Listener.open(.{ .ip4 = .loopback(0) });
        h.accept = try std.Thread.spawn(.{}, front.Front.serve, .{ h.front, h.lis, &h.stop });
    }

    fn deinit(h: *RouterHarness) void {
        h.stop.store(true, .release);
        if (h.accept) |th| th.join();
        var waited: u32 = 0;
        while (h.front.open.load(.acquire) > 0 and waited < 500) : (waited += 1) fake.nap(10);
        h.pool.stopAll();
        h.pool.deinit();
        h.lis.close();
        for (h.children.items) |c| c.server.stop();
        h.tmp.cleanup();
        h.arena.deinit();
    }

    fn postChat(h: *RouterHarness, body: []const u8) ![]const u8 {
        const a = h.arena.allocator();
        return tc.exchangeWith(a, h.lis.port(), try tc.post(a, "/v1/chat/completions", body, ""));
    }
};

test "serve --router: config parses capabilities, priority, and pinned and refuses bad values" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const models = try config.parse(a, "router.toml",
        \\[[models]]
        \\id = "coder"
        \\model = "org/coder"
        \\capabilities = ["coding", "fast"]
        \\priority = 10
        \\pinned = true
    , &u);
    try t.expectEqual(@as(usize, 1), models.len);
    try t.expect(models[0].capabilities.contains(.coding));
    try t.expect(models[0].capabilities.contains(.fast));
    try t.expectEqual(@as(i32, 10), models[0].priority);
    try t.expect(models[0].pinned);

    var bad_u: cli.Usage = .{};
    try t.expectError(error.Usage, config.parse(a, "router.toml",
        \\[[models]]
        \\id = "bad"
        \\model = "org/bad"
        \\capabilities = ["telepathy"]
    , &bad_u));
    try t.expect(std.mem.indexOf(u8, bad_u.message, "unknown capability") != null);
}

test "serve --router: live HTTP capability intents route while exact, padded, whitespace, and empty strings preserve 404" {
    var h: RouterHarness = .{};
    const coding_caps = policy_mod.CapabilitySet.initMany(&.{.coding});
    const fast_caps = policy_mod.CapabilitySet.initMany(&.{.fast});
    try h.start(&.{
        .{ .id = "coder-hi", .aliases = &.{"c-hi"}, .capabilities = coding_caps, .priority = 20, .reply_json = "{\"id\": \"coder-hi\"}" },
        .{ .id = "coder-lo", .capabilities = coding_caps, .priority = 5, .reply_json = "{\"id\": \"coder-lo\"}" },
        .{ .id = "fast-one", .capabilities = fast_caps, .priority = 10, .reply_json = "{\"id\": \"fast-one\"}" },
    }, .{ .max_loaded = 3, .busy_wait_s = 5, .log_dir = "" });
    defer h.deinit();

    // Explicit opt-in capability intents and exact id/alias resolve cleanly.
    const r1 = try h.postChat("{\"model\": \"auto:coding\"}");
    try t.expectEqual(@as(u16, 200), tc.status(r1));
    try t.expect(std.mem.indexOf(u8, tc.bodyOf(r1), "coder-hi") != null);

    const r2 = try h.postChat("{\"model\": \"fast\"}");
    try t.expectEqual(@as(u16, 200), tc.status(r2));
    try t.expect(std.mem.indexOf(u8, tc.bodyOf(r2), "fast-one") != null);

    const r3 = try h.postChat("{\"model\": \"auto\", \"capability\": \"coding\"}");
    try t.expectEqual(@as(u16, 200), tc.status(r3));
    try t.expect(std.mem.indexOf(u8, tc.bodyOf(r3), "coder-hi") != null);
    const child0 = h.children.items[0].server;
    var saw_rewritten: usize = 0;
    for (0..child0.count()) |k| {
        const req = child0.request(k);
        if (!std.mem.eql(u8, req.path, "/v1/chat/completions")) continue;
        try t.expect(std.mem.indexOf(u8, req.body, "\"model\":\"coder-hi\"") != null);
        try t.expect(std.mem.indexOf(u8, req.body, "\"capability\"") == null);
        saw_rewritten += 1;
    }
    try t.expectEqual(@as(usize, 2), saw_rewritten);

    const r_alias = try h.postChat("{\"model\": \"c-hi\"}");
    try t.expectEqual(@as(u16, 200), tc.status(r_alias));
    try t.expect(std.mem.indexOf(u8, tc.bodyOf(r_alias), "coder-hi") != null);

    // Padded known models, whitespace-only, empty (with or without capability), and unknown strings stay 404.
    const must_404 = [_][]const u8{
        "{\"model\": \"  coder-hi  \"}",
        "{\"model\": \"   \"}",
        "{\"model\": \"\"}",
        "{\"model\": \"\", \"capability\": \"coding\"}",
        "{\"model\": \"   \", \"capability\": \"coding\"}",
        "{\"model\": \" auto:coding \"}",
        "{\"model\": \"no-such-model\"}",
        "{\"model\": \"no-such-model\", \"capability\": \"coding\"}",
    };
    for (must_404) |body| {
        const res = try h.postChat(body);
        try t.expectEqual(@as(u16, 404), tc.status(res));
    }

    const r_bad_cap = try h.postChat("{\"model\": \"auto\", \"capability\": \"bogus\"}");
    try t.expectEqual(@as(u16, 400), tc.status(r_bad_cap));
}

test "serve --router: pinned model resists LRU hot-swap eviction and updates live policy accounting" {
    var h: RouterHarness = .{};
    const gib: u64 = 1 << 30;
    try h.start(&.{
        .{ .id = "pinned-a", .floor = 10 * gib, .pinned = true, .reply_json = "{\"id\": \"pinned-a\"}" },
        .{ .id = "evict-b", .floor = 10 * gib, .pinned = false, .reply_json = "{\"id\": \"evict-b\"}" },
        .{ .id = "fresh-c", .floor = 10 * gib, .pinned = false, .reply_json = "{\"id\": \"fresh-c\"}" },
    }, .{ .max_loaded = 2, .capacity = 24 * gib, .busy_wait_s = 5, .log_dir = "" });
    defer h.deinit();

    const r_a = try h.postChat("{\"model\": \"pinned-a\"}");
    try t.expectEqual(@as(u16, 200), tc.status(r_a));
    const r_b = try h.postChat("{\"model\": \"evict-b\"}");
    try t.expectEqual(@as(u16, 200), tc.status(r_b));
    const pid_a_before = tc.pid(h.pool, 0).?;

    // pinned-a is oldest by LRU, yet evict-b must be evicted to admit fresh-c.
    const r_c = try h.postChat("{\"model\": \"fresh-c\"}");
    try t.expectEqual(@as(u16, 200), tc.status(r_c));
    try t.expectEqual(pid_a_before, tc.pid(h.pool, 0).?);
    try t.expect(tc.pid(h.pool, 1) == null);
    try t.expect(tc.pid(h.pool, 2) != null);

    const acc = h.pool.policyAccounting();
    try t.expectEqual(@as(u32, 2), acc.loaded_count);
    try t.expectEqual(20 * gib, acc.resident_bytes);
    try t.expectEqual(10 * gib, acc.pinned_bytes);
    try t.expectEqual(@as(u32, 0), acc.in_flight_total);
}
