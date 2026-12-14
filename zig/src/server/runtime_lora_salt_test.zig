//! Runtime adapter identity through the lane host: 16 adapters and the base resume only their own prompt states.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api");
const cache_salt = @import("cache_salt.zig");
const harness = @import("cache_salt_test.zig");
const CacheIdentity = @import("core").runtime_lora.CacheIdentity;
const pc = api.prompt_cache;
const gpa = std.testing.allocator;
const io = std.testing.io;

const adapters = 16;

/// The lane host's prompt states over the fake target, as cache_salt_test.zig keeps them.
const Snaps = struct {
    fn bytes(_: *anyopaque, at: u32) u64 {
        return 64 + 4 * @as(u64, at);
    }
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        return f.save(@ptrCast(@alignCast(owner.?)), at);
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {
        return error.BackendRestores;
    }
    fn drop(ptr: *anyopaque, saved: pc.Saved) void {
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        f.drop(saved);
    }
};

/// The base (none) and 16 adapter identities, each a distinct ID over one shared manifest and overlay digest.
fn identities() [adapters + 1]CacheIdentity {
    var ids: [adapters + 1]CacheIdentity = undefined;
    ids[0] = .none;
    for (ids[1..], 0..) |*id, i| {
        var name: [16]u8 = undefined;
        id.* = .of(std.fmt.bufPrint(&name, "adapter-{d:0>2}", .{i}) catch unreachable, @splat(7), @splat(8), 8, 2);
    }
    return ids;
}

test "runtime lora salts: none keeps a request's salt, each adapter mixes its own nonzero one under the server key" {
    const secret = @import("ids.zig").Key.of("runtime lora salt test");
    const other = @import("ids.zig").Key.of("another server");
    const ids = identities();
    var seen: [3 * adapters]u64 = undefined;
    for ([_]u64{ 0, 0x5a17, std.math.maxInt(u64) }, 0..) |salt, si| {
        try std.testing.expectEqual(salt, cache_salt.withAdapter(&secret, salt, .none));
        for (ids[1..], 0..) |id, i| {
            const mixed = cache_salt.withAdapter(&secret, salt, id);
            try std.testing.expect(mixed != 0 and mixed != salt);
            try std.testing.expectEqual(mixed, cache_salt.withAdapter(&secret, salt, id));
            try std.testing.expect(mixed != cache_salt.withAdapter(&other, salt, id));
            seen[si * adapters + i] = mixed;
        }
    }
    for (seen, 0..) |x, i| for (seen[i + 1 ..]) |y| try std.testing.expect(x != y);
}

test "runtime lora salts: one prompt under 16 adapters and the base never resumes another's KV prefix, tokens unchanged" {
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    const S = Snaps;
    var store = pc.Store.init(gpa, .{ .ptr = &target, .vtable = &.{ .bytes = S.bytes, .save = S.save, .restore = S.restore, .drop = S.drop } }, .{ .min_gap = 4, .min_prompt = 0 }, 1 << 22);
    defer store.deinit();
    var host = api.LaneHost.init(gpa, io, &core, .{ .lanes = 2 });
    host.cache = &store;
    try host.start();
    defer host.stop();
    const e = host.engine();
    const secret = @import("ids.zig").Key.of("runtime lora isolation test");
    const ids = identities();
    const t1 = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3 };
    var first: ?std.ArrayList(u32) = null;
    defer if (first) |*f| f.deinit(gpa);
    for (ids, 0..) |id, i| {
        var turn = try harness.run(e, @intCast(1 + i), &t1, 8, 6, cache_salt.withAdapter(&secret, 0, id));
        defer turn.tokens.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 0), turn.cached);
        if (first) |f| try std.testing.expectEqualSlices(u32, f.items, turn.tokens.items) else first = try turn.tokens.clone(gpa);
    }
    const t2 = try std.mem.concat(gpa, u32, &.{ &t1, first.?.items[0..4], &.{ 7, 7, 5, 3 } });
    defer gpa.free(t2);
    for (0..2) |_| for (ids, 0..) |id, i| {
        var turn = try harness.run(e, @intCast(100 + i), t2, @intCast(t2.len - 2), 12, cache_salt.withAdapter(&secret, 0, id));
        defer turn.tokens.deinit(gpa);
        try std.testing.expect(turn.cached.? >= 8);
    };
    var stranger = try harness.run(e, 200, t2, @intCast(t2.len - 2), 12, cache_salt.withAdapter(&secret, 0, .of("adapter-16", @splat(7), @splat(8), 8, 2)));
    defer stranger.tokens.deinit(gpa);
    try std.testing.expectEqual(@as(?u32, 0), stranger.cached);
}

/// An engine whose prompt cache does or does not key requests by salt (Info.cache_salt).
const Script = struct {
    salt: bool,
    fn engine(s: *@This()) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = undefined, .cancel = undefined, .status = undefined, .memory = undefined } };
    }
    fn info(ctx: *anyopaque) api.Info {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        return .{ .context_window = 64, .cache_salt = s.salt };
    }
};

const Gone = struct {
    pub fn check(_: @This()) bool {
        return false;
    }
};

const chat = @import("chat.zig");

/// One chat turn prepared under `adapter`; the caller releases it.
fn prepare(srv: *@import("server.zig").Server, cx: *@import("errors.zig").Cx, adapter: CacheIdentity) !chat.Prepared {
    const messages = (try @import("json").parse(cx.a, "[{\"role\": \"user\", \"content\": \"the same words\"}]")).ok;
    return chat.prepare(srv, cx, .{ .messages = messages, .fields = (try @import("json").parse(cx.a, "{}")).ok, .adapter = adapter }, Gone{});
}

test "runtime lora salts: a chat turn without an adapter keys as on main; each adapter's own salted key, apart" {
    var script: Script = .{ .salt = true };
    var text: @import("stream_preflight_test.zig").TestText = .{};
    var srv = try @import("server.zig").Server.init(gpa, io, script.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var cx: @import("errors.zig").Cx = .{ .a = arena.allocator() };
    const ids = identities();
    var heads: [adapters + 1][4]u32 = undefined;
    var prompt: []const u32 = &.{};
    for (ids, 0..) |id, i| {
        const p = try prepare(srv, &cx, id);
        defer srv.release(p.preparing, p.request);
        if (i == 0) {
            try std.testing.expectEqual(@as(usize, 0), p.request.cache_key.len);
            try std.testing.expect(!p.request.salted and p.request.cache_salt == 0);
            prompt = try cx.a.dupe(u32, p.request.prompt);
        } else {
            try std.testing.expect(p.request.salted);
            try std.testing.expectEqual(cache_salt.withAdapter(&srv.tool_ids, 0, id), p.request.cache_salt);
            try std.testing.expectEqualSlices(u32, prompt, p.request.prompt);
            try std.testing.expectEqual(prompt.len, p.request.cache_key.len);
            try std.testing.expect(p.request.cache_key[0] & 0x8000_0000 != 0);
        }
        heads[i] = p.request.cacheKey()[0..4].*;
    }
    for (heads, 0..) |x, i| for (heads[i + 1 ..]) |y| try std.testing.expect(!std.mem.eql(u32, &x, &y));
}

test "runtime lora salts: an engine that does not key by salt refuses an adapter turn and serves the base turn" {
    var script: Script = .{ .salt = false };
    var text: @import("stream_preflight_test.zig").TestText = .{};
    var srv = try @import("server.zig").Server.init(gpa, io, script.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var cx: @import("errors.zig").Cx = .{ .a = arena.allocator() };
    try std.testing.expectError(error.Refused, prepare(srv, &cx, identities()[5]));
    try std.testing.expectStringStartsWith(cx.message, "cache_salt is not supported");
    const p = try prepare(srv, &cx, .none);
    defer srv.release(p.preparing, p.request);
    try std.testing.expect(!p.request.salted and p.request.cache_key.len == 0);
}
