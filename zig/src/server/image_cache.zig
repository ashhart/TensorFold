//! --vision-image-cache-mib: an image prepared once per model, bytes and token cap, copied out to every request.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const cli = @import("cli.zig");
const errors = @import("errors.zig");
const images = @import("images.zig");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// The cache as a request reaches it: the served model's folder keeps one model's images from another's.
pub const Use = struct { cache: *Cache, model: []const u8 };

/// `v.prepare`'s image, through the cache when `use` holds one; allocated in the request arena `a` either way.
pub fn prepare(use: ?Use, v: api.Vision, a: Allocator, bytes: []const u8, max_tokens: u32) !api.PreparedImage {
    const u = use orelse return v.prepare(v.ctx, a, bytes, max_tokens);
    return u.cache.prepare(v, a, u.model, bytes, max_tokens);
}

/// Prepared images within a budget of their own bytes, the least recently used evicted first.
pub const Cache = struct {
    gpa: Allocator,
    io: std.Io,
    budget: usize,
    used: usize = 0,
    mutex: std.Io.Mutex = .init,
    entries: std.ArrayList(Entry) = .empty, // least recently used first

    const Key = struct { digest: [Sha256.digest_length]u8, max_tokens: u32, max_side: u64 = 0, max_pixels: u64 = 0, side_set: bool = false, pixels_set: bool = false };
    const Entry = struct { key: Key, arena: std.heap.ArenaAllocator, image: api.PreparedImage, bytes: usize };

    pub fn create(gpa: Allocator, io: std.Io, budget: usize) !*Cache {
        const c = try gpa.create(Cache);
        c.* = .{ .gpa = gpa, .io = io, .budget = budget };
        return c;
    }

    pub fn destroy(c: *Cache) void {
        for (c.entries.items) |e| e.arena.deinit();
        c.entries.deinit(c.gpa);
        c.gpa.destroy(c);
    }

    pub fn prepare(c: *Cache, v: api.Vision, a: Allocator, model: []const u8, bytes: []const u8, max_tokens: u32) !api.PreparedImage {
        var h = Sha256.init(.{});
        h.update(model);
        h.update(&.{0});
        h.update(bytes);
        const active = @import("sys").picture_limits.current();
        const key: Key = .{
            .digest = h.finalResult(),
            .max_tokens = max_tokens,
            .max_side = if (active) |l| l.side else 0,
            .max_pixels = if (active) |l| l.pixels else 0,
            .side_set = if (active) |l| l.side_set else false,
            .pixels_set = if (active) |l| l.pixels_set else false,
        };
        if (try c.take(a, key)) |image| return image;
        const image = try v.prepare(v.ctx, a, bytes, max_tokens);
        c.keep(key, image);
        return image;
    }

    /// A kept image's copy in `a`, which becomes the most recently used; null when none is kept.
    fn take(c: *Cache, a: Allocator, key: Key) !?api.PreparedImage {
        c.mutex.lockUncancelable(c.io);
        defer c.mutex.unlock(c.io);
        const i = c.find(key) orelse return null;
        const e = c.entries.orderedRemove(i);
        c.entries.appendAssumeCapacity(e);
        return try copy(a, e.image);
    }

    /// Keeps a copy of `image` when it fits the budget at all; a copy that fails keeps nothing.
    fn keep(c: *Cache, key: Key, image: api.PreparedImage) void {
        const bytes = bytesOf(image);
        if (bytes > c.budget) return;
        var arena: std.heap.ArenaAllocator = .init(c.gpa);
        const kept = copy(arena.allocator(), image) catch return arena.deinit();
        c.mutex.lockUncancelable(c.io);
        defer c.mutex.unlock(c.io);
        if (c.find(key) != null) return arena.deinit();
        c.entries.ensureUnusedCapacity(c.gpa, 1) catch return arena.deinit();
        while (c.used + bytes > c.budget) {
            const old = c.entries.orderedRemove(0);
            c.used -= old.bytes;
            old.arena.deinit();
        }
        c.entries.appendAssumeCapacity(.{ .key = key, .arena = arena, .image = kept, .bytes = bytes });
        c.used += bytes;
    }

    fn find(c: *const Cache, key: Key) ?usize {
        for (c.entries.items, 0..) |e, i| if (std.meta.eql(e.key, key)) return i;
        return null;
    }
};

fn bytesOf(image: api.PreparedImage) usize {
    var n = image.pixels.len * @sizeOf(f32) + image.pieces.len * @sizeOf(api.Piece);
    for (image.pieces) |p| n += p.pixels.len * @sizeOf(f32) + (p.before.len + p.after.len) * @sizeOf(u32);
    return n;
}

fn copy(a: Allocator, image: api.PreparedImage) !api.PreparedImage {
    var out = image;
    out.pixels = try a.dupe(f32, image.pixels);
    const pieces = try a.dupe(api.Piece, image.pieces);
    for (pieces) |*p| {
        p.pixels = try a.dupe(f32, p.pixels);
        p.before = try a.dupe(u32, p.before);
        p.after = try a.dupe(u32, p.after);
    }
    out.pieces = pieces;
    return out;
}

/// A processor that counts its calls; its one piece's pixels are the token cap and the byte count.
const Counted = struct {
    calls: u32 = 0,

    fn process(ctx: *anyopaque, a: Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
        const c: *Counted = @ptrCast(@alignCast(ctx));
        c.calls += 1;
        if (bytes.len < 4) return error.Undecodable;
        const pieces = try a.alloc(api.Piece, 1);
        const pixels = [_]f32{ @floatFromInt(max_tokens), @floatFromInt(bytes.len) };
        pieces[0] = .{ .pixels = try a.dupe(f32, &pixels), .gh = 1, .gw = 1, .tokens = 1, .before = try a.dupe(u32, &.{7}), .after = try a.dupe(u32, &.{8}) };
        return .{ .pixels = try a.dupe(f32, &pixels), .gh = 1, .gw = 1, .tokens = 1, .hash = std.hash.Wyhash.hash(0, bytes), .pieces = pieces };
    }

    fn vision(c: *Counted) api.Vision {
        return .{ .ctx = c, .prepare = process, .image_token = 9, .image_tokens = 4096, .max_images = 4 };
    }
};

fn imageMessage(a: Allocator, detail: []const u8) !json.Value {
    const text = try std.fmt.allocPrint(a, "[{{\"role\": \"user\", \"content\": [{{\"type\": \"image_url\", \"image_url\": {{\"url\": \"data:,%FF%D8%FFx\", \"detail\": \"{s}\"}}}}]}}]", .{detail});
    return switch (try json.parseText(a, text)) {
        .ok => |m| m,
        .err => error.TestUnexpectedResult,
    };
}

test "prepared-image cache: a repeated image is prepared once per model and cap, each request with its own copy" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cache = try Cache.create(std.testing.allocator, std.testing.io, 1 << 20);
    defer cache.destroy();
    var counted: Counted = .{};
    const high = try imageMessage(a, "high");
    const low = try imageMessage(a, "low");
    const steps = [_]struct { msgs: json.Value, model: []const u8, calls: u32, cap: f32 }{
        .{ .msgs = high, .model = "/m/a", .calls = 1, .cap = 4096 },
        .{ .msgs = high, .model = "/m/a", .calls = 1, .cap = 4096 },
        .{ .msgs = low, .model = "/m/a", .calls = 2, .cap = 256 },
        .{ .msgs = high, .model = "/m/b", .calls = 3, .cap = 4096 },
        .{ .msgs = low, .model = "/m/a", .calls = 3, .cap = 256 },
    };
    var seen: [steps.len]images.Expanded = undefined;
    for (steps, &seen) |step, *x| {
        var cx: errors.Cx = .{ .a = a };
        x.* = (try images.expandWith(counted.vision(), null, images.MarkText.text(), &cx, step.msgs, &.{ 1, 9, 2 }, 0, .{}, .{ .cache = cache, .model = step.model })).?;
        try std.testing.expectEqualSlices(u32, &.{ 1, 7, 9, 8, 2 }, x.ids);
        try std.testing.expectEqual(step.calls, counted.calls);
        try std.testing.expectEqualSlices(f32, &.{ step.cap, 4 }, x.images[0].pixels);
    }
    for ([_][2]usize{ .{ 0, 1 }, .{ 2, 4 } }) |pair| try std.testing.expectEqualSlices(u32, seen[pair[0]].cache_key, seen[pair[1]].cache_key);
    for (cache.entries.items) |e| for (seen) |x| try std.testing.expect(e.image.pieces[0].pixels.ptr != x.images[0].pixels.ptr);
    var cx: errors.Cx = .{ .a = a };
    _ = (try images.expandWith(counted.vision(), null, images.MarkText.text(), &cx, high, &.{ 1, 9, 2 }, 0, .{}, null)).?;
    try std.testing.expectEqual(@as(u32, 4), counted.calls);
}

test "prepared-image cache: the budget keeps the most recently used images, nothing larger and no failure" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var counted: Counted = .{};
    const one = bytesOf(try Counted.process(&counted, a, "size", 1));
    const cache = try Cache.create(std.testing.allocator, std.testing.io, 2 * one);
    defer cache.destroy();
    for ([_][]const u8{ "aaaa", "bbbb", "aaaa", "cccc", "aaaa", "bbbb", "cccc" }, [_]u32{ 2, 3, 3, 4, 4, 5, 6 }) |bytes, calls| {
        _ = try cache.prepare(counted.vision(), a, "", bytes, 64);
        try std.testing.expectEqual(calls, counted.calls);
    }
    try std.testing.expectEqual(2 * one, cache.used);
    for (0..2) |_| try std.testing.expectError(error.Undecodable, cache.prepare(counted.vision(), a, "", "bad", 64));
    try std.testing.expectEqual(@as(u32, 8), counted.calls);
    const small = try Cache.create(std.testing.allocator, std.testing.io, one - 1);
    defer small.destroy();
    for (0..2) |_| _ = try small.prepare(counted.vision(), a, "", "aaaa", 64);
    try std.testing.expectEqual(@as(u32, 10), counted.calls);
    try std.testing.expectEqual(@as(usize, 0), small.used);
}

test "prepared-image cache: --vision-image-cache-mib is off by default and takes MiB beside --vision only" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    try std.testing.expectEqual(@as(u32, 0), (try cli.parse(a, &.{ "m", "--vision" }, &u)).vision_image_cache_mib);
    try std.testing.expectEqual(@as(u32, 512), (try cli.parse(a, &.{ "m", "--vision", "--vision-image-cache-mib=512" }, &u)).vision_image_cache_mib);
    try std.testing.expectError(error.Usage, cli.parse(a, &.{ "m", "--vision-image-cache-mib", "64" }, &u));
    for ([_][]const u8{ "-1", "1048577", "many" }) |bad|
        try std.testing.expectError(error.Usage, cli.parse(a, &.{ "m", "--vision", "--vision-image-cache-mib", bad }, &u));
}
