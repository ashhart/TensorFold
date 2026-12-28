//! Real lane-cache keeps and lookups with colliding compact audio words and sample-dependent saved state.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const queue = @import("lane_cache_queue.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;
const a = std.testing.allocator;
const words = [_]u32{ 1, 2, 99, 4, 5, 6 };
const keys = [_]u32{ 1, 2, 0x8000_0011, 0x8000_0000, 5, 6 };

fn advance(f: *Fake, samples: []const f32, end: u32) u64 {
    while (f.at < end) : (f.at += 1) {
        const word: u64 = if (f.at == 2) @intFromFloat(samples[0]) else words[f.at];
        f.sum = f.sum *% 31 +% word;
    }
    return f.sum;
}

test "media prefix: lane keep and lookup make resumed audio equal fresh under a compact-key collision" {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var family: Fake = .{ .gpa = a };
    var store = pc.Store.init(a, family.snapshots(), .{ .min_prompt = 0, .min_gap = 0 }, 1000);
    defer store.deinit();
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 1 });
    defer host.admitted.deinit(a);
    defer host.queued.deinit(a);
    host.cache = &store;
    const clip: api.Audio = .{ .samples = &.{10}, .at = 2, .tokens = 1, .hash = 17 };
    const request: api.Request = .{ .prompt = &words, .cache_key = &keys, .history_len = 3, .max_tokens = 1, .audios = &.{clip} };
    var job: api.LaneHost.Job = .{ .host = &host, .id = 1, .request = &request, .sink = undefined, .marks = &.{ 2, 3 } };
    _ = advance(&family, clip.samples, 2);
    queue.keep(&host, &job, &family, 2);
    _ = advance(&family, clip.samples, 3);
    queue.keep(&host, &job, &family, 3);
    try std.testing.expectEqual(@as(usize, 2), store.entries.items.len);
    for ([_]bool{ false, true, false }) |different| {
        var other = clip;
        if (different) {
            other.hash ^= @as(u64, 1) << 63;
            other.samples = &.{20};
        }
        var next = request;
        next.audios = &.{other};
        var follow: api.LaneHost.Job = .{ .host = &host, .id = 2, .request = &next, .sink = undefined };
        const hit = try queue.lookup(&host, &follow);
        defer a.free(hit.marks);
        const entry = hit.entry orelse return error.TestUnexpectedResult;
        defer store.release(entry);
        try std.testing.expectEqual(@as(u32, if (different) 2 else 3), entry.at);
        try store.family.vtable.restore(store.family.ptr, null, entry.saved);
        const resumed = advance(&family, other.samples, words.len);
        var fresh: Fake = .{ .gpa = a };
        try std.testing.expectEqual(advance(&fresh, other.samples, words.len), resumed);
    }
}

test "media prefix: unknown audio hashes use exact samples and cannot alias images or future clips" {
    const media = @import("cache_media.zig");
    const identity = @import("cache_images.zig");
    const clip: api.Audio = .{ .samples = &.{1}, .at = 2, .tokens = 1 };
    const query = try media.query(a, &.{}, &.{clip});
    defer media.release(a, query, &.{clip});
    const kept = try identity.prefix(a, query, 3);
    defer a.free(kept);
    try std.testing.expect(media.equal(kept, &.{}, &.{clip}, 3));
    var other = clip;
    other.samples = &.{2};
    try std.testing.expect(!media.equal(kept, &.{}, &.{other}, 3));
    var future = clip;
    future.at = 5;
    try std.testing.expect(media.equal(kept, &.{}, &.{ clip, future }, 3));
    try std.testing.expect(media.equal(&.{}, &.{}, &.{clip}, 2));
    var picture = query[0];
    picture.gh = 1;
    picture.gw = 1;
    try std.testing.expect(!media.equal(kept, &.{picture}, &.{}, 3));
}

test "media prefix: unknown audio hashes keep clips apart that an unkeyed 64-bit hash folds together" {
    const media = @import("cache_media.zig");
    const identity = @import("cache_images.zig");
    var x: [36]f32 = @splat(0.125);
    const bytes = std.mem.sliceAsBytes(&x);
    // The second 48-byte block zeroes every Wyhash lane with its public secrets, so the first block is lost.
    for ([_]u64{ 0xe7037ed1a0b428db, 0x8ebc6af09c88c6e3, 0x589965cc75374cc3 }, 0..) |s, lane| std.mem.writeInt(u64, bytes[48 + 16 * lane ..][0..8], s, .little);
    var y = x;
    y[0] = -0.125;
    try std.testing.expectEqual(std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(&x)), std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(&y)));
    const clip: api.Audio = .{ .samples = &x, .at = 2, .tokens = 1 };
    const query = try media.query(a, &.{}, &.{clip});
    defer media.release(a, query, &.{clip});
    const kept = try identity.prefix(a, query, 3);
    defer a.free(kept);
    try std.testing.expect(media.equal(kept, &.{}, &.{clip}, 3));
    var other = clip;
    other.samples = &y;
    try std.testing.expect(!media.equal(kept, &.{}, &.{other}, 3));
}

test "media prefix: cache_media re-exports content-addressed vision embed cache" {
    const media = @import("cache_media.zig");
    const ve = media.vision_embed;
    var cache = ve.Cache.init(a, 4096);
    defer cache.deinit();
    const key = try ve.Key.fromRawImage(
        "media-reexport-frame",
        ve.hashBytes("weights-v1"),
        8,
        8,
        14,
        4,
        .bf16,
        ve.hashBytes("norm-v1"),
        ve.hashBytes("rope-v1"),
    );
    const payload = [_]u8{ 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88 };
    try std.testing.expectEqual(ve.PutStatus.inserted, try cache.put(key, &payload, 250_000));
    const lease = cache.acquire(key) orelse return error.TestUnexpectedResult;
    defer cache.release(lease);
    try std.testing.expect(std.mem.eql(u8, &payload, lease.payload));
    try std.testing.expectEqual(@as(u64, 250_000), cache.telemetry().saved_encode_ns);
}

test {
    _ = @import("cache_vision_embed_test.zig");
}
