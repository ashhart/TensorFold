//! Focused recording-Metal lifecycle checks for Hy4 snapshot reuse, cancelled prefill and cleanup.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const lanes = tf.lanes;
const hy4 = tf.hy4_flash;
const Model = @TypeOf(@as(hy4.Metal, undefined).model);
const Frame = @TypeOf(@as(hy4.Metal, undefined).frame);
const Weight = @FieldType(@TypeOf(@as(Model, undefined).head.vocab), "portable");
const Image = lanes.stream.Image;
const testing = std.testing;
const expect = testing.expect;
const equal = testing.expectEqual;

const Fixture = struct {
    a: std.mem.Allocator,
    record: mtl.Record,
    m: hy4.Metal,
    bufs: std.ArrayList(mtl.Buffer) = .empty,
    sliding_owned: ?[]bool = null,
    closed: bool = false,

    fn keep(f: *Fixture, b: mtl.Buffer) !mtl.Buffer {
        try f.bufs.append(f.a, b);
        return b;
    }

    fn rawZero(comptime T: type, ptr: *T) void {
        @memset(std.mem.asBytes(ptr), 0);
    }

    fn validWeights(_: *Fixture, b: mtl.Buffer) Weight {
        var w: Weight = undefined;
        rawZero(Weight, &w);
        w.w = b;
        w.scales = b;
        w.biases = b;
        w.n = 64;
        w.k = 128;
        w.group = 64;
        w.bits = 4;
        return w;
    }

    fn init(f: *Fixture, a: std.mem.Allocator, with_layers: bool, chunk: u32) !void {
        f.* = .{ .a = a, .record = .{ .gpa = a }, .m = undefined };
        const dev = f.record.device();
        const queue = f.record.queue();
        const cap: usize = chunk;
        rawZero(hy4.Metal, &f.m);
        f.m.gpa = a;
        f.m.device = dev;
        f.m.queue = queue;
        f.m.capacity = 2048;
        f.m.chunk = chunk;
        f.m.vocab = 256;
        f.m.pad = 0;
        if (with_layers) {
            f.sliding_owned = try a.dupe(bool, &.{ true, false });
            f.m.sliding = f.sliding_owned.?;
        } else f.m.sliding = &.{};
        f.m.lanes = &.{};
        f.m.ix_tokens = try a.alloc(?mtl.Buffer, 2);
        f.m.ix_counts = try a.alloc(?mtl.Buffer, 2);
        f.m.ix_tokens[0] = null;
        f.m.ix_counts[0] = null;
        f.m.ix_tokens[1] = try f.keep(try dev.buffer(64, 0));
        f.m.ix_counts[1] = try f.keep(try dev.buffer(64, 0));
        f.m.positions = try f.keep(try dev.buffer(cap * 3 * 4, 0));
        f.m.writes = try f.keep(try dev.buffer(cap * 4, 0));
        f.m.slide_writes = try f.keep(try dev.buffer(cap * 4, 0));
        f.m.slide_keys = try f.keep(try dev.buffer(cap * hy4.window * 4, 0));
        f.m.slide_counts = try f.keep(try dev.buffer(cap * 4, 0));
        f.m.sparse_keys = try f.keep(try dev.buffer(cap * 2048 * 4, 0));
        f.m.sparse_counts = try f.keep(try dev.buffer(cap * 4, 0));
        f.m.slide_ranges = try f.keep(try dev.buffer(cap * 8, 0));
        f.m.sparse_ranges = try f.keep(try dev.buffer(cap * 8, 0));
        f.m.tiles = try f.keep(try dev.buffer(4, 0));
        f.m.scores = try f.keep(try dev.buffer(256, 0));
        rawZero(@TypeOf(f.m.draft), &f.m.draft);
        f.m.draft.width = 2;
        f.m.draft.first = 1;
        f.m.draft.blocks = &.{};
        f.m.d_caches = &.{};
        f.m.caches = .empty;
        f.m.kept = null;
        f.m.release_hook = null;
        f.m.releasing = null;
        f.m.follow = null;
        f.m.vision = null;
        f.m.ahead = null;

        rawZero(Model, &f.m.model);
        f.m.model.blocks = &.{};
        f.m.model.host.config.value.text_config.vocab_size = f.m.vocab;
        f.m.model.host.config.value.text_config.hidden_size = 1152;
        const wbuf = try f.keep(try dev.buffer(64, 0));
        f.m.model.head.vocab = .{ .portable = f.validWeights(wbuf) };
        f.m.model.head.embedding = f.validWeights(wbuf);
        rawZero(@TypeOf(f.m.model.head.lookup), &f.m.model.head.lookup);
        var merge_shape: @TypeOf(f.m.model.head.merge.shape) = undefined;
        merge_shape.rows = 1;
        merge_shape.width = 1152;
        merge_shape.gates = 4;
        merge_shape.eps = 1e-5;
        merge_shape.gate_eps = 0;
        merge_shape.post_magnitude = 0;
        f.m.model.head.merge.shape = merge_shape;

        rawZero(Frame, &f.m.frame);
        f.m.frame.capacity = chunk;
        f.m.frame.memory = &.{};
        f.m.frame.spare = &.{};
        f.m.frame.common.shape.rows = chunk;
        f.m.frame.common.shape.heads = 1;
        f.m.frame.common.shape.key_stride = 512;
        f.m.frame.common.shape.chunks = 1;
        f.m.frame.ids = .{ .buffer = try f.keep(try dev.buffer(cap * 16, 0)) };
        f.m.frame.logits = .{ .buffer = try f.keep(try dev.buffer(cap * @as(usize, f.m.vocab) * 2, 0)) };
        @memset(f.m.frame.logits.buffer.slice(u16, cap * f.m.vocab), 0x3f80);
        rawZero(@TypeOf(f.m.frame.index), &f.m.frame.index);
        f.m.frame.index.capacity = chunk;
        f.m.frame.index.recall_rows = try f.keep(try dev.buffer(cap * 64, 0));
        f.m.frame.index.group_positions = try f.keep(try dev.buffer((cap / 4 + 3) * 12, 0));
        f.m.frame.index.first = 0;
        f.m.frame.index.rows = 0;
    }

    fn setNoLayers(f: *Fixture) void {
        if (f.sliding_owned) |s| {
            f.a.free(s);
            f.sliding_owned = null;
        }
        f.m.sliding = &.{};
    }

    fn alive(f: *const Fixture) usize {
        var n: usize = 0;
        for (f.record.allocations.items) |p| n += @intFromBool(p.alive);
        return n;
    }

    fn releaseStream(f: *Fixture, s: *lanes.Stream) void {
        const b = f.m.backend();
        b.vtable.release(b.ptr, s);
    }

    fn freeAll(f: *Fixture) void {
        var it = f.m.caches.valueIterator();
        while (it.next()) |c| {
            c.*.deinit(f.a);
            f.a.destroy(c.*);
        }
        f.m.caches.deinit(f.a);
        if (f.m.kept) |c| {
            c.deinit(f.a);
            f.a.destroy(c);
        }
        f.m.kept = null;
        for (f.bufs.items) |b| b.deinit();
        f.bufs.deinit(f.a);
        if (f.sliding_owned) |s| {
            f.a.free(s);
            f.sliding_owned = null;
        }
        f.a.free(f.m.ix_tokens);
        f.a.free(f.m.ix_counts);
        f.m.caches = .empty;
    }

    fn cleanup(f: *Fixture) void {
        if (f.closed) return;
        f.freeAll();
        f.record.deinit();
        f.closed = true;
    }

    fn closeChecked(f: *Fixture) !void {
        if (f.closed) return;
        f.freeAll();
        try equal(@as(usize, 0), f.record.bad);
        try f.record.check();
        try equal(@as(usize, 0), f.record.live());
        f.record.deinit();
        f.closed = true;
    }
};

fn promptTokens() [3]u32 {
    return .{ 10, 11, 12 };
}

fn standCache(f: *Fixture, c: *hy4.Cache, tokens: []const u32) !void {
    c.len = @intCast(tokens.len);
    c.hist.clearRetainingCapacity();
    try c.hist.appendSlice(f.a, tokens);
    c.anchor = 0;
    c.selected = false;
    c.nheld = 0;
    c.held = @splat(0);
    @memset(c.logits, 0);
    for (c.logits, 0..) |*v, i| v.* = @intCast(0x3f80 + (i % 7));
}

test "hy4 lifecycle: media NoHy4Vision failure cleans parked and snapshot reuse and retries fresh" {
    const a = testing.allocator;
    var f: Fixture = undefined;
    try f.init(a, true, 1);
    defer f.cleanup();
    const tokens = promptTokens();
    const images = [_]Image{.{ .pixels = &.{}, .gh = 4, .gw = 4, .at = 2, .tokens = 1 }};
    const base_alive = f.alive();

    // Parked-cache reuse is consumed and freed; the stream is not left owned.
    f.m.kept = try f.m.newCache();
    try standCache(&f, f.m.kept.?, tokens[0..1]);
    var s = try lanes.Stream.init(a, .{ .id = "hy4-no-vision-parked", .prompt = &tokens, .max_new = 1, .images = &images });
    defer s.deinit(a);
    try testing.expectError(error.NoHy4Vision, hy4.snapshot.prefill(&f.m, &s));
    try expect(f.m.kept == null);
    try equal(@as(usize, 0), f.m.caches.count());
    try equal(base_alive, f.alive());
    // A release after cleanup is a no-op (no stale ownership or double release).
    f.releaseStream(&s);
    try equal(@as(usize, 0), f.m.caches.count());
    try expect(f.m.kept == null);
    try equal(@as(usize, 0), f.record.bad);

    // Snapshot reuse validates and copies into the new cache, then media setup fails and cleans it.
    var src_cache = try f.m.newCache();
    defer {
        src_cache.deinit(a);
        a.destroy(src_cache);
    }
    try standCache(&f, src_cache, tokens[0..2]);
    const saved = try hy4.snapshot.save(&f.m, src_cache, 2);
    defer hy4.snapshot.drop(&f.m, saved);
    const snapshot_alive = f.alive();
    var s2 = try lanes.Stream.init(a, .{ .id = "hy4-no-vision-snapshot", .prompt = &tokens, .max_new = 1, .images = &images, .reuse = .{ .saved = @ptrCast(saved), .at = 2 } });
    defer s2.deinit(a);
    try testing.expectError(error.NoHy4Vision, hy4.snapshot.prefill(&f.m, &s2));
    try expect(s2.reuse_failed == false);
    try equal(@as(u32, 2), s2.cached);
    try equal(@as(usize, 0), f.m.caches.count());
    try expect(f.m.kept == null);
    try equal(snapshot_alive, f.alive()); // prefill's temporary cache is gone; the caller still owns the snapshot
    try equal(@as(usize, 0), f.record.bad);

    // A fresh text-only prefill after the failure succeeds on the same host.
    f.setNoLayers();
    var s3 = try lanes.Stream.init(a, .{ .id = "hy4-fresh-retry", .prompt = &tokens, .max_new = 1 });
    defer s3.deinit(a);
    try hy4.snapshot.prefill(&f.m, &s3);
    try equal(@as(usize, 1), f.m.caches.count());
    const c = f.m.caches.get(&s3).?;
    try equal(@as(u32, 3), c.len);
    try testing.expectEqualSlices(u32, &tokens, c.hist.items);
    f.releaseStream(&s3);
    try expect(f.m.kept == c);
    try equal(@as(usize, 0), f.m.caches.count());
}

const CancelState = struct {
    checks: usize = 0,
    fn check(ptr: *anyopaque) bool {
        const self: *@This() = @ptrCast(@alignCast(ptr));
        self.checks += 1;
        return self.checks > 1;
    }
};

const Prefix = struct {
    len: u32 = 0,
    hist_len: usize = 0,
    hist: [128]u32 = undefined,
    logits: [256]u16 = undefined,
    anchor: u32 = 0,
    selected: bool = false,
    nheld: u32 = 0,
    held: [6]u32 = @splat(0),
};

const Hook = struct {
    metal: *hy4.Metal,
    prefix: Prefix = .{},
    calls: usize = 0,
    at_seen: u32 = 0,
    fn interrupted(ptr: *anyopaque, s: *lanes.Stream, at: u32) void {
        const self: *@This() = @ptrCast(@alignCast(ptr));
        self.calls += 1;
        self.at_seen = at;
        const c = self.metal.cacheOf(s) catch return;
        self.prefix.len = c.len;
        self.prefix.hist_len = c.hist.items.len;
        @memcpy(self.prefix.hist[0..c.hist.items.len], c.hist.items);
        @memcpy(&self.prefix.logits, c.logits);
        self.prefix.anchor = c.anchor;
        self.prefix.selected = c.selected;
        self.prefix.nheld = c.nheld;
        @memcpy(&self.prefix.held, &c.held);
    }
};

test "hy4 lifecycle: cancelled prefill saves prefix, cleans ownership, and retried continuation matches fresh" {
    const a = testing.allocator;
    const chunk: u32 = 64;
    const prompt_len = 71;
    var tokens: [prompt_len]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(10 + i % 200);
    var cycle: usize = 0;
    while (cycle < 3) : (cycle += 1) {
        var f: Fixture = undefined;
        try f.init(a, false, chunk);
        var f_closed = false;
        defer if (!f_closed) f.cleanup();
        const base_alive = f.alive();
        var cancel: CancelState = .{};
        var hook: Hook = .{ .metal = &f.m };
        var s = try lanes.Stream.init(a, .{ .id = "hy4-cancel", .prompt = &tokens, .max_new = 1, .cancel_check = .{ .ptr = &cancel, .check = CancelState.check }, .reuse = .{ .marks = &.{}, .hook = .{ .ptr = &hook, .at = Hook.interrupted, .interrupted = Hook.interrupted } } });
        defer s.deinit(a);
        try testing.expectError(error.Cancelled, hy4.snapshot.prefill(&f.m, &s));
        try equal(@as(usize, 1), hook.calls);
        try equal(@as(u32, 64), hook.at_seen);
        try equal(@as(u32, 64), hook.prefix.len);
        try equal(@as(usize, 64), hook.prefix.hist_len);
        try equal(@as(usize, 0), f.m.caches.count());
        try expect(f.m.kept == null);
        try equal(base_alive, f.alive());

        // Retry from the interrupted prefix in parked cache and compare to a fresh zero-budget control.
        var resumed_cache = try f.m.newCache();
        resumed_cache.len = hook.prefix.len;
        resumed_cache.hist.clearRetainingCapacity();
        try resumed_cache.hist.appendSlice(a, hook.prefix.hist[0..hook.prefix.hist_len]);
        @memcpy(resumed_cache.logits, &hook.prefix.logits);
        resumed_cache.anchor = hook.prefix.anchor;
        resumed_cache.selected = hook.prefix.selected;
        resumed_cache.nheld = hook.prefix.nheld;
        resumed_cache.held = hook.prefix.held;
        f.m.kept = resumed_cache;
        var retry_stream = try lanes.Stream.init(a, .{ .id = "hy4-retry", .prompt = &tokens, .max_new = 1 });
        defer retry_stream.deinit(a);
        try hy4.snapshot.prefill(&f.m, &retry_stream);
        try equal(@as(u32, 64), retry_stream.cached);
        const rc = f.m.caches.get(&retry_stream).?;

        var f2: Fixture = undefined;
        try f2.init(a, false, chunk);
        var f2_closed = false;
        defer if (!f2_closed) f2.cleanup();
        var fresh_stream = try lanes.Stream.init(a, .{ .id = "hy4-fresh", .prompt = &tokens, .max_new = 1 });
        defer fresh_stream.deinit(a);
        try hy4.snapshot.prefill(&f2.m, &fresh_stream);
        const fc = f2.m.caches.get(&fresh_stream).?;
        try equal(fc.len, rc.len);
        try testing.expectEqualSlices(u32, fc.hist.items, rc.hist.items);
        try testing.expectEqualSlices(u16, fc.logits, rc.logits);
        try equal(fc.anchor, rc.anchor);
        try equal(fc.selected, rc.selected);
        try equal(fc.nheld, rc.nheld);
        try testing.expectEqualSlices(u32, &fc.held, &rc.held);

        f.releaseStream(&retry_stream);
        f2.releaseStream(&fresh_stream);
        try f.closeChecked();
        f_closed = true;
        try f2.closeChecked();
        f2_closed = true;
    }
}

test "hy4 lifecycle: early KeptWordsDiffer leaves prior cache intact while DiskLayout and prepareCache reset it" {
    const a = testing.allocator;
    var f: Fixture = undefined;
    try f.init(a, true, 1);
    defer f.cleanup();
    const tokens = [4]u32{ 10, 11, 12, 13 };
    const src_cache = try f.m.newCache();
    defer {
        src_cache.deinit(a);
        a.destroy(src_cache);
    }
    try standCache(&f, src_cache, &tokens);
    const saved = try hy4.snapshot.save(&f.m, src_cache, 4);
    defer hy4.snapshot.drop(&f.m, saved);
    const c = try f.m.newCache();
    defer {
        c.deinit(a);
        a.destroy(c);
    }

    // Direct restoreChecked: early history mismatch does not touch the live cache or blit.
    c.len = 1;
    c.hist.clearRetainingCapacity();
    try c.hist.append(a, 99);
    c.anchor = 0;
    c.selected = true;
    c.nheld = 1;
    c.held[0] = 55;
    @memset(c.logits, 0x1234);
    const copies0 = f.record.copies;
    try testing.expectError(error.KeptWordsDiffer, hy4.snapshot.restoreChecked(&f.m, c, saved, &.{ 10, 11, 12, 99 }));
    try equal(@as(u32, 1), c.len);
    try testing.expectEqualSlices(u32, &.{99}, c.hist.items);
    try equal(@as(u32, 0), c.anchor);
    try expect(c.selected);
    try equal(@as(u32, 1), c.nheld);
    try equal(@as(u32, 55), c.held[0]);
    try equal(@as(u16, 0x1234), c.logits[0]);
    try equal(copies0, f.record.copies);

    // A successful direct restore validates and copies.
    try hy4.snapshot.restoreChecked(&f.m, c, saved, &tokens);
    try equal(@as(u32, 4), c.len);
    try testing.expectEqualSlices(u32, &tokens, c.hist.items);
    try expect(c.selected == false);
    try testing.expect(copies0 < f.record.copies);

    // Post-validation layout error resets every host field without a blit.
    c.len = 7;
    c.hist.clearRetainingCapacity();
    try c.hist.append(a, 77);
    c.anchor = 2;
    c.selected = true;
    c.nheld = 1;
    c.held[0] = 66;
    @memset(c.logits, 0x4321);
    const original_token = c.token_keys[1];
    c.token_keys[1] = null;
    const copies1 = f.record.copies;
    try testing.expectError(error.DiskLayout, hy4.snapshot.restoreChecked(&f.m, c, saved, &tokens));
    c.token_keys[1] = original_token;
    try equal(@as(u32, 0), c.len);
    try equal(@as(usize, 0), c.hist.items.len);
    try equal(@as(u32, 0), c.anchor);
    try expect(!c.selected);
    try equal(@as(u32, 0), c.nheld);
    try equal(@as(u32, 0), c.held[0]);
    try equal(@as(u16, 0), c.logits[0]);
    try equal(copies1, f.record.copies);

    // prepareCache reports the mismatch, resets, and never falls back to parked state.
    var s = try lanes.Stream.init(a, .{ .id = "hy4-prefix-ok", .prompt = &[_]u32{ 10, 11, 12, 13, 14 }, .max_new = 1, .reuse = .{ .saved = @ptrCast(saved), .at = 4 } });
    defer s.deinit(a);
    try equal(@as(u32, 4), hy4.snapshot.prepareCache(&f.m, &s, c, s.prompt()));
    try expect(!s.reuse_failed);
    try equal(@as(u32, 4), c.len);
    var bad_tokens = [_]u32{ 10, 11, 12, 99, 14 };
    var sb = try lanes.Stream.init(a, .{ .id = "hy4-prefix-bad", .prompt = &bad_tokens, .max_new = 1, .reuse = .{ .saved = @ptrCast(saved), .at = 4 } });
    defer sb.deinit(a);
    const copies2 = f.record.copies;
    try equal(@as(u32, 0), hy4.snapshot.prepareCache(&f.m, &sb, c, sb.prompt()));
    try expect(sb.reuse_failed);
    try equal(@as(?anyerror, error.KeptWordsDiffer), sb.reuse_error);
    try equal(@as(u32, 0), c.len);
    try equal(copies2, f.record.copies);
    const original_token2 = c.token_keys[1];
    c.token_keys[1] = null;
    var so = try lanes.Stream.init(a, .{ .id = "hy4-prefix-disk", .prompt = &[_]u32{ 10, 11, 12, 13, 14 }, .max_new = 1, .reuse = .{ .saved = @ptrCast(saved), .at = 4 } });
    defer so.deinit(a);
    const copies3 = f.record.copies;
    try equal(@as(u32, 0), hy4.snapshot.prepareCache(&f.m, &so, c, so.prompt()));
    try expect(so.reuse_failed);
    try equal(@as(?anyerror, error.DiskLayout), so.reuse_error);
    c.token_keys[1] = original_token2;
    try equal(@as(u32, 0), c.len);
    try equal(copies3, f.record.copies);
}
