//! Focused recording-Metal lifecycle checks for Hy4 snapshot reuse, cancelled prefill and cleanup.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const lanes = tf.lanes;
const hy4 = tf.hy4_flash;
const Model = @TypeOf(@as(hy4.Metal, undefined).model);
const Frame = @TypeOf(@as(hy4.Metal, undefined).frame);
const Weight = @FieldType(@TypeOf(@as(Model, undefined).head.vocab), "portable");
const LayerCache = std.meta.Elem(@FieldType(hy4.Metal, "lanes"));
const Block = std.meta.Elem(@FieldType(Model, "blocks"));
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
    lanes_owned: ?[]LayerCache = null,
    blocks_owned: ?[]Block = null,
    freed: bool = false,
    closed: bool = false,
    fn keep(f: *Fixture, b: mtl.Buffer) !mtl.Buffer {
        f.bufs.append(f.a, b) catch |err| {
            b.deinit();
            return err;
        };
        return b;
    }
    fn rawZero(comptime T: type, ptr: *T) void {
        @memset(std.mem.asBytes(ptr), 0);
    }
    fn validWeights(_: *Fixture, b: mtl.Buffer) Weight {
        return .{ .w = b, .scales = b, .biases = b, .n = 64, .k = 128 };
    }
    fn init(f: *Fixture, a: std.mem.Allocator, with_layers: bool, chunk: u32) !void {
        f.* = .{ .a = a, .record = .{ .gpa = a }, .m = undefined };
        rawZero(hy4.Metal, &f.m);
        f.m.caches = .empty;
        f.m.kept = null;
        errdefer {
            f.freeAll();
            f.record.deinit();
        }
        const dev = f.record.device();
        const queue = f.record.queue();
        const cap: usize = chunk;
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
            f.lanes_owned = try a.alloc(LayerCache, 2);
            for (f.lanes_owned.?) |*l| rawZero(LayerCache, l);
            f.m.lanes = f.lanes_owned.?;
        } else {
            f.m.sliding = &.{};
            f.m.lanes = &.{};
        }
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
        var ds: hy4.serve_draft.State = undefined;
        rawZero(hy4.serve_draft.State, &ds);
        ds.draft.width = 2;
        ds.draft.first = 1;
        f.m.draft_state = ds;
        f.m.caches = .empty;
        f.m.kept = null;
        rawZero(Model, &f.m.model);
        if (with_layers) {
            f.blocks_owned = try a.alloc(Block, 2);
            for (f.blocks_owned.?) |*b| rawZero(Block, b);
            f.m.model.blocks = f.blocks_owned.?;
        } else f.m.model.blocks = &.{};
        f.m.model.host.config.value.text_config.vocab_size = f.m.vocab;
        f.m.model.host.config.value.text_config.hidden_size = 1152;
        const wbuf = try f.keep(try dev.buffer(4 << 20, 0));
        const scratch = try f.keep(try dev.buffer(8 << 20, 0));
        f.m.model.head.vocab = .{ .portable = f.validWeights(wbuf) };
        f.m.model.head.embedding = .{ .affine = f.validWeights(wbuf) };
        var lookup: mtl.Pipeline = undefined;
        rawZero(mtl.Pipeline, &lookup);
        f.m.model.head.lookup = lookup;
        f.m.model.head.merge.shape = .{ .rows = 1, .width = 1152, .gates = 4, .eps = 1e-5, .gate_eps = 0, .post_magnitude = 0 };
        if (f.blocks_owned) |blocks| {
            const w = f.validWeights(wbuf);
            for (blocks, 0..) |*b, bi| {
                const hs = @TypeOf(b.attention.merge.shape);
                const shape: hs = .{ .rows = @intCast(bi + 1), .width = 1152, .gates = 4, .eps = 1e-5, .gate_eps = 0, .post_magnitude = 0 };
                b.attention.hidden = 1152;
                b.attention.query_rank = 128;
                b.attention.heads = 1;
                b.attention.epsilon = 1e-5;
                b.attention.merge = .{ .project = wbuf, .bias = wbuf, .scale = wbuf, .shape = shape };
                b.attention.norm = wbuf;
                b.attention.inputs = .{ .portable = .{ .q_a = w, .q_b = w, .kv_a = w, .gates = w } };
                b.attention.q_norm = wbuf;
                b.attention.kv_norm = wbuf;
                b.attention.o = .{ .portable = w };
                b.attention.o_norm = wbuf;
                b.attention.wk = wbuf;
                b.attention.wv = wbuf;
                b.attention.bits = 4;
                b.attention.sinks = wbuf;
                b.feed = .{ .dense = .{ .own = undefined, .merge = .{ .project = wbuf, .bias = wbuf, .scale = wbuf, .shape = shape }, .norm = wbuf, .gate = .{ .portable = w }, .up = .{ .portable = w }, .down = .{ .portable = w }, .output_norm = wbuf } };
                b.memory = null;
            }
        }
        rawZero(Frame, &f.m.frame);
        const Ref = @TypeOf(f.m.frame.streams[0]);
        var zoff: usize = 0;
        const nextRef = struct {
            fn get(off: *usize, b: mtl.Buffer) Ref {
                defer off.* += 256 << 10;
                return .{ .buffer = b, .offset = off.* };
            }
        };
        f.m.frame.streams = .{ nextRef.get(&zoff, scratch), nextRef.get(&zoff, scratch) };
        f.m.frame.capacity = chunk;
        f.m.frame.memory = &.{};
        f.m.frame.spare = &.{};
        inline for (@typeInfo(@TypeOf(f.m.frame.common)).@"struct".field_names) |name| {
            if (@FieldType(@TypeOf(f.m.frame.common), name) == Ref) @field(f.m.frame.common, name) = nextRef.get(&zoff, scratch);
        }
        const Shape = @TypeOf(f.m.frame.common.shape);
        f.m.frame.common.shape = try Shape.init(chunk, 1, 512);
        f.m.frame.common.capacity = f.m.frame.common.shape;
        f.m.frame.common.inner_capacity = 64;
        for (f.m.lanes, 0..) |*lane, l| {
            inline for (@typeInfo(@TypeOf(lane.rows)).@"struct".field_names) |name| {
                if (@FieldType(@TypeOf(lane.rows), name) == Ref) @field(lane.rows, name) = nextRef.get(&zoff, scratch);
            }
            lane.rows.capacity = if (f.m.sliding[l]) hy4.serve_window.capacity(f.m.capacity) else f.m.capacity;
        }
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
        if (f.lanes_owned) |l| {
            f.a.free(l);
            f.lanes_owned = null;
        }
        f.m.sliding = &.{};
        f.m.lanes = &.{};
        f.m.model.blocks = &.{};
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
        if (f.freed) return;
        f.freed = true;
        var it = f.m.caches.valueIterator();
        while (it.next()) |c| {
            c.*.deinit(f.a);
            f.a.destroy(c.*);
        }
        f.m.caches.deinit(f.a);
        f.m.caches = .empty;
        if (f.m.kept) |c| {
            c.deinit(f.a);
            f.a.destroy(c);
        }
        f.m.kept = null;
        for (f.bufs.items) |b| b.deinit();
        f.bufs.deinit(f.a);
        f.bufs = .empty;
        if (f.sliding_owned) |s| {
            f.a.free(s);
            f.sliding_owned = null;
        }
        if (f.lanes_owned) |l| {
            f.a.free(l);
            f.lanes_owned = null;
        }
        if (f.blocks_owned) |b| {
            f.a.free(b);
            f.blocks_owned = null;
        }
        if (f.m.ix_tokens.len > 0) f.a.free(f.m.ix_tokens);
        if (f.m.ix_counts.len > 0) f.a.free(f.m.ix_counts);
        f.m.ix_tokens = &.{};
        f.m.ix_counts = &.{};
    }
    fn cleanup(f: *Fixture) void {
        if (f.closed) return;
        f.closed = true;
        f.freeAll();
        f.record.deinit();
    }
    fn closeChecked(f: *Fixture) !void {
        if (f.closed) return;
        f.freeAll();
        errdefer f.cleanup();
        try expect(f.record.bad == 0);
        try f.record.check();
        try equal(@as(usize, 0), f.record.live());
        try f.record.allFreed();
        f.closed = true;
        f.record.deinit();
    }
    fn paintBuffer(b: mtl.Buffer, salt: u32) void {
        for (b.slice(u32, b.length() / 4), 0..) |*word, i| word.* = salt << 24 | @as(u32, @intCast(i & 0xffffff));
    }
    fn paintCache(f: *Fixture, c: *hy4.Cache, salt: u32) void {
        _ = f;
        for (c.kv, 0..) |b, l| paintBuffer(b, salt +% @as(u32, @intCast(l * 31)));
        for (c.token_keys, 0..) |b, l| if (b) |x| paintBuffer(x, salt +% 1 +% @as(u32, @intCast(l * 31)));
        for (c.group_keys, 0..) |b, l| if (b) |x| paintBuffer(x, salt +% 2 +% @as(u32, @intCast(l * 31)));
    }
};
fn promptTokens() [3]u32 {
    return .{ 10, 11, 12 };
}
fn standCache(f: *Fixture, c: *hy4.Cache, tokens: []const u32) !void {
    f.paintCache(c, 0x20);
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
    try checkMediaFailure(&f);
    try f.closeChecked();
}
fn checkMediaFailure(f: *Fixture) !void {
    const a = f.a;
    const tokens = promptTokens();
    const images = [_]Image{.{ .pixels = &.{}, .gh = 4, .gw = 4, .at = 2, .tokens = 1 }};
    const base_alive = f.alive();
    // Parked-cache reuse is consumed and freed; the stream is not left owned.
    f.m.kept = try f.m.newCache();
    try standCache(f, f.m.kept.?, tokens[0..1]);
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
    try standCache(f, src_cache, tokens[0..2]);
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
    saved: ?*hy4.snapshot.State = null,
    save_error: ?anyerror = null,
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
        self.prefix.saved = hy4.snapshot.save(self.metal, c, at) catch |err| blk: {
            self.prefix.save_error = err;
            break :blk null;
        };
    }
};
fn expectPrefix(f: *Fixture, c: *hy4.Cache, saved: *hy4.snapshot.State, l: hy4.snapshot_layout.Layout) !void {
    const bytes = saved.buf.contents()[0..saved.bytes];
    var off = l.metadata;
    for (c.kv, c.token_keys, c.group_keys, f.m.sliding) |kv, tk, gk, slide| {
        const size: usize = if (slide) l.tail else l.kv;
        try testing.expectEqualSlices(u8, bytes[off..][0..size], kv.contents()[0..size]);
        off += size;
        if (tk) |t| {
            try testing.expectEqualSlices(u8, bytes[off..][0..l.token], t.contents()[0..l.token]);
            off += l.token;
            if (gk) |g| {
                try testing.expectEqualSlices(u8, bytes[off..][0..l.group], g.contents()[0..l.group]);
                off += l.group;
            }
        }
    }
    try equal(bytes.len, off);
}
fn expectSamePrefix(f: *Fixture, rc: *hy4.Cache, fc: *hy4.Cache, l: hy4.snapshot_layout.Layout) !void {
    for (rc.kv, fc.kv, f.m.sliding) |a, b, slide| {
        const size: usize = if (slide) l.tail else l.kv;
        try testing.expectEqualSlices(u8, b.contents()[0..size], a.contents()[0..size]);
    }
    for (rc.token_keys, fc.token_keys) |a, b| if (a) |x| if (b) |y| try testing.expectEqualSlices(u8, y.contents()[0..l.token], x.contents()[0..l.token]);
    for (rc.group_keys, fc.group_keys) |a, b| if (a) |x| if (b) |y| try testing.expectEqualSlices(u8, y.contents()[0..l.group], x.contents()[0..l.group]);
}
test "hy4 lifecycle: cancelled prefill saves prefix, cleans ownership, and retried continuation matches fresh" {
    const a = testing.allocator;
    const chunk: u32 = 64;
    const prompt_len = 71;
    const at_cancel: u32 = 64;
    var tokens: [prompt_len]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(10 + i % 200);
    var cycle: usize = 0;
    while (cycle < 2) : (cycle += 1) {
        var f: Fixture = undefined;
        try f.init(a, true, chunk);
        defer f.cleanup();
        const base_alive = f.alive();
        const seeded = try f.m.newCache();
        f.paintCache(seeded, 0x20);
        f.m.kept = seeded;
        const kv_tag = seeded.kv[1].slice(u32, 1)[0];
        const token_tag = seeded.token_keys[1].?.slice(u32, 1)[0];
        const group_tag = seeded.group_keys[1].?.slice(u32, 1)[0];
        try expect(kv_tag != token_tag and kv_tag != group_tag and token_tag != group_tag);
        var cancel: CancelState = .{};
        var hook: Hook = .{ .metal = &f.m };
        var s = try lanes.Stream.init(a, .{ .id = "hy4-cancel", .prompt = &tokens, .max_new = 1, .cancel_check = .{ .ptr = &cancel, .check = CancelState.check }, .reuse = .{ .marks = &.{}, .hook = .{ .ptr = &hook, .at = Hook.interrupted, .interrupted = Hook.interrupted } } });
        defer s.deinit(a);
        defer if (hook.prefix.saved) |saved| hy4.snapshot.drop(&f.m, saved);
        try testing.expectError(error.Cancelled, hy4.snapshot.prefill(&f.m, &s));
        try equal(@as(usize, 1), hook.calls);
        try equal(at_cancel, hook.at_seen);
        try equal(at_cancel, hook.prefix.len);
        try equal(@as(usize, at_cancel), hook.prefix.hist_len);
        try expect(hook.prefix.save_error == null);
        const saved = hook.prefix.saved.?;
        try equal(@as(usize, 0), f.m.caches.count());
        try expect(f.m.kept == null);
        try equal(base_alive + 1, f.alive());
        const l = try hy4.snapshot_layout.layout(hy4.snapshot.spec(&f.m), at_cancel);
        try equal(l.image, saved.bytes);
        const poisoned = try f.m.newCache();
        f.paintCache(poisoned, 0xa5);
        f.m.kept = poisoned;
        var retry_stream = try lanes.Stream.init(a, .{ .id = "hy4-retry", .prompt = &tokens, .max_new = 1, .reuse = .{ .saved = @ptrCast(saved), .at = at_cancel } });
        defer retry_stream.deinit(a);
        try hy4.snapshot.prefill(&f.m, &retry_stream);
        try equal(at_cancel, retry_stream.cached);
        try expect(!retry_stream.reuse_failed);
        const rc = f.m.caches.get(&retry_stream).?;
        try expectPrefix(&f, rc, saved, l);
        var f2: Fixture = undefined;
        try f2.init(a, true, chunk);
        defer f2.cleanup();
        const fresh_cache = try f2.m.newCache();
        f2.paintCache(fresh_cache, 0x20);
        f2.m.kept = fresh_cache;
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
        try expectSamePrefix(&f, rc, fc, l);
        f.releaseStream(&retry_stream);
        f2.releaseStream(&fresh_stream);
        hy4.snapshot.drop(&f.m, saved);
        hook.prefix.saved = null;
        try f.closeChecked();
        try f2.closeChecked();
    }
}
test "hy4 lifecycle: fixture init allocation failures release every acquired resource" {
    const a = testing.allocator;
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_index });
        var f: Fixture = undefined;
        if (f.init(failing.allocator(), true, 1)) |_| {
            defer f.cleanup();
            try f.closeChecked();
            break;
        } else |err| {
            try equal(@as(anyerror, error.OutOfMemory), err);
        }
    }
    try testing.expect(fail_index > 5);
}
test "hy4 lifecycle: closeChecked is single-use after a failed assertion and rejects unenrolled buffers" {
    const a = testing.allocator;
    var f: Fixture = undefined;
    try f.init(a, true, 1);
    defer f.cleanup();
    f.record.bad = 1;
    try testing.expectError(error.TestUnexpectedResult, f.closeChecked());
    try expect(f.closed);
    f.cleanup();
    var g: Fixture = undefined;
    try g.init(a, false, 1);
    defer g.cleanup();
    _ = try g.record.device().buffer(64, 0);
    try g.record.check();
    try testing.expectError(error.TestUnexpectedResult, g.closeChecked());
    try expect(g.closed);
}
test "hy4 lifecycle: early KeptWordsDiffer leaves prior cache intact while DiskLayout and prepareCache reset it" {
    const a = testing.allocator;
    var f: Fixture = undefined;
    try f.init(a, true, 1);
    defer f.cleanup();
    try checkRestoreFailures(&f);
    try f.closeChecked();
}
fn checkRestoreFailures(f: *Fixture) !void {
    const a = f.a;
    const tokens = [4]u32{ 10, 11, 12, 13 };
    const src_cache = try f.m.newCache();
    defer {
        src_cache.deinit(a);
        a.destroy(src_cache);
    }
    try standCache(f, src_cache, &tokens);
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
