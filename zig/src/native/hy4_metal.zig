//! Hy4-flash served by the lane host on Metal
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const lanes = tf.lanes;
const hy4 = tf.hy4_flash;
const pc = api.prompt_cache;
const disk = @import("hy4_disk.zig");
const cache_fit = @import("cache_fit.zig");
const contextFor = @import("hy4_context.zig").contextFor;

const Host = struct {
    gpa: std.mem.Allocator,
    metal: *hy4.Metal,
    resident: ?mtl.resident.Resident = null, // every buffer wired between requests (the idle ticker keeps it)
    warm: mtl.keepalive.Target = undefined,
    config: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    cache: ?pc.Store = null, // exact prompt/conversation states, with their optional native disk tier

    fn keepReply(ctx: *anyopaque, s: *lanes.Stream, stands: u32) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        const store = if (h.cache) |*c| c else return;
        if (s.images.len > 0) return; // these ids do not name the pictures; the parked cache keeps the reply
        const prompt: u32 = @intCast(s.prompt_len);
        const tokens = s.context.items;
        if (stands < prompt or tokens.len <= prompt or stands + 1 < tokens.len or stands > tokens.len) return;
        if (s.cache_len != stands) return;
        const cache = h.metal.cacheOf(s) catch return;
        if (cache.len != stands or cache.hist.items.len != stands or !std.mem.eql(u32, cache.hist.items, tokens[0..stands])) return;
        api.cache_modes.validate(s.decode_spans) catch return;
        const spans = api.cache_modes.reply(h.gpa, s.decode_spans, prompt, stands) catch |err| {
            std.log.warn("hy4: reply snapshot spans could not be built ({s})", .{@errorName(err)});
            return;
        };
        defer h.gpa.free(spans);
        if (!store.keepBorn(tokens, prompt, stands, s, s.chunks, spans) and store.budget != 0) std.log.warn("hy4: the reply snapshot could not be kept", .{});
    }

    fn deinitCache(h: *Host) void {
        if (h.cache) |*store| {
            const rows = store.disk;
            store.deinit();
            if (rows) |r| r.deinit(); // after the store: its entries leave the write queue as they go
            h.cache = null;
        }
    }

    fn close(ctx: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.stop();
        h.deinitCache();
        h.core.deinit();
        h.config.deinit(h.gpa);
        h.metal.follow = null;
        if (h.resident) |*r| r.deinit();
        h.metal.deinit();
        h.gpa.destroy(h);
    }
};

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (try o.slideRefusal(a, "Macs")) |why| {
        problem.* = why;
        return null;
    }
    if (o.loops != null) {
        problem.* = "--loops: Hy4-flash has no recurrent loop; serve without --loops";
        return null;
    }
    if (@import("metal_spill.zig").refusal(o)) |why| {
        problem.* = why;
        return null;
    }
    const disk_wanted = o.learn_conversations or o.spill != .off;
    if (o.learn != null and !disk_wanted) {
        problem.* = "--learn learns shared prompt prefixes on other Metal families; Hy4-flash keeps exact conversation states with --learn-conversations: serve with it, or without --learn";
        return null;
    }
    if (disk_wanted and o.learn == null) {
        problem.* = "Hy4-flash's disk conversation states need --learn-dir (or --spill-gib's store): serve with a disk directory or without --learn-conversations";
        return null;
    }
    const asked = try contextFor(a, io, o, problem) orelse return null;
    const capacity = hy4.cache_slots.of(asked);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const metal = hy4.Metal.init(gpa, io, o.dir, .{ .capacity = capacity, .vision = pictureLimits(o.vision), .drafts = o.drafts }) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "the native Hy4-flash engine cannot load this checkpoint ({s})", .{@errorName(err)});
        return null;
    };
    errdefer metal.deinit();
    const stream_bytes = metal.cacheBytes(capacity) + metal.scores.length();
    std.log.info("hy4: {d}-token window, {d:.1} GiB of caches and index scores a stream", .{ asked, @as(f64, @floatFromInt(stream_bytes)) / (1 << 30) });
    try metal.warm();
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.metal = metal;
    h.cache = null;
    h.config = try lanes.Config.init(gpa, metal.facts(), if (o.drafts) hy4.max_window else 1, if (o.drafts) hy4.max_window - 1 else 0);
    errdefer h.config.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config, metal.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .lanes = 1, .context_window = asked, .prefill_step = metal.chunk, .decode_share = o.decode_share, .structures = true, .logprobs = true });
    if (metal.vision) |v| h.host.info_.vision = .{
        .ctx = v,
        .prepare = prepareImage,
        .image_token = v.c.image_token,
        .markers = &v.markers,
        .image_tokens = v.limits.image_tokens,
        .max_images = v.limits.max_images,
        .image_share = o.vision.?.image_share,
    };
    var why: []const u8 = "";
    const plan = cache_fit.budgetBeside(o.prompt_cache_gib, o.prompt_cache_over_cap, metal.device.maxWorkingSet() -| metal.device.allocated() -| cache_fit.MARGIN, 0, a, &why, "") catch |err| {
        if (err == error.CacheOverCap) problem.* = why;
        return err;
    };
    h.host.info_.prompt_cache_plan = plan;
    if (plan.budget_bytes > 0) {
        h.cache = pc.Store.init(gpa, .{ .ptr = metal, .vtable = &.{ .bytes = hy4.snapshot.snapBytes, .save = hy4.snapshot.snapSave, .restore = hy4.snapshot.snapRestore, .drop = hy4.snapshot.snapDrop, .rows = &disk.image } }, .{ .lookahead = 1, .chunk = metal.chunk, .warm = .on, .min_prompt = 0 }, plan.budget_bytes);
        h.host.cache = &h.cache.?;
        metal.release_hook = .{ .ctx = h, .kept = Host.keepReply };
    }
    errdefer h.deinitCache();
    h.host.advertiseCache(if (h.cache) |*store| store else null);
    if (disk_wanted) {
        const store = if (h.cache) |*c| c else {
            problem.* = "Hy4-flash's disk conversation states need a nonzero --prompt-cache-gib beside their disk store";
            return null;
        };
        try disk.attach(metal, io, a, o, o.learn.?, store, asked);
    }
    // weights, scratch and the kept caches in one residency set: idle GPU pages otherwise cost seconds to come back
    var list: std.ArrayList(mtl.Buffer) = .empty;
    defer list.deinit(gpa);
    try metal.residentBuffers(&list);
    h.resident = try mtl.resident.Resident.hold(gpa, io, metal.device, metal.queue, list.items, "hy4");
    if (h.resident) |*r| {
        metal.follow = r.follow();
        h.warm = r.target();
    } else h.warm = .{ .queue = metal.queue };
    h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}

/// The flags' limits; a request's budget holds one full 2048 x 2048 picture unless a flag says otherwise.
fn pictureLimits(asked: ?api.VisionOpen) ?hy4.vision_config.Limits {
    const v = asked orelse return null;
    return .{ .image_tokens = if (v.image_tokens_set) v.image_tokens else (hy4.vision_config.Limits{}).image_tokens, .max_images = v.max_images };
}

fn prepareImage(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
    const v: *hy4.vision.Vision = @ptrCast(@alignCast(ctx));
    const p = try v.prepare(a, bytes, max_tokens);
    return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
}

const LifecycleFixture = if (@hasDecl(mtl, "Record")) struct {
    const Self = @This();

    record: mtl.Record,
    metal: hy4.Metal,
    cache: *hy4.Cache,

    fn init(self: *Self, a: std.mem.Allocator) !void {
        return self.sized(a, 8);
    }

    fn sized(self: *Self, a: std.mem.Allocator, capacity: u32) !void {
        self.record = .{ .gpa = a };
        errdefer self.record.deinit();
        self.metal = undefined;
        self.metal.gpa = a;
        self.metal.device = self.record.device();
        self.metal.queue = self.record.queue();
        self.metal.capacity = capacity;
        self.metal.chunk = 512;
        self.metal.vocab = 8;
        self.metal.draft_state = hy4.serve_draft.State.stub(2, 1);
        self.metal.sliding = try a.dupe(bool, &.{ true, false });
        errdefer a.free(self.metal.sliding);
        self.metal.caches = .empty;
        self.metal.kept = null;
        self.metal.release_hook = null;
        self.metal.releasing = null;
        self.metal.follow = null;
        self.metal.vision = null;
        self.cache = try self.metal.newCache();
    }

    fn deinit(self: *Self) void {
        self.cache.deinit(self.metal.gpa);
        self.metal.gpa.destroy(self.cache);
        self.metal.caches.deinit(self.metal.gpa);
        self.metal.gpa.free(self.metal.sliding);
        self.record.deinit();
    }

    /// Every word names its layer and its own place in the buffer, so no two rows are alike.
    fn paint(buffer: mtl.Buffer, salt: u8) void {
        for (buffer.slice(u32, buffer.length() / 4), 0..) |*word, i| word.* = @as(u32, salt) << 24 | @as(u32, @intCast(i));
    }

    fn paintCache(self: *Self) void {
        for (self.cache.kv, 0..) |buffer, layer| paint(buffer, @intCast(17 + layer * 31));
        for (self.cache.token_keys, 0..) |buffer, layer| if (buffer) |b| paint(b, @intCast(73 + layer * 31));
        for (self.cache.group_keys, 0..) |buffer, layer| if (buffer) |b| paint(b, @intCast(131 + layer * 31));
    }

    fn stand(self: *Self, tokens: []const u32) !void {
        self.paintCache();
        const at: u32 = @intCast(tokens.len - 1);
        self.cache.len = at;
        try self.cache.hist.appendSlice(self.metal.gpa, tokens[0..at]);
        self.cache.anchor = at - 1;
        self.cache.selected = true;
        for (self.cache.logits, 0..) |*logit, i| logit.* = @intCast(0x3f80 + i);
    }

    fn scramble(self: *Self) void {
        for (self.cache.kv) |buffer| @memset(buffer.contents()[0..buffer.length()], 0xa5);
        for (self.cache.token_keys) |buffer| if (buffer) |b| @memset(b.contents()[0..b.length()], 0xa5);
        for (self.cache.group_keys) |buffer| if (buffer) |b| @memset(b.contents()[0..b.length()], 0xa5);
        self.cache.hist.clearRetainingCapacity();
        @memset(self.cache.logits, 0);
        self.cache.len = 0;
        self.cache.anchor = 0;
        self.cache.selected = false;
        self.cache.held = @splat(0);
        self.cache.nheld = 0;
    }
} else struct {};
fn lifecycleSnapshots(metal: *hy4.Metal, comptime with_rows: bool) pc.Snapshots {
    return .{ .ptr = metal, .vtable = &.{
        .bytes = hy4.snapshot.snapBytes,
        .save = hy4.snapshot.snapSave,
        .restore = hy4.snapshot.snapRestore,
        .drop = hy4.snapshot.snapDrop,
        .rows = if (with_rows) &disk.image else null,
    } };
}
fn lifecycleRules() pc.Rules {
    return .{ .lookahead = 1, .chunk = hy4.prompt_rows, .warm = .on, .min_prompt = 0 };
}
fn replyLifecycle() !void {
    const a = std.testing.allocator;
    const tokens = [5]u32{ 10, 20, 30, 40, 50 };
    const at: u32 = @intCast(tokens.len - 1);
    var cached: LifecycleFixture = undefined;
    try cached.init(a);
    defer cached.deinit();
    try cached.stand(&tokens);
    var control: LifecycleFixture = undefined;
    try control.init(a);
    defer control.deinit();
    try control.stand(&tokens);

    var cached_host: Host = undefined;
    cached_host.gpa = a;
    cached_host.metal = &cached.metal;
    cached_host.cache = pc.Store.init(a, lifecycleSnapshots(&cached.metal, false), lifecycleRules(), hy4.snapshot.bytes(&cached.metal, at));
    defer cached_host.deinitCache();
    cached.metal.release_hook = .{ .ctx = &cached_host, .kept = Host.keepReply };
    var control_host: Host = undefined;
    control_host.gpa = a;
    control_host.metal = &control.metal;
    control_host.cache = pc.Store.init(a, lifecycleSnapshots(&control.metal, false), lifecycleRules(), 0);
    defer control_host.deinitCache();
    control.metal.release_hook = .{ .ctx = &control_host, .kept = Host.keepReply };

    var stream = try lanes.Stream.init(a, .{ .id = "hy4-reply", .prompt = tokens[0..2], .max_new = 2 });
    defer stream.deinit(a);
    try stream.context.appendSlice(a, tokens[2..]);
    stream.cache_len = at;
    stream.finished = true;
    stream.reason = .stop;
    try cached.metal.caches.put(a, &stream, cached.cache);
    try control.metal.caches.put(a, &stream, control.cache);
    const cached_backend = cached.metal.backend();
    cached_backend.vtable.release(cached_backend.ptr, &stream);
    const control_backend = control.metal.backend();
    control_backend.vtable.release(control_backend.ptr, &stream);

    try std.testing.expectEqual(@as(usize, 0), control_host.cache.?.entries.items.len); // the zero-budget live control keeps nothing
    try std.testing.expectEqual(@as(usize, 0), cached_host.cache.?.counts.failed);
    try std.testing.expectEqual(@as(usize, 1), cached_host.cache.?.entries.items.len);
    const entry = cached_host.cache.?.entries.items[0];
    try std.testing.expectEqual(at, entry.at);
    try std.testing.expectEqual(@as(u32, 2), entry.born);
    try std.testing.expectEqualSlices(u32, &tokens, entry.tokens);

    const saved: *hy4.snapshot.State = @ptrCast(@alignCast(entry.saved));
    cached.scramble();
    try hy4.snapshot.restore(&cached.metal, cached.cache, saved);
    const expected = try hy4.snapshot.save(&control.metal, control.cache, at);
    defer hy4.snapshot.drop(&control.metal, expected);
    const roundtrip = try hy4.snapshot.save(&cached.metal, cached.cache, at);
    defer hy4.snapshot.drop(&cached.metal, roundtrip);
    try std.testing.expectEqualSlices(u8, expected.buf.contents()[0..expected.bytes], roundtrip.buf.contents()[0..roundtrip.bytes]);
}

test "hy4 lifecycle: a completed reply restores byte-equal to the zero-budget control" {
    if (comptime @hasDecl(mtl, "Record")) return replyLifecycle();
    return error.SkipZigTest;
}

fn startupLifecycle() !void {
    const a = std.testing.allocator;
    var fixture: LifecycleFixture = undefined;
    try fixture.init(a);
    defer fixture.deinit();
    var host: Host = undefined;
    host.gpa = a;
    host.metal = &fixture.metal;
    host.cache = pc.Store.init(a, lifecycleSnapshots(&fixture.metal, true), lifecycleRules(), 1 << 20);
    defer host.deinitCache();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(root);
    _ = try pc.rows.attach(a, &host.cache.?, .{
        .root = root,
        .identity = 281,
        .cap = 1 << 20,
        .floor = 0,
        .daily = 1 << 20,
        .lookahead = 1,
        .spill = .off,
        .sync_writes = true,
    });
    const Inject = struct {
        fn afterAttach(h: *Host) !void {
            errdefer h.deinitCache();
            return error.InjectedHy4StartupFailure;
        }
    };
    try std.testing.expectError(error.InjectedHy4StartupFailure, Inject.afterAttach(&host));
    try std.testing.expect(host.cache == null);
}

test "hy4 startup: an injected failure after disk attach never stops freed rows" {
    if (comptime @hasDecl(mtl, "Record")) return startupLifecycle();
    return error.SkipZigTest;
}

fn snapshotSafetyLifecycle() !void {
    const a = std.testing.allocator;
    const tokens = [5]u32{ 10, 20, 30, 40, 50 };
    const at: u32 = 4;
    var f: LifecycleFixture = undefined;
    try f.init(a);
    defer f.deinit();
    try f.stand(&tokens);
    f.cache.nheld = 1;
    f.cache.held[0] = 77;
    const saved = try hy4.snapshot.save(&f.metal, f.cache, at);
    defer hy4.snapshot.drop(&f.metal, saved);

    // 1. st.at >= ids.len skips kept-prefix reuse and resets every host field cleanly with zero GPU copies.
    var short = try lanes.Stream.init(a, .{ .id = "hy4-short", .prompt = tokens[0..4], .max_new = 1 });
    defer short.deinit(a);
    short.reuse.saved = @ptrCast(saved);
    const copies_before = f.record.copies;
    try std.testing.expectEqual(@as(u32, 0), hy4.snapshot.prepareCache(&f.metal, &short, f.cache, short.prompt()));
    try std.testing.expect(short.reuse_failed);
    try std.testing.expectEqual(@as(?anyerror, error.SnapshotOutOfStep), short.reuse_error);
    try std.testing.expectEqual(copies_before, f.record.copies);
    try std.testing.expectEqual(@as(u32, 0), f.cache.len);
    try std.testing.expectEqual(@as(usize, 0), f.cache.hist.items.len);
    try std.testing.expectEqual(@as(u32, 0), f.cache.anchor);
    try std.testing.expect(!f.cache.selected);
    try std.testing.expectEqual(@as(u32, 0), f.cache.nheld);
    try std.testing.expectEqual(@as(u32, 0), f.cache.held[0]);

    // 2. KeptWordsDiffer is caught before any GPU blit and resets all host fields.
    const wrong = [5]u32{ 10, 99, 30, 40, 50 };
    var mismatch = try lanes.Stream.init(a, .{ .id = "hy4-mismatch", .prompt = &wrong, .max_new = 1 });
    defer mismatch.deinit(a);
    mismatch.reuse.saved = @ptrCast(saved);
    f.cache.anchor = 3;
    f.cache.selected = true;
    try std.testing.expectEqual(@as(u32, 0), hy4.snapshot.prepareCache(&f.metal, &mismatch, f.cache, mismatch.prompt()));
    try std.testing.expect(mismatch.reuse_failed);
    try std.testing.expectEqual(@as(?anyerror, error.KeptWordsDiffer), mismatch.reuse_error);
    try std.testing.expectEqual(copies_before, f.record.copies);
    try std.testing.expectEqual(@as(u32, 0), f.cache.anchor);
    try std.testing.expect(!f.cache.selected);

    // 3. Guarded group_keys: at < 4 works when group_keys is null; at >= 4 returns DiskLayout instead of crashing.
    const saved_group = f.cache.group_keys[1];
    f.cache.group_keys[1] = null;
    defer f.cache.group_keys[1] = saved_group;
    try std.testing.expectError(error.DiskLayout, hy4.snapshot.restore(&f.metal, f.cache, saved));
    f.cache.len = 3;
    f.cache.hist.clearRetainingCapacity();
    try f.cache.hist.appendSlice(a, tokens[0..3]);
    f.cache.anchor = 2;
    const pre_group = try hy4.snapshot.save(&f.metal, f.cache, 3);
    defer hy4.snapshot.drop(&f.metal, pre_group);
    try hy4.snapshot.restore(&f.metal, f.cache, pre_group);
}

fn releaseAndDiskScatterLifecycle() !void {
    const a = std.testing.allocator;
    const tokens = [5]u32{ 10, 20, 30, 40, 50 };
    const at: u32 = 4;
    var f: LifecycleFixture = undefined;
    try f.init(a);
    defer f.deinit();
    try f.stand(&tokens);

    // 1. releaseFn removes stream from caches before invoking hook; double release is a safe no-op.
    const Probe = struct {
        metal: *hy4.Metal,
        saw_absent: bool = false,
        calls: usize = 0,
        fn kept(ctx: *anyopaque, s: *lanes.Stream, _: u32) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.calls += 1;
            self.saw_absent = !self.metal.caches.contains(s);
        }
    };
    var probe: Probe = .{ .metal = &f.metal };
    f.metal.release_hook = .{ .ctx = &probe, .kept = Probe.kept };
    var s = try lanes.Stream.init(a, .{ .id = "hy4-rel", .prompt = tokens[0..2], .max_new = 2 });
    defer s.deinit(a);
    try s.context.appendSlice(a, tokens[2..]);
    s.cache_len = at;
    s.finished = true;
    s.reason = .stop;
    try f.metal.caches.put(a, &s, f.cache);
    const be = f.metal.backend();
    be.vtable.release(be.ptr, &s);
    be.vtable.release(be.ptr, &s);
    try std.testing.expectEqual(@as(usize, 1), probe.calls);
    try std.testing.expect(probe.saw_absent);

    // 2. keepReply refuses mismatched cache_len or diverged context tokens.
    var host: Host = undefined;
    host.gpa = a;
    host.metal = &f.metal;
    host.cache = pc.Store.init(a, lifecycleSnapshots(&f.metal, false), lifecycleRules(), hy4.snapshot.bytes(&f.metal, at));
    defer host.deinitCache();
    f.metal.release_hook = .{ .ctx = &host, .kept = Host.keepReply };
    f.metal.kept = null;
    try f.metal.caches.put(a, &s, f.cache);
    s.cache_len = at - 1;
    be.vtable.release(be.ptr, &s);
    try std.testing.expectEqual(@as(usize, 0), host.cache.?.entries.items.len);
    f.metal.kept = null;
    try f.metal.caches.put(a, &s, f.cache);
    s.cache_len = at;
    s.context.items[2] = 999;
    be.vtable.release(be.ptr, &s);
    try std.testing.expectEqual(@as(usize, 0), host.cache.?.entries.items.len);

    // 3. hy4_disk.scatter rejects foreign header before writing st.buf and accepts split valid headers.
    const src = try hy4.snapshot.save(&f.metal, f.cache, at);
    defer hy4.snapshot.drop(&f.metal, src);
    const dst = try hy4.snapshot.blank(&f.metal, at);
    defer hy4.snapshot.drop(&f.metal, dst);
    const bad = try a.dupe(u8, src.buf.contents()[0..src.bytes]);
    defer a.free(bad);
    bad[0] ^= 0xff;
    const all_range = [_]pc.rows.image.Range{.{ .off = 0, .len = src.bytes }};
    try std.testing.expectError(error.DiskLayout, disk.image.scatter(&f.metal, @ptrCast(dst), &all_range, bad));
    for (dst.buf.contents()[0..@sizeOf(hy4.snapshot_layout.Header)]) |byte| try std.testing.expectEqual(@as(u8, 0), byte);
    const split = @sizeOf(hy4.snapshot_layout.Header) / 2;
    const split_ranges = [_]pc.rows.image.Range{ .{ .off = 0, .len = split }, .{ .off = split, .len = src.bytes - split } };
    try disk.image.scatter(&f.metal, @ptrCast(dst), &split_ranges, src.buf.contents()[0..src.bytes]);
    _ = try hy4.snapshot.decodeHeader(&f.metal, dst);
}

/// A pass that held every draft is saved and restored; one more than the drafter makes is refused.
fn fullDraftsLifecycle(first: u32, most: u32) !void {
    const at: u32 = 4;
    var f: LifecycleFixture = undefined;
    try f.init(std.testing.allocator);
    defer f.deinit();
    f.metal.draft_state.?.draft.first = first;
    try std.testing.expectEqual(most, f.metal.draftCount()); // of the fixture's two slots
    try f.stand(&.{ 10, 20, 30, 40, 50 });
    f.cache.held[0..2].* = .{ 77, 78 };
    f.cache.nheld = most;
    const saved = try hy4.snapshot.save(&f.metal, f.cache, at);
    defer hy4.snapshot.drop(&f.metal, saved);
    f.cache.nheld = 0;
    f.cache.held = @splat(0);
    try hy4.snapshot.restore(&f.metal, f.cache, saved);
    try std.testing.expectEqual(most, f.cache.nheld);
    try std.testing.expectEqualSlices(u32, ([_]u32{ 77, 78 })[0..most], f.cache.held[0..most]);
    f.cache.nheld = most + 1;
    try std.testing.expectError(error.SnapshotOutOfStep, hy4.snapshot.save(&f.metal, f.cache, at));
}

test "hy4 lifecycle: a reply that ends on a full set of drafts is kept, for DFly2 and DFly2.1" {
    if (comptime !@hasDecl(mtl, "Record")) return error.SkipZigTest;
    try fullDraftsLifecycle(1, 1);
    try fullDraftsLifecycle(0, 2);
}

/// `rows`: the chunk a nearly full buffer makes room for.
fn slidingWindowLifecycle(rows: u32) !void {
    const a = std.testing.allocator;
    const w = hy4.serve_window;
    const at: u32 = w.slots - 84;
    const tokens = try a.alloc(u32, at + 1);
    defer a.free(tokens);
    for (tokens, 0..) |*t, i| t.* = @intCast(i % 8);
    var moved: LifecycleFixture = undefined;
    try moved.sized(a, w.slots + 1024);
    defer moved.deinit();
    try moved.stand(tokens);
    var control: LifecycleFixture = undefined;
    try control.sized(a, w.slots + 1024);
    defer control.deinit();
    try control.stand(tokens);
    moved.cache.anchor = 0;
    control.cache.anchor = 0;

    // the sliding layer (0) is short, the sparse one whole; a chunk that still fits moves nothing
    const key = hy4.snapshot_layout.index_width * 2;
    try std.testing.expectEqual(@as(usize, w.slots) * hy4.key_width * 2, moved.cache.kv[0].length());
    try std.testing.expectEqual(@as(usize, w.slots + 1024) * hy4.key_width * 2, moved.cache.kv[1].length());
    try std.testing.expectEqual(@as(usize, w.slots) * key, moved.cache.token_keys[1].?.length());
    try w.makeRoom(&moved.metal, moved.cache, 84);
    try std.testing.expectEqual(@as(u32, 0), moved.cache.base);
    try w.makeRoom(&moved.metal, moved.cache, rows);
    const base = moved.cache.base;
    try std.testing.expect(base > 0 and base % 512 == 0 and at + rows - base <= w.slots);
    const row = hy4.key_width * 2;
    const old = control.cache.kv[0].contents()[0..control.cache.kv[0].length()];
    const new = moved.cache.kv[0].contents()[0..moved.cache.kv[0].length()];
    try std.testing.expectEqualSlices(u8, old[base * row .. at * row], new[0 .. (at - base) * row]);
    const old_keys = control.cache.token_keys[1].?.contents()[0..control.cache.token_keys[1].?.length()];
    const new_keys = moved.cache.token_keys[1].?.contents()[0..moved.cache.token_keys[1].?.length()];
    try std.testing.expectEqualSlices(u8, old_keys[base * key .. at * key], new_keys[0 .. (at - base) * key]);
    @memset(new[(at - base) * row ..], 0xa5); // the move leaves old rows behind; reading them must show
    @memset(new_keys[(at - base) * key ..], 0xa5);

    // a saved state is the same bytes either way, and comes back with its rows at slot 0
    const expected = try hy4.snapshot.save(&control.metal, control.cache, at);
    defer hy4.snapshot.drop(&control.metal, expected);
    const saved = try hy4.snapshot.save(&moved.metal, moved.cache, at);
    defer hy4.snapshot.drop(&moved.metal, saved);
    try std.testing.expectEqualSlices(u8, expected.buf.contents()[0..expected.bytes], saved.buf.contents()[0..saved.bytes]);
    const tail = hy4.snapshot_layout.tailStart(at);
    const l = try hy4.snapshot_layout.layout(hy4.snapshot.spec(&moved.metal), at);
    try std.testing.expect(moved.cache.base != 0 and tail > moved.cache.base);
    try std.testing.expectEqualSlices(u8, old[tail * row .. at * row], saved.buf.contents()[l.metadata..][0..l.tail]);
    moved.scramble();
    try hy4.snapshot.restore(&moved.metal, moved.cache, saved);
    try std.testing.expectEqual(tail, moved.cache.base);
    try std.testing.expectEqualSlices(u8, old[tail * row .. at * row], new[0 .. (at - tail) * row]);
    try std.testing.expectEqualSlices(u8, old_keys[tail * key .. at * key], new_keys[0 .. (at - tail) * key]);

    // cut back within reach it keeps its rows; past them it starts over
    for ([_]u32{ tail + 511, tail + 510 }, [_]bool{ true, false }) |cut, holds| {
        const prompt = try a.dupe(u32, tokens[0 .. cut + 1]);
        defer a.free(prompt);
        try hy4.snapshot.restore(&moved.metal, moved.cache, saved);
        var s = try lanes.Stream.init(a, .{ .id = "hy4-cut", .prompt = prompt, .max_new = 1 });
        defer s.deinit(a);
        try std.testing.expectEqual(if (holds) cut else 0, hy4.snapshot.prepareCache(&moved.metal, &s, moved.cache, s.prompt()));
        try std.testing.expectEqual(if (holds) tail else 0, moved.cache.base);
    }
}

test "hy4 lifecycle: a sliding layer's short buffer moves, saves and rewinds like the whole history" {
    if (comptime !@hasDecl(mtl, "Record")) return error.SkipZigTest;
    for ([_]u32{ 512, 1024 }) |rows| try slidingWindowLifecycle(rows);
}

test "hy4 lifecycle: snapshot restore, release detachment, reply guards and disk scatter checks" {
    if (comptime !@hasDecl(mtl, "Record")) return error.SkipZigTest;
    try snapshotSafetyLifecycle();
    try releaseAndDiskScatterLifecycle();
}

test {
    _ = @import("hy4_context.zig");
}

test {
    if (comptime @hasDecl(mtl, "Record")) {
        _ = @import("hy4_metal_lifecycle_test.zig");
    }
}
test {
    _ = @import("hy4_draft_lifecycle_test.zig");
}
