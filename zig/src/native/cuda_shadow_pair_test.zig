//! Production native/cuda.zig shadow-prefill tests: 3-part portable import, ID isolation, full exclusion, privacy.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const pc = api.prompt_cache;
const pair = @import("cuda_shadow_pair.zig");
const testing = std.testing;

/// GLM-style engine-local Kept handle holding an ID valid ONLY inside its owning engine's map.
const LocalKept = struct {
    owner_tag: u64,
    id: u64,
    at: u32,
};

/// Engine-isolated 3-part snapshot owner rejecting foreign Kept pointers and cross-part ranges.
const IdMapFixture = struct {
    gpa: std.mem.Allocator,
    owner_tag: u64,
    next_id: u64,
    fake: ?*lanes.fake.Fake = null,
    portable: bool = true,
    delay_us: i64 = 0,
    mutex: std.Io.Mutex = .init,
    snaps: std.AutoHashMapUnmanaged(u64, []u32) = .empty,
    in_gpu: std.atomic.Value(u32) = .init(0),
    max_concurrent: std.atomic.Value(u32) = .init(0),
    prefill_calls: std.atomic.Value(u32) = .init(0),
    saves: std.atomic.Value(u32) = .init(0),
    drops: std.atomic.Value(u32) = .init(0),
    gathers: std.atomic.Value(u32) = .init(0),
    imports: std.atomic.Value(u32) = .init(0),
    part_ranges_checked: std.atomic.Value(u32) = .init(0),
    weight_restores: std.atomic.Value(u32) = .init(0),
    gpu_restores: std.atomic.Value(u32) = .init(0),
    weight_idles: std.atomic.Value(u32) = .init(0),
    weights_released: std.atomic.Value(bool) = .init(false),
    released_prefill_violations: std.atomic.Value(u32) = .init(0),
    engine_tid: std.atomic.Value(u64) = .init(0),
    shadow_in_gpu: std.atomic.Value(u32) = .init(0),
    shadow_restore_overlaps: std.atomic.Value(u32) = .init(0),
    foreign_rejects: std.atomic.Value(u32) = .init(0),
    live_snaps: std.atomic.Value(i32) = .init(0),
    live_at_release: std.atomic.Value(i32) = .init(-1),
    released: std.atomic.Value(bool) = .init(false),
    inner_vt: lanes.backend.Backend.VTable = undefined,
    wrapped_vt: lanes.backend.Backend.VTable = undefined,

    const hdr_magic: u32 = 0x5446_4944;
    const hdr_bytes: u64 = 16;
    const row_image: pc.rows.Image = .{ .header = .{ .bytes = hdr_bytes, .check = checkHdr }, .parts = partsFn, .gather = gatherFn, .blank = blankFn, .scatter = scatterFn };

    fn deinit(f: *IdMapFixture) void {
        var it = f.snaps.valueIterator();
        while (it.next()) |sl| f.gpa.free(sl.*);
        f.snaps.deinit(f.gpa);
    }

    fn self_(ptr: *anyopaque) *IdMapFixture {
        return @ptrCast(@alignCast(ptr));
    }

    fn isShadowThread(f: *const IdMapFixture) bool {
        const etid = f.engine_tid.load(.acquire);
        return etid != 0 and @as(u64, @intCast(std.Thread.getCurrentId())) != etid;
    }

    fn enterGpu(f: *IdMapFixture, track_shadow: bool) void {
        if (track_shadow and f.isShadowThread()) _ = f.shadow_in_gpu.fetchAdd(1, .acq_rel);
        const now = f.in_gpu.fetchAdd(1, .acq_rel) + 1;
        var prev = f.max_concurrent.load(.acquire);
        while (now > prev) {
            if (f.max_concurrent.cmpxchgWeak(prev, now, .acq_rel, .acquire)) |cur| {
                prev = cur;
            } else break;
        }
        if (f.delay_us > 0) std.Io.sleep(testing.io, .fromMicroseconds(f.delay_us), .awake) catch {};
    }

    fn leaveGpu(f: *IdMapFixture, track_shadow: bool) void {
        _ = f.in_gpu.fetchSub(1, .acq_rel);
        if (track_shadow and f.isShadowThread()) _ = f.shadow_in_gpu.fetchSub(1, .acq_rel);
    }

    fn partSizes(at: u32) [3]u64 {
        const kv_toks: u64 = at / 2;
        const mamba_toks: u64 = at - (at / 2);
        return .{ hdr_bytes, kv_toks * @sizeOf(u32), mamba_toks * @sizeOf(u32) };
    }

    fn validateRange(f: *IdMapFixture, at: u32, r: pc.rows.image.Range) !void {
        const sizes = partSizes(at);
        var base: u64 = 0;
        for (sizes) |sz| {
            if (sz > 0 and r.off >= base and r.off < base + sz) {
                if (r.len == 0 or r.off + r.len > base + sz) return error.CrossPartRangeViolation;
                _ = f.part_ranges_checked.fetchAdd(1, .acq_rel);
                return;
            }
            base += sz;
        }
        return error.CrossPartRangeViolation;
    }

    fn checkHdr(buf: []const u8) anyerror!void {
        if (buf.len < hdr_bytes or std.mem.readInt(u32, buf[0..4], .little) != hdr_magic) return error.BadImageHeader;
    }
    fn writeHdr(buf: []u8, at: u32) void {
        std.mem.writeInt(u32, buf[0..4], hdr_magic, .little);
        std.mem.writeInt(u32, buf[4..8], at, .little);
        std.mem.writeInt(u32, buf[8..12], at / 2, .little);
        std.mem.writeInt(u32, buf[12..16], at - (at / 2), .little);
    }

    /// Nemotron-style 3-part layout: 16-byte words header, KV rows part, and Mamba/tail part.
    fn partsFn(_: *anyopaque, at: u32, out: *std.ArrayList(pc.rows.image.Part), a: std.mem.Allocator) anyerror!void {
        const sizes = partSizes(at);
        try out.append(a, .{ .bytes = sizes[0], .row = 0 });
        try out.append(a, .{ .bytes = sizes[1], .row = @sizeOf(u32) });
        try out.append(a, .{ .bytes = sizes[2], .row = 0 });
    }

    fn gatherFn(ptr: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, out: []u8) anyerror!void {
        const f = self_(ptr);
        f.enterGpu(true);
        defer f.leaveGpu(true);
        _ = f.gathers.fetchAdd(1, .acq_rel);
        const k: *const LocalKept = @ptrCast(@alignCast(saved));
        if (k.owner_tag != f.owner_tag) return error.ForeignSnapshot;
        f.mutex.lockUncancelable(testing.io);
        defer f.mutex.unlock(testing.io);
        const toks = f.snaps.get(k.id) orelse return error.UnknownSnapshotId;
        const at: u32 = @intCast(toks.len);
        const tmp = try f.gpa.alloc(u8, hdr_bytes + toks.len * @sizeOf(u32));
        defer f.gpa.free(tmp);
        writeHdr(tmp, at);
        @memcpy(tmp[hdr_bytes..], std.mem.sliceAsBytes(toks));
        var o: usize = 0;
        for (ranges) |r| {
            try f.validateRange(at, r);
            const len: usize = @intCast(r.len);
            @memcpy(out[o..][0..len], tmp[@intCast(r.off)..][0..len]);
            o += len;
        }
    }

    fn blankFn(ptr: *anyopaque, at: u32) anyerror!pc.Saved {
        const f = self_(ptr);
        f.enterGpu(true);
        defer f.leaveGpu(true);
        const k = try f.gpa.create(LocalKept);
        errdefer f.gpa.destroy(k);
        const buf = try f.gpa.alloc(u32, at);
        errdefer f.gpa.free(buf);
        @memset(buf, 0);
        f.mutex.lockUncancelable(testing.io);
        defer f.mutex.unlock(testing.io);
        const id = f.next_id;
        f.next_id += 1;
        try f.snaps.put(f.gpa, id, buf);
        k.* = .{ .owner_tag = f.owner_tag, .id = id, .at = at };
        _ = f.imports.fetchAdd(1, .acq_rel);
        _ = f.live_snaps.fetchAdd(1, .acq_rel);
        return @ptrCast(k);
    }

    fn scatterFn(ptr: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, in: []const u8) anyerror!void {
        const f = self_(ptr);
        f.enterGpu(true);
        defer f.leaveGpu(true);
        const k: *const LocalKept = @ptrCast(@alignCast(saved));
        if (k.owner_tag != f.owner_tag) return error.ForeignSnapshot;
        f.mutex.lockUncancelable(testing.io);
        defer f.mutex.unlock(testing.io);
        const dst = f.snaps.get(k.id) orelse return error.UnknownSnapshotId;
        const at: u32 = @intCast(dst.len);
        const tmp = try f.gpa.alloc(u8, hdr_bytes + dst.len * @sizeOf(u32));
        defer f.gpa.free(tmp);
        writeHdr(tmp, at);
        @memcpy(tmp[hdr_bytes..], std.mem.sliceAsBytes(dst));
        var o: usize = 0;
        for (ranges) |r| {
            try f.validateRange(at, r);
            const len: usize = @intCast(r.len);
            @memcpy(tmp[@intCast(r.off)..][0..len], in[o..][0..len]);
            o += len;
        }
        try checkHdr(tmp[0..hdr_bytes]);
        @memcpy(std.mem.sliceAsBytes(dst), tmp[hdr_bytes..]);
    }

    fn saveFn(ptr: *anyopaque, owner: ?*anyopaque, pos: u32) anyerror!pc.Saved {
        const f = self_(ptr);
        f.enterGpu(true);
        defer f.leaveGpu(true);
        const s: *lanes.Stream = @ptrCast(@alignCast(owner.?));
        const lane = f.fake.?.lanes.get(s) orelse return error.NoLane;
        const n = @min(lane.history.items.len, pos);
        const buf = try f.gpa.dupe(u32, lane.history.items[0..n]);
        errdefer f.gpa.free(buf);
        const k = try f.gpa.create(LocalKept);
        errdefer f.gpa.destroy(k);
        f.mutex.lockUncancelable(testing.io);
        defer f.mutex.unlock(testing.io);
        const id = f.next_id;
        f.next_id += 1;
        try f.snaps.put(f.gpa, id, buf);
        k.* = .{ .owner_tag = f.owner_tag, .id = id, .at = @intCast(n) };
        _ = f.saves.fetchAdd(1, .acq_rel);
        _ = f.live_snaps.fetchAdd(1, .acq_rel);
        return @ptrCast(k);
    }

    fn dropFn(ptr: *anyopaque, saved: pc.Saved) void {
        const f = self_(ptr);
        f.enterGpu(true);
        defer f.leaveGpu(true);
        const k: *LocalKept = @ptrCast(@alignCast(saved));
        std.debug.assert(k.owner_tag == f.owner_tag);
        f.mutex.lockUncancelable(testing.io);
        if (f.snaps.fetchRemove(k.id)) |kv| f.gpa.free(kv.value);
        f.mutex.unlock(testing.io);
        f.gpa.destroy(k);
        _ = f.drops.fetchAdd(1, .acq_rel);
        _ = f.live_snaps.fetchSub(1, .acq_rel);
    }

    fn restoreFn(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {}

    fn bytesFn(_: *anyopaque, pos: u32) u64 {
        return @as(u64, pos) * 16;
    }

    const portable_vt: pc.Snapshots.VTable = .{ .bytes = bytesFn, .save = saveFn, .restore = restoreFn, .drop = dropFn, .rows = &row_image };
    const nonportable_vt: pc.Snapshots.VTable = .{ .bytes = bytesFn, .save = saveFn, .restore = restoreFn, .drop = dropFn };

    fn snapshots(f: *IdMapFixture) pc.Snapshots {
        return .{ .ptr = f, .vtable = if (f.portable) &portable_vt else &nonportable_vt };
    }

    /// Wraps Fake.backend() to reject any foreign LocalKept handle and verify exact restored bytes.
    fn backend(f: *IdMapFixture) lanes.backend.Backend {
        const base = f.fake.?.backend();
        f.inner_vt = base.vtable.*;
        f.wrapped_vt = base.vtable.*;
        f.wrapped_vt.prefill = prefillWrap;
        f.wrapped_vt.first = firstWrap;
        f.wrapped_vt.queue = queueWrap;
        f.wrapped_vt.read = readWrap;
        f.wrapped_vt.verify = verifyWrap;
        f.wrapped_vt.release = releaseWrap;
        return .{ .ptr = f, .vtable = &f.wrapped_vt, .first_before_draft = base.first_before_draft, .penalties = base.penalties, .chunk_invariant = base.chunk_invariant, .warm_images = base.warm_images };
    }

    fn prefillWrap(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        const f = self_(ptr);
        f.enterGpu(true);
        defer f.leaveGpu(true);
        if (f.weights_released.load(.acquire)) _ = f.released_prefill_violations.fetchAdd(1, .acq_rel);
        _ = f.prefill_calls.fetchAdd(1, .acq_rel);
        const orig_saved = s.reuse.saved;
        var list_buf: std.ArrayList(u32) = .empty;
        defer list_buf.deinit(f.gpa);
        if (orig_saved) |sv| {
            const k: *const LocalKept = @ptrCast(@alignCast(sv));
            if (k.owner_tag != f.owner_tag) {
                _ = f.foreign_rejects.fetchAdd(1, .acq_rel);
                return error.ForeignSnapshotRejected;
            }
            f.mutex.lockUncancelable(testing.io);
            const maybe_toks = f.snaps.get(k.id);
            if (maybe_toks) |toks| {
                list_buf.appendSlice(f.gpa, toks) catch {
                    f.mutex.unlock(testing.io);
                    return error.OutOfMemory;
                };
            }
            f.mutex.unlock(testing.io);
            if (maybe_toks == null) {
                _ = f.foreign_rejects.fetchAdd(1, .acq_rel);
                return error.UnknownSnapshotId;
            }
            if (!std.mem.eql(u32, list_buf.items, s.prompt()[0..s.reuse.at])) return error.RestoredPayloadMismatch;
            s.reuse.saved = @ptrCast(&list_buf);
        }
        defer s.reuse.saved = orig_saved;
        try f.inner_vt.prefill(f.fake.?, s);
    }

    fn firstWrap(ptr: *anyopaque, s: *lanes.Stream, pos: u64) anyerror!u64 {
        return self_(ptr).inner_vt.first(self_(ptr).fake.?, s, pos);
    }
    fn queueWrap(ptr: *anyopaque, s: *lanes.Stream, feed: lanes.backend.Feed, pos: u64) anyerror!u64 {
        return self_(ptr).inner_vt.queue(self_(ptr).fake.?, s, feed, pos);
    }
    fn readWrap(ptr: *anyopaque, handle: u64) anyerror!u32 {
        return self_(ptr).inner_vt.read(self_(ptr).fake.?, handle);
    }
    fn verifyWrap(ptr: *anyopaque, wins: []const lanes.backend.Window, out: []lanes.backend.Verified) anyerror!void {
        return self_(ptr).inner_vt.verify(self_(ptr).fake.?, wins, out);
    }
    fn releaseWrap(ptr: *anyopaque, s: *lanes.Stream) void {
        self_(ptr).inner_vt.release(self_(ptr).fake.?, s);
    }

    /// Off-thread WeightRelease.restore checking shadow exclusion on every call and GPU exclusion on reload.
    fn weightRestore(ptr: *anyopaque) anyerror!void {
        const f = self_(ptr);
        _ = f.weight_restores.fetchAdd(1, .acq_rel);
        if (f.shadow_in_gpu.load(.acquire) != 0) _ = f.shadow_restore_overlaps.fetchAdd(1, .acq_rel);
        if (f.weights_released.swap(false, .acq_rel)) {
            f.enterGpu(false);
            defer f.leaveGpu(false);
            _ = f.gpu_restores.fetchAdd(1, .acq_rel);
        } else if (f.delay_us > 0) {
            std.Io.sleep(testing.io, .fromMicroseconds(@divTrunc(f.delay_us, 2)), .awake) catch {};
        }
        if (f.shadow_in_gpu.load(.acquire) != 0) _ = f.shadow_restore_overlaps.fetchAdd(1, .acq_rel);
    }

    /// Idle GPU weight-release maintenance callback sharing the same GPU exclusion detector.
    fn weightIdle(ptr: *anyopaque) void {
        const f = self_(ptr);
        f.engine_tid.store(@intCast(std.Thread.getCurrentId()), .release);
        f.enterGpu(false);
        defer f.leaveGpu(false);
        f.weights_released.store(true, .release);
        _ = f.weight_idles.fetchAdd(1, .acq_rel);
    }

    fn releaseFamily(ptr: *anyopaque) void {
        const f = self_(ptr);
        f.live_at_release.store(f.live_snaps.load(.acquire), .release);
        f.released.store(true, .release);
    }
};

const Sink = struct {
    gpa: std.mem.Allocator,
    done: std.atomic.Value(bool) = .init(false),
    pulled_prefix: u32 = 0,
    remote_prefix: u32 = 0,
    emitted: std.ArrayList(u32) = .empty,

    fn deinit(s: *Sink) void {
        s.emitted.deinit(s.gpa);
    }

    fn event(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
        const s: *Sink = @ptrCast(@alignCast(ctx));
        switch (ev.*) {
            .tokens => |toks| s.emitted.appendSlice(s.gpa, toks) catch {},
            .finished => |fin| {
                s.pulled_prefix = fin.stats.pulled_prefix;
                s.remote_prefix = fin.stats.remote_prefix;
                s.done.store(true, .release);
            },
            else => {},
        }
    }

    fn waitDone(s: *Sink) !void {
        const deadline = std.Io.Clock.awake.now(testing.io).toNanoseconds() + 5 * std.time.ns_per_s;
        while (!s.done.load(.acquire)) {
            if (std.Io.Clock.awake.now(testing.io).toNanoseconds() > deadline) return error.ShadowPairTimeout;
            try std.Io.sleep(testing.io, .fromMilliseconds(1), .awake);
        }
    }
};

fn openTestHost(
    comptime Host: type,
    comptime serve: anytype,
    gpa: std.mem.Allocator,
    fake: *lanes.fake.Fake,
    fix: *IdMapFixture,
    shadow_enabled: bool,
    compat_id: u64,
    device: i32,
    with_weight_release: bool,
) !*Host {
    fix.fake = fake;
    const store = try gpa.create(pc.Store);
    errdefer gpa.destroy(store);
    store.* = pc.Store.init(gpa, fix.snapshots(), .{}, 1024 * 1024);
    errdefer store.deinit();

    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.* = .{ .gpa = gpa, .gpu = null, .family = fix, .release = IdMapFixture.releaseFamily, .inner = fix.backend(), .vtable = undefined, .cfg = undefined, .clock = undefined, .core = undefined, .host = undefined, .store = store, .shadow = .{ .enabled = shadow_enabled, .compat_id = compat_id, .device = device } };
    try serve(h, testing.io, .{ .exact_width = 8 }, 8, .{ .lanes = 2, .prefill_step = 32, .prompt_cache = true }, null, 0);
    if (with_weight_release) {
        h.host.lock();
        h.host.weight_release = .{ .ctx = fix, .restore = IdMapFixture.weightRestore, .idle = IdMapFixture.weightIdle };
        h.host.wake.signal(testing.io);
        h.host.unlock();
    }
    return h;
}

fn fillSeq(buf: []u32, base: u32) void {
    for (buf, 0..) |*v, i| v.* = base + @as(u32, @intCast(i));
}

pub fn run(comptime Host: type, comptime serve: anytype, comptime close: anytype) !void {
    const gpa = testing.allocator;

    // 1-2. Family portability, full execution/loaded-target identity, and eligibility gates.
    try @import("cuda_shadow_pair_identity_test.zig").run(gpa);

    const compat = try pair.compatDigest(gpa, testing.io, .{ .o = .{ .dir = "ckpt-a", .model_type = "qwen3_5" }, .device_name = "GPU-A", .capability = 121, .driver_version = 12080, .window = 4096, .rows = 8, .prefill_step = 32, .exact_width = 8, .loaded_family_key = 0x1111 });
    const other_compat = try pair.compatDigest(gpa, testing.io, .{ .o = .{ .dir = "ckpt-b", .model_type = "qwen3_5" }, .capability = 121, .rows = 8, .prefill_step = 32, .exact_width = 8, .loaded_family_key = 0x2222 });

    // 3. Default-off multi-host isolation, single-GPU, non-portable, same-device, and mismatch refusals.
    {
        var f_off0: IdMapFixture = .{ .gpa = gpa, .owner_tag = 8, .next_id = 1 };
        defer f_off0.deinit();
        var f_off1: IdMapFixture = .{ .gpa = gpa, .owner_tag = 9, .next_id = 1 };
        defer f_off1.deinit();
        var b_off0: lanes.fake.Fake = .{ .gpa = gpa };
        defer b_off0.deinit();
        var b_off1: lanes.fake.Fake = .{ .gpa = gpa };
        defer b_off1.deinit();
        const h_off0 = try openTestHost(Host, serve, gpa, &b_off0, &f_off0, false, compat, 0, false);
        defer close(h_off0);
        const h_off1 = try openTestHost(Host, serve, gpa, &b_off1, &f_off1, false, compat, 1, false);
        defer close(h_off1);
        try testing.expect(h_off0.host.handoff.shadow == null and h_off0.host.handoff.shadow_peer == null);
        try testing.expect(h_off1.host.handoff.shadow == null and h_off1.host.handoff.shadow_peer == null);

        var fx = [_]IdMapFixture{ .{ .gpa = gpa, .owner_tag = 10, .next_id = 1 }, .{ .gpa = gpa, .owner_tag = 11, .next_id = 1 }, .{ .gpa = gpa, .owner_tag = 12, .next_id = 1 }, .{ .gpa = gpa, .owner_tag = 13, .next_id = 1, .portable = false } };
        defer for (&fx) |*x| x.deinit();
        var bx = [_]lanes.fake.Fake{ .{ .gpa = gpa }, .{ .gpa = gpa }, .{ .gpa = gpa }, .{ .gpa = gpa } };
        defer for (&bx) |*x| x.deinit();
        const h_peer = try openTestHost(Host, serve, gpa, &bx[0], &fx[0], true, compat, 0, false);
        defer close(h_peer);
        try testing.expect(h_peer.host.handoff.shadow == null);
        const h_same_dev = try openTestHost(Host, serve, gpa, &bx[1], &fx[1], true, compat, 0, false);
        defer close(h_same_dev);
        const h_mismatch = try openTestHost(Host, serve, gpa, &bx[2], &fx[2], true, other_compat, 1, false);
        defer close(h_mismatch);
        const h_nonport = try openTestHost(Host, serve, gpa, &bx[3], &fx[3], true, compat, 2, false);
        defer close(h_nonport);
        try testing.expect(h_same_dev.host.handoff.shadow == null and h_mismatch.host.handoff.shadow == null and h_nonport.host.handoff.shadow == null);
    }

    // 4. 3-part portable import + WeightRelease restore/idle exclusion + privacy + primary-first close.
    {
        var f_primary: IdMapFixture = .{ .gpa = gpa, .owner_tag = 0x1111, .next_id = 1 };
        defer f_primary.deinit();
        var f_peer: IdMapFixture = .{ .gpa = gpa, .owner_tag = 0x2222, .next_id = 1000, .delay_us = 300 };
        defer f_peer.deinit();
        var b_primary: lanes.fake.Fake = .{ .gpa = gpa, .pattern = &.{ 21, 22, 23, 24 } };
        defer b_primary.deinit();
        var b_peer: lanes.fake.Fake = .{ .gpa = gpa };
        defer b_peer.deinit();

        const peer = try openTestHost(Host, serve, gpa, &b_peer, &f_peer, true, compat, 1, true);
        var peer_closed = false;
        defer if (!peer_closed) close(peer);
        const primary = try openTestHost(Host, serve, gpa, &b_primary, &f_primary, true, compat, 0, false);
        var primary_closed = false;
        defer if (!primary_closed) close(primary);
        try testing.expect(primary.host.handoff.shadow != null);
        try testing.expect(peer.host.handoff.shadow_peer != null);

        var prompt1: [40]u32 = undefined;
        fillSeq(&prompt1, 100);
        var sink1: Sink = .{ .gpa = gpa };
        defer sink1.deinit();
        const req1: api.Request = .{ .prompt = &prompt1, .max_tokens = 74, .history_len = 32, .think_budget = 4, .think_close = &.{77}, .think_end = 77 };
        try primary.host.engine().submit(1, &req1, .{ .ctx = &sink1, .event = Sink.event });
        try sink1.waitDone();

        var prompt2: [100]u32 = undefined;
        @memcpy(prompt2[0..32], prompt1[0..32]);
        @memcpy(prompt2[32..96], sink1.emitted.items[4..68]);
        @memcpy(prompt2[96..100], &[_]u32{ 900, 901, 902, 903 });

        var sink2: Sink = .{ .gpa = gpa };
        defer sink2.deinit();
        const req2: api.Request = .{ .prompt = &prompt2, .max_tokens = 2 };
        try primary.host.engine().submit(2, &req2, .{ .ctx = &sink2, .event = Sink.event });
        try sink2.waitDone();
        try testing.expect(sink2.pulled_prefix == 96 and sink2.remote_prefix == 96);
        try testing.expectEqual(@as(u32, 0), f_primary.foreign_rejects.load(.acquire));
        try testing.expect(f_peer.gathers.load(.acquire) >= 1 and f_primary.imports.load(.acquire) == 1);
        try testing.expect(f_peer.part_ranges_checked.load(.acquire) >= 3 and f_primary.part_ranges_checked.load(.acquire) >= 3);
        try testing.expectEqual(@as(i32, 0), f_peer.live_snaps.load(.acquire));

        // Concurrent stress: shadow prefill/gather + off-thread weightRestore + idle weightIdle never overlap.
        var sink3: Sink = .{ .gpa = gpa };
        defer sink3.deinit();
        try primary.host.engine().submit(3, &req1, .{ .ctx = &sink3, .event = Sink.event });
        var peer_sinks: [6]Sink = undefined;
        for (&peer_sinks) |*ps| ps.* = .{ .gpa = gpa };
        defer for (&peer_sinks) |*ps| ps.deinit();
        const fg_req: api.Request = .{ .prompt = &prompt1, .max_tokens = 2 };
        for (&peer_sinks, 10..) |*ps, id| {
            try peer.host.engine().submit(@intCast(id), &fg_req, .{ .ctx = ps, .event = Sink.event });
            try std.Io.sleep(testing.io, .fromMicroseconds(150), .awake);
        }
        try sink3.waitDone();
        for (&peer_sinks) |*ps| try ps.waitDone();
        try testing.expectEqual(@as(u32, 1), f_peer.max_concurrent.load(.acquire));
        try testing.expectEqual(@as(u32, 0), f_peer.shadow_restore_overlaps.load(.acquire));
        try testing.expect(f_peer.weight_restores.load(.acquire) >= 6 and f_peer.gpu_restores.load(.acquire) >= 1);
        try testing.expect(f_peer.weight_idles.load(.acquire) >= 1);
        try testing.expectEqual(@as(u32, 0), f_peer.released_prefill_violations.load(.acquire));

        // Privacy on paired CUDA host: salted Turn-2 request never claims an unsalted shadow branch.
        var s_salted: Sink = .{ .gpa = gpa };
        defer s_salted.deinit();
        const r_salted: api.Request = .{ .prompt = &prompt2, .max_tokens = 1, .salted = true, .cache_salt = 77 };
        try primary.host.engine().submit(4, &r_salted, .{ .ctx = &s_salted, .event = Sink.event });
        try s_salted.waitDone();
        try testing.expectEqual(@as(u32, 0), s_salted.pulled_prefix);

        close(primary);
        primary_closed = true;
        try testing.expectEqual(@as(i32, 0), f_peer.live_snaps.load(.acquire));
        try testing.expectEqual(@as(i32, 0), f_primary.live_at_release.load(.acquire));
        close(peer);
        peer_closed = true;
        try testing.expectEqual(@as(i32, 0), f_peer.live_at_release.load(.acquire));
    }

    // 5. Peer-first close: peer drops every snapshot safely while primary keeps serving.
    {
        var f_primary: IdMapFixture = .{ .gpa = gpa, .owner_tag = 0x3333, .next_id = 1 };
        defer f_primary.deinit();
        var f_peer: IdMapFixture = .{ .gpa = gpa, .owner_tag = 0x4444, .next_id = 2000 };
        defer f_peer.deinit();
        var b_primary: lanes.fake.Fake = .{ .gpa = gpa, .pattern = &.{ 31, 32, 33, 34 } };
        defer b_primary.deinit();
        var b_peer: lanes.fake.Fake = .{ .gpa = gpa };
        defer b_peer.deinit();

        const peer = try openTestHost(Host, serve, gpa, &b_peer, &f_peer, true, compat, 1, false);
        var peer_closed = false;
        defer if (!peer_closed) close(peer);
        const primary = try openTestHost(Host, serve, gpa, &b_primary, &f_primary, true, compat, 0, false);
        var primary_closed = false;
        defer if (!primary_closed) close(primary);
        try testing.expect(primary.host.handoff.shadow != null);

        var prompt1: [40]u32 = undefined;
        fillSeq(&prompt1, 200);
        var sink1: Sink = .{ .gpa = gpa };
        defer sink1.deinit();
        const req1: api.Request = .{ .prompt = &prompt1, .max_tokens = 74, .history_len = 32, .think_budget = 4, .think_close = &.{88}, .think_end = 88 };
        try primary.host.engine().submit(20, &req1, .{ .ctx = &sink1, .event = Sink.event });
        try sink1.waitDone();

        close(peer);
        peer_closed = true;
        try testing.expect(f_peer.released.load(.acquire));
        try testing.expectEqual(@as(i32, 0), f_peer.live_at_release.load(.acquire));

        var sink_after: Sink = .{ .gpa = gpa };
        defer sink_after.deinit();
        const req_after: api.Request = .{ .prompt = &prompt1, .max_tokens = 2 };
        try primary.host.engine().submit(21, &req_after, .{ .ctx = &sink_after, .event = Sink.event });
        try sink_after.waitDone();
        try testing.expectEqual(@as(usize, 2), sink_after.emitted.items.len);

        close(primary);
        primary_closed = true;
        try testing.expect(f_primary.released.load(.acquire));
    }
}
