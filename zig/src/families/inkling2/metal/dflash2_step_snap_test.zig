//! Metal tests for stepped Drafted.prefillStep DFlash2 prompt-cache save/restore and pre-opened drafter lanes.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("state.zig");
const snapshot = @import("snapshot.zig");
const backend = @import("backend.zig");
const state = @import("dflash2_state.zig");
const snap_test = @import("dflash2_snap_test.zig");

const gpa = std.testing.allocator;

fn blankSnap(device: mtl.Device, at: usize) !snapshot.Snap {
    const size = snapshot.bytes(at);
    const buf = try device.buffer(@intCast(size), mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    @memset(buf.slice(u8, @intCast(size)), 0);
    return .{ .buf = buf, .at = at, .bytes = size };
}

test "DFlash2 stepped Drafted.prefillStep prompt-cache save and restore emit zero SnapshotOutOfStep" {
    var env = try snap_test.SyntheticEnv.init(200);
    defer env.deinit();
    var taps_arr: [16]u32 = @splat(0);
    taps_arr[0] = 5;
    taps_arr[1] = 23;
    taps_arr[2] = 41;
    taps_arr[3] = 48;
    env.model.config.mtp = .{
        .layers = 5,
        .q_heads = 24,
        .kv_heads = 8,
        .head_dim = 128,
        .inter = 6912,
        .rope_theta = 1_000_000,
        .window = 2048,
        .local = @splat(true),
        .block = 8,
        .rank = 128,
        .taps = taps_arr,
        .taps_n = 4,
    };
    const m = try backend.Metal.init(gpa, &env.model, .{ .capacity = 512, .streams = 4, .budget = 2 << 30 });
    defer m.deinit();
    m.drafter = .{ .dflash2 = &env.drafter };
    m.prepared = true;

    // Stepped target harness driving the prefill.zig / backend.zig contract (restore in opening, tap + hook, release).
    const SteppedHarness = struct {
        m: *backend.Metal,
        taps: mtl.Buffer,
        chunk_rows: usize = 64,
        fail_after_restore: bool = false,

        fn cast(ptr: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ptr));
        }
        fn noopPrefill(_: *anyopaque, _: *lanes.Stream) anyerror!void {
            return error.Unexpected;
        }
        fn prefillStep(ptr: *anyopaque, stream: *lanes.Stream, max_rows: u32) anyerror!bool {
            const h = cast(ptr);
            const ids = stream.prompt();
            const cache = h.m.caches.get(stream) orelse blk: {
                const need = st.cacheBytes(256);
                h.m.held += need;
                errdefer h.m.held -= need;
                const c = try h.m.createCache(256);
                errdefer {
                    c.deinit();
                    gpa.destroy(c);
                }
                try h.m.caches.put(gpa, stream, c);
                errdefer _ = h.m.caches.remove(stream);
                stream.cached = 0;
                if (stream.reuse.saved) |saved| {
                    const snap: *const backend.SavedSnap = @ptrCast(@alignCast(saved));
                    if (snap.target.at < ids.len) {
                        if (h.m.restoreSnap(c, stream, snap)) {
                            stream.cached = @intCast(snap.target.at);
                        } else |_| {
                            c.len = 0;
                            if (h.m.drafter) |d| d.resetLane(stream);
                            stream.reuse_failed = true;
                        }
                    } else stream.reuse_failed = true;
                }
                break :blk c;
            };
            errdefer {
                if (h.m.drafter) |d| d.releasePreopened(stream);
                if (h.m.caches.fetchRemove(stream)) |entry| {
                    h.m.held -= st.cacheBytes(entry.value.capacity);
                    entry.value.deinit();
                    gpa.destroy(entry.value);
                }
            }
            if (h.fail_after_restore) return error.Cancelled;
            const base = cache.len;
            const cap: usize = if (max_rows > 0) @min(h.chunk_rows, max_rows) else h.chunk_rows;
            var end: usize = @min(ids.len - base, cap);
            for (stream.reuse.marks) |mk| if (mk > base and mk < base + end) {
                end = mk - base;
            };
            const gen = h.m.nextTapGeneration();
            cache.fill_tap = .{
                .buf = h.taps,
                .off = base * state.tap_row_bytes,
                .start = @intCast(base),
                .rows = end,
                .gen = gen,
            };
            if (base + end == ids.len) {
                if (cache.last_tap == null) {
                    cache.last_tap = try h.m.model.device.buffer(state.tap_row_bytes, mtl.ResourceOptions.shared);
                }
                const src = h.taps.slice(u8, (base + end) * state.tap_row_bytes);
                @memcpy(
                    cache.last_tap.?.slice(u8, state.tap_row_bytes),
                    src[(base + end - 1) * state.tap_row_bytes ..][0..state.tap_row_bytes],
                );
                cache.tap = .{ .buf = cache.last_tap, .start = @intCast(base + end - 1), .rows = 1 };
            }
            cache.len += end;
            stream.fill_at.store(@intCast(cache.len), .monotonic);
            if (std.mem.indexOfScalar(u32, stream.reuse.marks, @intCast(cache.len)) != null) {
                if (stream.reuse.hook) |hk| hk.at(hk.ptr, stream, @intCast(cache.len));
            }
            return cache.len == ids.len;
        }
        fn features(ptr: *anyopaque, stream: *lanes.Stream, taps: []const u32, start: u64, count: u32) anyerror!lanes.backend.Features {
            const h = cast(ptr);
            return h.m.backend().vtable.features.?(h.m, stream, taps, start, count);
        }
        fn release(ptr: *anyopaque, stream: *lanes.Stream) void {
            const h = cast(ptr);
            h.m.backend().vtable.release(h.m, stream);
        }
        fn unusedFirst(_: *anyopaque, _: *lanes.Stream, _: u64) anyerror!u64 {
            return error.Unexpected;
        }
        fn unusedQueue(_: *anyopaque, _: *lanes.Stream, _: lanes.backend.Feed, _: u64) anyerror!u64 {
            return error.Unexpected;
        }
        fn unusedRead(_: *anyopaque, _: u64) anyerror!u32 {
            return error.Unexpected;
        }
        fn unusedVerify(_: *anyopaque, _: []const lanes.backend.Window, _: []lanes.backend.Verified) anyerror!void {
            return error.Unexpected;
        }
        fn unusedKeep(_: *anyopaque, _: []const lanes.backend.Window, _: []const []const u32) anyerror!void {
            return error.Unexpected;
        }
        fn unusedDraft(_: *anyopaque, _: []const lanes.backend.DraftRequest) anyerror!void {
            return error.Unexpected;
        }
        fn backendIface(h: *@This()) lanes.backend.Backend {
            return .{
                .ptr = h,
                .vtable = &.{
                    .prefill = noopPrefill,
                    .prefill_step = prefillStep,
                    .reports_fill = true,
                    .features = features,
                    .first = unusedFirst,
                    .queue = unusedQueue,
                    .read = unusedRead,
                    .verify = unusedVerify,
                    .keep = unusedKeep,
                    .draft = unusedDraft,
                    .release = release,
                },
            };
        }
    };

    var harness: SteppedHarness = .{ .m = m, .taps = env.taps_buf };
    var wrapped = try lanes.drafted.Drafted.init(gpa, harness.backendIface(), env.drafter.drafter());
    defer wrapped.deinit();
    const b = wrapped.backend();

    var ids: [161]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(20 + i);

    const SaveRecorder = struct {
        m: *backend.Metal,
        snaps: std.ArrayList(*anyopaque) = .empty,
        ats: std.ArrayList(u32) = .empty,
        err: ?anyerror = null,
        fn deinit(r: *@This()) void {
            for (r.snaps.items) |p| backend.Metal.snapDrop(r.m, p);
            r.snaps.deinit(gpa);
            r.ats.deinit(gpa);
        }
        fn at(ptr: *anyopaque, sm: *lanes.Stream, pos: u32) void {
            const r: *@This() = @ptrCast(@alignCast(ptr));
            const saved = backend.Metal.snapSave(r.m, sm, pos) catch |e| {
                r.err = e;
                return;
            };
            r.snaps.append(gpa, saved) catch {
                backend.Metal.snapDrop(r.m, saved);
                r.err = error.OutOfMemory;
                return;
            };
            r.ats.append(gpa, pos) catch {
                r.err = error.OutOfMemory;
            };
        }
    };

    // 1. Cold stepped prefill saving at step-1 mark (64), intermediate mark (128), and prompt-end mark (160).
    var rec: SaveRecorder = .{ .m = m };
    defer rec.deinit();
    const cold_marks = [_]u32{ 64, 128, 160 };
    var cold = try lanes.Stream.init(gpa, .{
        .id = "cold",
        .prompt = ids[0..160],
        .max_new = 16,
        .reuse = .{ .marks = &cold_marks, .hook = .{ .ptr = &rec, .at = SaveRecorder.at } },
    });
    defer cold.deinit(gpa);
    while (!try b.vtable.prefill_step.?(b.ptr, &cold, 0)) {}
    try std.testing.expectEqual(@as(?anyerror, null), rec.err);
    try std.testing.expectEqualSlices(u32, &cold_marks, rec.ats.items);
    const snap160: *const backend.SavedSnap = @ptrCast(@alignCast(rec.snaps.items[2]));
    try std.testing.expectEqual(@as(u64, 159), snap160.drafter.?.dflash2.end);
    try std.testing.expect(snap160.drafter.?.dflash2.tail_off != null);

    // Reference cold ring after absorbing all 160 rows.
    var ref_s = try lanes.Stream.init(gpa, .{ .id = "ref", .prompt = ids[0..161], .max_new = 16 });
    defer ref_s.deinit(gpa);
    try env.drafter.drafter().open(&ref_s);
    defer env.drafter.drafter().release(&ref_s);
    try snap_test.absorbSlice(env.drafter.drafter(), &ref_s, env.taps_buf, 0, 0, 160, true);
    const ref_ring = try snap_test.readRingActive(env.queue, env.device, env.drafter.contexts.getPtr(&ref_s).?, 0, 160);
    defer gpa.free(ref_ring);
    b.release(&cold);

    // 2. Warm RAM restore with 1-token suffix (prompt_len=161, cached=160) + mark at 161.
    var rec_warm: SaveRecorder = .{ .m = m };
    defer rec_warm.deinit();
    const warm_marks = [_]u32{161};
    var warm = try lanes.Stream.init(gpa, .{
        .id = "warm_ram",
        .prompt = ids[0..161],
        .max_new = 16,
        .reuse = .{ .saved = rec.snaps.items[2], .at = 160, .marks = &warm_marks, .hook = .{ .ptr = &rec_warm, .at = SaveRecorder.at } },
    });
    defer warm.deinit(gpa);
    try std.testing.expect(try b.vtable.prefill_step.?(b.ptr, &warm, 0));
    try std.testing.expectEqual(@as(?anyerror, null), rec_warm.err);
    try std.testing.expectEqual(@as(u32, 160), warm.cached);
    try std.testing.expect(!warm.reuse_failed);
    try std.testing.expectEqualSlices(u32, &warm_marks, rec_warm.ats.items);
    const warm_lane = env.drafter.contexts.getPtr(&warm).?;
    try std.testing.expect(!warm_lane.preopened);
    try std.testing.expectEqual(@as(u64, 0), warm_lane.from);
    try std.testing.expectEqual(@as(u64, 160), warm_lane.end);
    const warm_ring = try snap_test.readRingActive(env.queue, env.device, warm_lane, 0, 160);
    defer gpa.free(warm_ring);
    try std.testing.expectEqualSlices(u8, ref_ring, warm_ring);
    b.release(&warm);

    // 3. Empty-window restore ({ from: 160, end: 160, bytes_held: 0 }) + 1-token suffix save at 161.
    const disk_snap = try gpa.create(backend.SavedSnap);
    disk_snap.* = .{
        .target = try blankSnap(env.device, 160),
        .drafter = .{ .dflash2 = .{ .from = 160, .end = 160, .bytes_held = 0 } },
    };
    defer backend.Metal.snapDrop(m, disk_snap);
    var rec_disk: SaveRecorder = .{ .m = m };
    defer rec_disk.deinit();
    var warm_disk = try lanes.Stream.init(gpa, .{
        .id = "warm_empty",
        .prompt = ids[0..161],
        .max_new = 16,
        .reuse = .{ .saved = disk_snap, .at = 160, .marks = &warm_marks, .hook = .{ .ptr = &rec_disk, .at = SaveRecorder.at } },
    });
    defer warm_disk.deinit(gpa);
    try std.testing.expect(try b.vtable.prefill_step.?(b.ptr, &warm_disk, 0));
    try std.testing.expectEqual(@as(?anyerror, null), rec_disk.err);
    try std.testing.expectEqual(@as(u32, 160), warm_disk.cached);
    try std.testing.expect(!warm_disk.reuse_failed);
    try std.testing.expectEqualSlices(u32, &warm_marks, rec_disk.ats.items);
    const disk_lane = env.drafter.contexts.getPtr(&warm_disk).?;
    try std.testing.expectEqual(@as(u64, 160), disk_lane.from);
    try std.testing.expectEqual(@as(u64, 160), disk_lane.end);
    b.release(&warm_disk);

    // 4. Single-token reply (max_new == 1) saves empty sliding window without SnapshotOutOfStep.
    var rec_one: SaveRecorder = .{ .m = m };
    defer rec_one.deinit();
    var one = try lanes.Stream.init(gpa, .{
        .id = "one_tok",
        .prompt = ids[0..128],
        .max_new = 1,
        .reuse = .{ .marks = &.{ 64, 128 }, .hook = .{ .ptr = &rec_one, .at = SaveRecorder.at } },
    });
    defer one.deinit(gpa);
    while (!try b.vtable.prefill_step.?(b.ptr, &one, 0)) {}
    try std.testing.expectEqual(@as(?anyerror, null), rec_one.err);
    try std.testing.expectEqualSlices(u32, &.{ 64, 128 }, rec_one.ats.items);
    b.release(&one);

    // 5. Cancelled step after pre-opened restore frees the pre-opened lane cleanly with zero leaks.
    harness.fail_after_restore = true;
    var cancelled = try lanes.Stream.init(gpa, .{
        .id = "cancelled",
        .prompt = ids[0..161],
        .max_new = 16,
        .reuse = .{ .saved = rec.snaps.items[2], .at = 160 },
    });
    defer cancelled.deinit(gpa);
    try std.testing.expectError(error.Cancelled, b.vtable.prefill_step.?(b.ptr, &cancelled, 0));
    try std.testing.expect(!env.drafter.contexts.contains(&cancelled));
}
