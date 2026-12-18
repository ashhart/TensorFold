//! Metal tests for DFlash 2 fill_tap snapshotting and idempotent prompt absorption.
const std = @import("std");
const lanes = @import("lanes");
const st = @import("state.zig");
const backend = @import("backend.zig");
const state = @import("dflash2_state.zig");
const snap_test = @import("dflash2_snap_test.zig");

const gpa = std.testing.allocator;

fn attachCache(m: *backend.Metal, stream: *lanes.Stream, cap: usize) !*st.Cache {
    const cache = try m.createCache(cap);
    errdefer {
        cache.deinit();
        gpa.destroy(cache);
    }
    try m.caches.put(gpa, stream, cache);
    return cache;
}

test "DFlash2 snapSave absorbs multi-chunk fill_tap rows and matches cold bit-identically" {
    const prompt_len: usize = 300; // > state.absorb_rows (256) to cover multi-chunk absorb in saveSnap
    var env = try snap_test.SyntheticEnv.init(prompt_len);
    defer env.deinit();
    const m = try backend.Metal.init(gpa, &env.model, .{ .capacity = 512, .streams = 3, .budget = 2 << 30 });
    defer m.deinit();
    m.drafter = .{ .dflash2 = &env.drafter };
    m.prepared = true;
    m.tap_gen = 7;

    const ids: [prompt_len]u32 = @splat(1);
    var saver = try lanes.Stream.init(gpa, .{ .id = "fill-saver", .prompt = &ids, .max_new = 4 });
    defer saver.deinit(gpa);
    var warm = try lanes.Stream.init(gpa, .{ .id = "fill-warm", .prompt = &ids, .max_new = 4 });
    defer warm.deinit(gpa);
    var cold = try lanes.Stream.init(gpa, .{ .id = "fill-cold", .prompt = &ids, .max_new = 4 });
    defer cold.deinit(gpa);

    const c_saver = try attachCache(m, &saver, 512);
    c_saver.len = prompt_len;
    c_saver.tap = .{};
    c_saver.fill_tap = .{ .buf = env.taps_buf, .start = 0, .rows = prompt_len, .gen = 7 };

    const c_warm = try attachCache(m, &warm, 512);

    const dr = env.drafter.drafter();
    try dr.open(&saver);
    defer dr.release(&saver);
    try dr.open(&warm);
    defer dr.release(&warm);
    try dr.open(&cold);
    defer dr.release(&cold);

    // Negative control: stale fill_tap generation with empty cache.tap must still fail.
    m.tap_gen = 8;
    try std.testing.expectError(error.SnapshotOutOfStep, backend.Metal.snapSave(m, &saver, prompt_len));
    m.tap_gen = 7;

    const saved = try backend.Metal.snapSave(m, &saver, prompt_len);
    defer backend.Metal.snapDrop(m, saved);
    try std.testing.expectEqual(@as(u64, prompt_len), env.drafter.contexts.getPtr(&saver).?.end);

    const snap_ptr: *const backend.SavedSnap = @ptrCast(@alignCast(saved));
    try m.restoreSnap(c_warm, &warm, snap_ptr);
    try snap_test.absorbSlice(dr, &cold, env.taps_buf, 0, 0, prompt_len, true);

    try dr.hold(&.{
        .{ .stream = &cold, .pending = 19, .position = prompt_len + 1, .depth = 7 },
        .{ .stream = &warm, .pending = 19, .position = prompt_len + 1, .depth = 7 },
    });
    var cold_held: [7]u32 = undefined;
    var warm_held: [7]u32 = undefined;
    try dr.held(&.{ &cold, &warm }, &.{ &cold_held, &warm_held });
    try std.testing.expectEqualSlices(u32, &cold_held, &warm_held);
}

test "DFlash2 snapSave falls back to cache.tap when fill_tap generation is stale" {
    var env = try snap_test.SyntheticEnv.init(80);
    defer env.deinit();
    const m = try backend.Metal.init(gpa, &env.model, .{ .capacity = 256, .streams = 1, .budget = 1 << 30 });
    defer m.deinit();
    m.drafter = .{ .dflash2 = &env.drafter };
    m.prepared = true;
    m.tap_gen = 2;

    const ids: [64]u32 = @splat(1);
    var s = try lanes.Stream.init(gpa, .{ .id = "stale-fill", .prompt = &ids, .max_new = 4 });
    defer s.deinit(gpa);
    const cache = try attachCache(m, &s, 128);
    cache.len = 64;
    cache.fill_tap = .{ .buf = env.taps_buf, .start = 0, .rows = 64, .gen = 1 };
    cache.tap = .{ .buf = env.taps_buf, .off = 63 * state.tap_row_bytes, .start = 63, .rows = 1, .gen = null };

    const dr = env.drafter.drafter();
    try dr.open(&s);
    defer dr.release(&s);
    try snap_test.absorbSlice(dr, &s, env.taps_buf, 0, 0, 63, true);

    const saved = try backend.Metal.snapSave(m, &s, 64);
    defer backend.Metal.snapDrop(m, saved);
    const snap_ptr: *const backend.SavedSnap = @ptrCast(@alignCast(saved));
    try std.testing.expect(snap_ptr.drafter != null);
    try std.testing.expectEqual(@as(u64, 63), snap_ptr.drafter.?.dflash2.end);
    try std.testing.expect(snap_ptr.drafter.?.dflash2.tail_off != null);
}

test "DFlash2 prompt absorb is idempotent after in-chunk saveSnap while decode rejects overlap" {
    var env = try snap_test.SyntheticEnv.init(160);
    defer env.deinit();
    const m = try backend.Metal.init(gpa, &env.model, .{ .capacity = 256, .streams = 2, .budget = 1 << 30 });
    defer m.deinit();
    m.drafter = .{ .dflash2 = &env.drafter };
    m.prepared = true;
    m.tap_gen = 3;

    const ids: [160]u32 = @splat(1);
    var s = try lanes.Stream.init(gpa, .{ .id = "idem", .prompt = &ids, .max_new = 4 });
    defer s.deinit(gpa);
    var cold = try lanes.Stream.init(gpa, .{ .id = "idem-cold", .prompt = &ids, .max_new = 4 });
    defer cold.deinit(gpa);

    const cache = try attachCache(m, &s, 256);
    cache.len = 128;
    cache.fill_tap = .{ .buf = env.taps_buf, .start = 0, .rows = 128, .gen = 3 };

    const dr = env.drafter.drafter();
    try dr.open(&s);
    defer dr.release(&s);
    try dr.open(&cold);
    defer dr.release(&cold);

    const saved = try backend.Metal.snapSave(m, &s, 128);
    defer backend.Metal.snapDrop(m, saved);
    try std.testing.expectEqual(@as(u64, 128), env.drafter.contexts.getPtr(&s).?.end);

    // Exact replay of already-absorbed prompt range is a no-op.
    try snap_test.absorbSlice(dr, &s, env.taps_buf, 0, 0, 128, true);
    try std.testing.expectEqual(@as(u64, 128), env.drafter.contexts.getPtr(&s).?.end);

    // Partial overlap [64, 160) absorbs only the remaining suffix [128, 160).
    try snap_test.absorbSlice(dr, &s, env.taps_buf, 0, 64, 96, true);
    try std.testing.expectEqual(@as(u64, 160), env.drafter.contexts.getPtr(&s).?.end);

    // Negative control: decode (prompt == false) still rejects overlapping ranges.
    try std.testing.expectError(error.DraftContextGap, snap_test.absorbSlice(dr, &s, env.taps_buf, 0, 120, 4, false));

    // Bit-exact draft parity against cold absorption of [0, 160).
    try snap_test.absorbSlice(dr, &cold, env.taps_buf, 0, 0, 160, true);
    try dr.hold(&.{
        .{ .stream = &cold, .pending = 23, .position = 161, .depth = 7 },
        .{ .stream = &s, .pending = 23, .position = 161, .depth = 7 },
    });
    var cold_held: [7]u32 = undefined;
    var idem_held: [7]u32 = undefined;
    try dr.held(&.{ &cold, &s }, &.{ &cold_held, &idem_held });
    try std.testing.expectEqualSlices(u32, &cold_held, &idem_held);
}
