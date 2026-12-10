//! Finished CUDA GLM slots retain latent rows; their mutable bytes and full-copy fallback stay byte exact.
const std = @import("std");
const glm = @import("glm");
const cuda = @import("cuda");
const t = std.testing;
const rec = @import("test_support/glm_snap_driver.zig").Driver;
const Fixture = @import("test_support/glm_snap_fixture.zig").Fixture;
const pc = @import("engine_api").prompt_cache;
const adapter = @import("copies");

test "GLM snapshots: a resident restore repairs KDA halves, rings and pooled rows without copying latent prefixes" {
    var d = rec.init();
    var f: Fixture = undefined;
    try f.init(&d, 0, 1, false);
    defer f.deinit();
    f.e.resident_snaps = true;
    try f.e.prepareSnapshots(2 * f.e.stateBytes(2048));
    try f.mark(2048, 0, 91);
    const expected = try t.allocator.dupe(u8, rec.bytes(f.seq.st.arena.buf.ptr, f.seq.st.arena.buf.len));
    defer t.allocator.free(expected);
    const id = try f.e.keepState();
    const snap = f.e.snaps.get(id).?;
    try t.expectEqual(@as(?u32, 0), snap.home);
    try t.expect(snap.len < snap.full_len);
    const s = &f.seq.st;
    @memset(rec.bytes(s.conv, s.kda_layers * 3 * s.conv_c * 2), 0xD1);
    @memset(rec.bytes(s.rec, 2 * s.kda_layers * s.rec_layer), 0xD2);
    for (s.rings) |ring| if (ring != 0) @memset(rec.bytes(ring, @min(s.pos, s.ring_rows) * s.ring_row), 0xD3);
    for (s.caches) |x| if (x.pk != 0) {
        const rows = @min(s.pos / f.e.c.kpool + 2, x.pk_rows);
        @memset(rec.bytes(x.pk, rows * f.e.c.i_dim * 2), 0xD4);
    };
    for (s.cur) |*half| half.* = 1 - half.*;
    try f.e.restoreState(id);
    try f.expectPrefix(expected, 2048, 0);
    try t.expectEqual(@as(?u32, 0), f.e.snaps.get(id).?.home);
}

test "GLM snapshots: release retains a resident slot, reassignment grows its Store charge and fresh tail rows stay fresh" {
    var d = rec.init();
    var f: Fixture = undefined;
    try f.initFormat(&d, 0, 1, false, true);
    defer f.deinit();
    f.e.resident_snaps = true;
    const budget = 2 * f.e.stateBytes(8192);
    _ = try glm.native.snap_ready(&f.e, budget);
    const family: pc.Snapshots = .{ .ptr = &f.e, .vtable = &adapter.Snaps(glm.native, null).vtable };
    var store = pc.Store.init(t.allocator, family, adapter.cacheRules(glm.native), budget);
    defer {
        f.e.snap_store = null;
        store.deinit();
    }
    f.e.snap_store = &store;
    const slot = try f.addSequence();
    try f.e.bind(slot);
    try f.mark(8192, 0, 37);
    const expected = try t.allocator.dupe(u8, rec.bytes(f.e.cur.st.arena.buf.ptr, f.e.cur.st.arena.buf.len));
    defer t.allocator.free(expected);
    var prompt: [8193]u32 = @splat(3);
    try t.expect(store.keep(&prompt, 8192, null, &.{}, &.{}));
    const entry = store.entries.items[0];
    const kept: *glm.engine.Kept = @ptrCast(@alignCast(entry.saved));
    const small = entry.bytes;
    const held = store.held;
    try t.expectEqual(@as(?u32, slot), f.e.snaps.get(kept.id).?.home);
    f.e.release(slot);
    try t.expect(f.e.seqs.items[slot] != null);
    try f.e.bind(slot);
    try f.e.begin(null);
    const full = f.e.snaps.get(kept.id).?;
    try t.expectEqual(@as(?u32, null), full.home);
    try t.expectEqual(full.lease.ids.items.len * glm.snapshots.pages.page, entry.bytes);
    try t.expect(entry.bytes > small);
    try t.expectEqual(held - small + entry.bytes, store.held);
    @memset(rec.bytes(f.e.cur.st.arena.buf.ptr, f.e.cur.st.arena.buf.len), 0xA7);
    const tail = f.e.cur.st.caches[0].lc + 8192 * f.e.c.kv_lora;
    try f.e.restoreState(kept.id);
    try f.expectPrefix(expected, 8192, 0);
    try t.expectEqual(@as(u8, 0xA7), rec.bytes(tail, 1)[0]);
}

test "GLM snapshots: when the newest resident cut cannot be copied, the largest earlier cut that fits survives" {
    var d = rec.init();
    var f: Fixture = undefined;
    try f.initFormat(&d, 0, 1, false, true);
    defer f.deinit();
    f.e.resident_snaps = true;
    const small_a = try glm.snapshots.layout.Plan.resident(&f.seq.st, &f.e.c, 2048, null, 0);
    const small_b = try glm.snapshots.layout.Plan.resident(&f.seq.st, &f.e.c, 8192, null, 0);
    const full_a = try glm.snapshots.layout.Plan.init(&f.seq.st, &f.e.c, 2048, null, 0);
    const pages = glm.snapshots.pages;
    const budget = try pages.rounded(small_a.small.len) + try pages.rounded(small_b.small.len) + try pages.rounded(full_a.len);
    try f.e.prepareSnapshots(budget);
    const slot = try f.addSequence();
    try f.e.bind(slot);
    try f.mark(2048, 0, 12);
    const expected = try t.allocator.dupe(u8, rec.bytes(f.e.cur.st.arena.buf.ptr, f.e.cur.st.arena.buf.len));
    defer t.allocator.free(expected);
    const earlier = try f.e.keepState();
    try f.mark(8192, 0, 99);
    for (f.e.cur.st.caches) |c| {
        const base = f.e.cur.st.arena.buf.ptr;
        const lc_len = 2048 * f.e.c.kv_lora * @as(usize, if (c.ls == 0) 2 else 1);
        const lc_off: usize = @intCast(c.lc - base);
        @memcpy(rec.bytes(c.lc, lc_len), expected[lc_off..][0..lc_len]);
        if (c.ls != 0) {
            const ls_off: usize = @intCast(c.ls - base);
            @memcpy(rec.bytes(c.ls, 2048 * @sizeOf(f32)), expected[ls_off..][0 .. 2048 * @sizeOf(f32)]);
        }
    }
    const newest = try f.e.keepState();
    f.e.release(slot);
    try f.e.bind(slot);
    try f.e.begin(null);
    try t.expect(f.e.holds(earlier));
    try t.expect(!f.e.holds(newest));
    try t.expectEqual(@as(?u32, null), f.e.snaps.get(earlier).?.home);
    try f.e.restoreState(earlier);
    try f.expectPrefix(expected, 2048, 0);
}

test "GLM snapshots: a failed reassignment copy expires a borrowed cut and returns every page after release" {
    var d = rec.init();
    var f: Fixture = undefined;
    try f.init(&d, 0, 1, false);
    defer f.deinit();
    f.e.resident_snaps = true;
    const budget = 2 * f.e.stateBytes(2048);
    try f.e.prepareSnapshots(budget);
    const family: pc.Snapshots = .{ .ptr = &f.e, .vtable = &adapter.Snaps(glm.native, null).vtable };
    var store = pc.Store.init(t.allocator, family, adapter.cacheRules(glm.native), budget);
    defer {
        f.e.snap_store = null;
        store.deinit();
    }
    f.e.snap_store = &store;
    const slot = try f.addSequence();
    try f.e.bind(slot);
    try f.mark(2048, 0, 56);
    var prompt: [2049]u32 = @splat(3);
    try t.expect(store.keep(&prompt, 2048, null, &.{}, &.{}));
    const entry = store.entries.items[0];
    const kept: *glm.engine.Kept = @ptrCast(@alignCast(entry.saved));
    entry.borrowers = 1;
    f.e.release(slot);
    try f.e.bind(slot);
    rec.fail_copy = rec.copies + 1;
    defer rec.fail_copy = null;
    try f.e.begin(null);
    try t.expect(entry.expired);
    try t.expect(!f.e.holds(kept.id));
    try t.expectError(error.UnsealedState, f.e.restoreState(kept.id));
    const id = kept.id;
    store.release(entry);
    try t.expect(!f.e.holds(id));
}

test "GLM snapshots: TF_GLM_KEPT_SLOT=0 keeps the proven full-copy path" {
    var d = rec.init();
    var f: Fixture = undefined;
    try f.init(&d, 0, 1, false);
    defer f.deinit();
    try f.e.prepareSnapshots(f.e.stateBytes(2048));
    try f.mark(2048, 0, 19);
    const id = try f.e.keepState();
    const snap = f.e.snaps.get(id).?;
    try t.expectEqual(@as(?u32, null), snap.home);
    try t.expectEqual(snap.full_len, snap.len);
}

test "GLM snapshots: teardown after snaps.deinit leaves copyOut safe on emptied snaps" {
    var d = rec.init();
    var f: Fixture = undefined;
    try f.init(&d, 0, 1, false);
    defer f.deinit();
    f.e.resident_snaps = true;
    try f.e.prepareSnapshots(2 * f.e.stateBytes(2048));
    const slot = try f.addSequence();
    try f.e.bind(slot);
    try f.mark(2048, 0, 73);
    _ = try f.e.keepState();
    var it = f.e.snaps.valueIterator();
    while (it.next()) |s| glm.snapshots.free(&f.e, s);
    f.e.snaps.deinit(t.allocator);
    f.e.snaps = .empty;
    if (f.e.snap_pages) |*p| {
        p.deinit();
        f.e.snap_pages = null;
    }
    f.e.snap_store = null;
    glm.snapshots.copyOut(&f.e, slot, null);
    try t.expect(!glm.snapshots.residentAt(&f.e, slot));
}
