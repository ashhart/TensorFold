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
    // begin() alone leaves the resident cut intact until a cold pass actually overwrites the slot
    try t.expectEqual(@as(?u32, slot), f.e.snaps.get(kept.id).?.home);
    try t.expectEqual(@as(usize, 0), try f.e.prefillStart(16, null));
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
    try t.expectEqual(@as(?u32, slot), f.e.snaps.get(newest).?.home);
    try t.expectEqual(@as(usize, 0), try f.e.prefillStart(16, null));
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
    try f.e.begin(null);
    rec.fail_copy = rec.copies + 1;
    defer rec.fail_copy = null;
    try t.expectEqual(@as(usize, 0), try f.e.prefillStart(16, null));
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

test "GLM snapshots: disk_ranks.copy reads resident snapshots byte-for-byte with materialized images and round-trips" {
    for ([_]bool{ false, true }) |kv8| {
        var d = rec.init();
        var f: Fixture = undefined;
        try f.initFormat(&d, 0, 1, true, kv8);
        defer f.deinit();
        f.e.resident_snaps = true;
        try f.e.prepareSnapshots(4 * f.e.stateBytes(2048));
        const slot = try f.addSequence();
        try f.e.bind(slot);
        try f.mark(2048, 2048, 61);
        const expected = try t.allocator.dupe(u8, rec.bytes(f.e.cur.st.arena.buf.ptr, f.e.cur.st.arena.buf.len));
        defer t.allocator.free(expected);
        const id = try f.e.keepState();
        f.e.release(slot); // cur is slot 0 while resident cut lives in slot 1 (mirrors probe/spill)
        try t.expectEqual(@as(?u32, slot), f.e.snaps.get(id).?.home);
        const spare_before = f.e.snap_pages.?.spare();
        const sh = try glm.disk_ranks.shape(&f.e);
        const total: usize = @intCast(glm.disk_image.imageBytes(sh, 2048));
        const res_img = try t.allocator.alloc(u8, total);
        defer t.allocator.free(res_img);
        try glm.disk_ranks.copy(&f.e, id, 0, res_img, true);
        try t.expectEqual(@as(?u32, slot), f.e.snaps.get(id).?.home);
        try t.expectEqual(spare_before, f.e.snap_pages.?.spare());
        // Materialize and verify byte-for-byte parity with the resident disk image.
        glm.snapshots.copyOut(&f.e, slot, null);
        try t.expectEqual(@as(?u32, null), f.e.snaps.get(id).?.home);
        const full_img = try t.allocator.alloc(u8, total);
        defer t.allocator.free(full_img);
        try glm.disk_ranks.copy(&f.e, id, 0, full_img, true);
        try t.expectEqualSlices(u8, full_img, res_img);
        // Round-trip the resident-gathered image back into a blank snapshot and restore it.
        const back_id = try glm.disk_ranks.blank(&f.e, 2048);
        var x: [glm.disk_image.Words.count]u64 = undefined;
        @memcpy(std.mem.sliceAsBytes(&x), res_img[0..glm.disk_image.Words.bytes]);
        try glm.disk_ranks.seal(&f.e, back_id, try glm.disk_ranks.decode(&f.e, x, 2048));
        try glm.disk_ranks.copy(&f.e, back_id, glm.disk_image.Words.bytes, res_img[glm.disk_image.Words.bytes..], false);
        try f.e.bind(0);
        @memset(rec.bytes(f.e.cur.st.arena.buf.ptr, f.e.cur.st.arena.buf.len), 0x5A);
        try f.e.restoreState(back_id);
        try f.expectPrefix(expected, 2048, 2048);
    }
}

test "GLM snapshots: begin then same-slot restore keeps resident cut in place under tight budget and preserves ancestors" {
    var d = rec.init();
    var f: Fixture = undefined;
    try f.initFormat(&d, 0, 1, false, true);
    defer f.deinit();
    f.e.resident_snaps = true;
    const small_a = try glm.snapshots.layout.Plan.resident(&f.seq.st, &f.e.c, 2048, null, 0);
    const small_b = try glm.snapshots.layout.Plan.resident(&f.seq.st, &f.e.c, 8192, null, 0);
    const full_b = try glm.snapshots.layout.Plan.init(&f.seq.st, &f.e.c, 8192, null, 0);
    const pages = glm.snapshots.pages;
    // Budget fits both resident cuts with zero spare pages left for materializing a full copy.
    const budget = try pages.rounded(small_a.small.len) + try pages.rounded(small_b.small.len);
    try t.expect(full_b.len > small_b.small.len);
    try f.e.prepareSnapshots(budget);
    const slot = try f.addSequence();
    try f.e.bind(slot);
    try f.mark(2048, 0, 17);
    const exp_a = try t.allocator.dupe(u8, rec.bytes(f.e.cur.st.arena.buf.ptr, f.e.cur.st.arena.buf.len));
    defer t.allocator.free(exp_a);
    const id_a = try f.e.keepState();
    try f.mark(8192, 0, 42);
    for (f.e.cur.st.caches) |c| {
        const base = f.e.cur.st.arena.buf.ptr;
        const lc_len = 2048 * f.e.c.kv_lora * @as(usize, if (c.ls == 0) 2 else 1);
        @memcpy(rec.bytes(c.lc, lc_len), exp_a[@intCast(c.lc - base)..][0..lc_len]);
        if (c.ls != 0) @memcpy(rec.bytes(c.ls, 2048 * @sizeOf(f32)), exp_a[@intCast(c.ls - base)..][0 .. 2048 * @sizeOf(f32)]);
    }
    const exp_b = try t.allocator.dupe(u8, rec.bytes(f.e.cur.st.arena.buf.ptr, f.e.cur.st.arena.buf.len));
    defer t.allocator.free(exp_b);
    const id_b = try f.e.keepState();
    try t.expectEqual(@as(u64, 0), f.e.snap_pages.?.spare());
    // Simulate serve turn 2: release -> bind -> begin(null) -> prefillStart(len, resume id_b).
    f.e.release(slot);
    try f.e.bind(slot);
    try f.e.begin(null);
    try t.expect(f.e.holds(id_b));
    try t.expectEqual(@as(?u32, slot), f.e.snaps.get(id_b).?.home);
    try t.expectEqual(@as(usize, 8192), try f.e.prefillStart(10000, .{ .id = id_b, .at = 8192 }));
    try t.expectEqual(@as(?u32, slot), f.e.snaps.get(id_b).?.home);
    try t.expectEqual(small_b.small.len, f.e.snaps.get(id_b).?.len);
    try t.expectEqual(@as(?u32, slot), f.e.snaps.get(id_a).?.home);
    try f.expectPrefix(exp_b, 8192, 0);
    // Resuming shallower id_a copies out deeper id_b (expiring it under the tight budget) and keeps id_a resident.
    try f.e.begin(null);
    try t.expectEqual(@as(usize, 2048), try f.e.prefillStart(4096, .{ .id = id_a, .at = 2048 }));
    try t.expectEqual(@as(?u32, slot), f.e.snaps.get(id_a).?.home);
    try t.expect(!f.e.holds(id_b));
    try f.expectPrefix(exp_a, 2048, 0);
}

test "GLM snapshots: restoring a non-resident cut onto a slot with a resident cut copies out the resident cut first" {
    var d = rec.init();
    var f: Fixture = undefined;
    try f.init(&d, 0, 1, false);
    defer f.deinit();
    try f.e.prepareSnapshots(4 * f.e.stateBytes(2048));
    // Create a non-resident cut B in slot 0.
    f.e.resident_snaps = false;
    try f.e.bind(0);
    try f.mark(2048, 0, 29);
    const exp_b = try t.allocator.dupe(u8, rec.bytes(f.e.cur.st.arena.buf.ptr, f.e.cur.st.arena.buf.len));
    defer t.allocator.free(exp_b);
    const id_b = try f.e.keepState();
    try t.expectEqual(@as(?u32, null), f.e.snaps.get(id_b).?.home);
    // Create a resident cut A in slot 1.
    f.e.resident_snaps = true;
    const slot = try f.addSequence();
    try f.e.bind(slot);
    try f.mark(2048, 0, 83);
    const exp_a = try t.allocator.dupe(u8, rec.bytes(f.e.cur.st.arena.buf.ptr, f.e.cur.st.arena.buf.len));
    defer t.allocator.free(exp_a);
    const id_a = try f.e.keepState();
    try t.expectEqual(@as(?u32, slot), f.e.snaps.get(id_a).?.home);
    // Reuse slot 1 to restore non-resident B: must copy out A first so A is not corrupted.
    try f.e.begin(null);
    try f.e.restoreState(id_b);
    try t.expectEqual(@as(?u32, null), f.e.snaps.get(id_a).?.home);
    try f.expectPrefix(exp_b, 2048, 0);
    try f.e.bind(0);
    @memset(rec.bytes(f.e.cur.st.arena.buf.ptr, f.e.cur.st.arena.buf.len), 0xEE);
    try f.e.restoreState(id_a);
    try f.expectPrefix(exp_a, 2048, 0);
}
