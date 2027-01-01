//! Host tests for the Engram reader's pinned first layer, sorted coalesced reads and packed-FP8 cache (no GPU).
const std = @import("std");
const host = @import("dsv41");
const eng_st = @import("engram_safetensors.zig");
const eio = @import("w12a_engram_io.zig");
const fx = @import("engram_safetensors_test.zig");

const t = std.testing;
const er = host.engram_rows;
const pk = host.pack;

test "dsv41 engram safetensors: RAM-pinned Layer-1, coalesced sorted reads, compact FP8 cache, and pin budget" {
    const a = t.allocator;
    const io = t.io;
    const gib: u64 = 1 << 30;
    try t.expectEqual(@as(usize, 0), eng_st.resolvePinBudget(256 * gib, 120 * gib, 8 * gib));
    try t.expectEqual(@as(usize, 0), eng_st.resolvePinBudget(384 * gib, 200 * gib, 8 * gib));
    try t.expectEqual(@as(usize, 96 * gib), eng_st.resolvePinBudget(512 * gib, 291 * gib, 27 * gib));
    try t.expectEqual(@as(usize, 0), eng_st.resolvePinBudget(512 * gib, 400 * gib, 27 * gib));

    var ck = t.tmpDir(.{});
    defer ck.cleanup();
    var packed_tmp = t.tmpDir(.{});
    defer packed_tmp.cleanup();
    try fx.writeTwoLayerCheckpoint(a, io, ck.dir);
    const ck_dir = try ck.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ck_dir);
    try fx.packCheckpoint(a, io, ck_dir, packed_tmp.dir);
    const packed_dir = try packed_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(packed_dir);
    var p = try pk.Pack.open(a, io, ck_dir);
    defer p.deinit();
    const layers = [_]u32{ 1, 14 };
    const ref_rows = try er.Rows.open(a, packed_dir, 0, 1, &layers, 4096);
    defer ref_rows.close();

    // Pin budget covers layer 1 (300*256 = 76800 B) only, leaving layer 14 streamed with preloaded scales.
    const st = try eng_st.SafetensorsRows.open(a, &p, &layers, .{ .cache_slots = 128, .workers = 0, .max_ram_scale_bytes = 1 << 20, .max_ram_pin_bytes = 90000 });
    defer st.deinit();
    try t.expect(st.isPinned(0));
    try t.expect(!st.isPinned(1));
    const Rows = eng_st.SafetensorsRows;
    try t.expect(Rows.isLayerPinned(st.source(), 0));
    try t.expect(!Rows.isLayerPinned(st.source(), 1));
    try t.expect(!Rows.isLayerPinned(st.source(), 2));
    try t.expect(!Rows.isLayerPinned(null, 0));
    try t.expect(!Rows.isLayerPinned(ref_rows.source(), 0));
    const unsorted = [_]i64{ 45, 12, 33, 5, 60, 1, 20, 45, 50, 2 };
    var want: [unsorted.len * 256]u16 = undefined;
    var got: [unsorted.len * 256]u16 = undefined;
    try st.issue(0, &unsorted);
    try ref_rows.source().vtable.rows(ref_rows, 0, &unsorted, 256, &want);
    try st.rows(0, &unsorted, 256, &got);
    try t.expectEqualSlices(u16, &want, &got);
    try t.expectEqual(@as(u64, 0), st.pread_calls.load(.monotonic));
    // All 9 unique unsorted IDs span [1..60] (< 64 rows = 16 KiB) -> sorted & coalesced into 1 single pread!
    try ref_rows.source().vtable.rows(ref_rows, 1, &unsorted, 256, &want);
    try st.rows(1, &unsorted, 256, &got);
    try t.expectEqualSlices(u16, &want, &got);
    try t.expectEqual(@as(u64, 1), st.pread_calls.load(.monotonic));
    // Second query hits compact packed-FP8 cache with 0 additional preads and identical BF16 bits.
    try st.rows(1, &unsorted, 256, &got);
    try t.expectEqualSlices(u16, &want, &got);
    try t.expectEqual(@as(u64, 1), st.pread_calls.load(.monotonic));
    // Multi-chunk lookahead with worker pool: issue two chunks, read chunk 0 without stalling on chunk 1.
    const par = try eng_st.SafetensorsRows.open(a, &p, &layers, .{ .cache_slots = 256, .workers = 4, .max_ram_scale_bytes = 1 << 20, .max_ram_pin_bytes = 90000 });
    defer par.deinit();
    const c0 = [_]i64{ 10, 200, 15, 201 };
    const c1 = [_]i64{ 50, 250, 55, 255 };
    try par.issue(1, &c0);
    try par.issue(1, &c1);
    var w0: [c0.len * 256]u16 = undefined;
    var g0: [c0.len * 256]u16 = undefined;
    try ref_rows.source().vtable.rows(ref_rows, 1, &c0, 256, &w0);
    try par.rows(1, &c0, 256, &g0);
    try t.expectEqualSlices(u16, &w0, &g0);
    try ref_rows.source().vtable.rows(ref_rows, 1, &c1, 256, &w0);
    try par.rows(1, &c1, 256, &g0);
    try t.expectEqualSlices(u16, &w0, &g0);
}

test "dsv41 engram safetensors: no pin budget streams every layer, a narrow dim reads row prefixes, prefetches stay exact" {
    const a = t.allocator;
    const io = t.io;
    var ck = t.tmpDir(.{});
    defer ck.cleanup();
    var packed_tmp = t.tmpDir(.{});
    defer packed_tmp.cleanup();
    try fx.writeTwoLayerCheckpoint(a, io, ck.dir);
    const ck_dir = try ck.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ck_dir);
    try fx.packCheckpoint(a, io, ck_dir, packed_tmp.dir);
    const packed_dir = try packed_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(packed_dir);
    var p = try pk.Pack.open(a, io, ck_dir);
    defer p.deinit();
    const layers = [_]u32{ 1, 14 };
    const ref_rows = try er.Rows.open(a, packed_dir, 0, 1, &layers, 4096);
    defer ref_rows.close();
    // a tiny cache (64 slots) under 300 rows forces evictions between the prefetches and the reads
    const st = try eng_st.SafetensorsRows.open(a, &p, &layers, .{ .cache_slots = 64, .workers = 3 });
    defer st.deinit();
    try t.expect(!st.isPinned(0) and !st.isPinned(1));
    try t.expectEqual(@as(usize, 64), st.cacheSlots());
    try t.expectEqual(@as(u64, 2 * 64 * (8 + 264)), st.totalRamBytes()); // keys and packed rows, no scales
    var ids: [200]i64 = undefined;
    var rng = std.Random.DefaultPrng.init(3);
    for (0..6) |round| for (0..2) |li| {
        for (&ids) |*id| id.* = rng.random().uintLessThan(u32, 300);
        try st.issue(li, &ids);
        if (round % 2 == 1) try st.issue(li, ids[50..]);
        const dim: usize = if (round % 3 == 2) 64 else 256;
        const want = try a.alloc(u16, ids.len * dim);
        defer a.free(want);
        const got = try a.alloc(u16, ids.len * dim);
        defer a.free(got);
        try ref_rows.source().vtable.rows(ref_rows, li, &ids, dim, want);
        try st.rows(li, &ids, dim, got);
        try t.expectEqualSlices(u16, want, got);
    };
    try t.expectError(error.EngramRowOutsideShard, st.issue(0, &.{300}));
    var one: [256]u16 = @splat(0);
    try t.expectError(error.EngramRowOutsideShard, st.rows(1, &.{-1}, 256, &one));
}

test "dsv41 engram safetensors: the radix job sort orders ids as a comparison sort, and dequantRow matches er.Table" {
    var jobs: [1000]eio.Job = undefined;
    var scratch: [1000]eio.Job = undefined;
    var rng = std.Random.DefaultPrng.init(9);
    for (&jobs, 0..) |*j, i| j.* = .{ .li = 0, .dim = 256, .slot = @intCast(i), .gen = 0, .raw_id = rng.random().uintLessThan(u32, 1 << 31), .out_ptr = null, .err_flag = null };
    var want = jobs;
    std.mem.sort(eio.Job, &want, {}, struct {
        fn less(_: void, x: eio.Job, y: eio.Job) bool {
            return x.raw_id < y.raw_id;
        }
    }.less);
    eio.sortJobsByRawId(&jobs, &scratch);
    for (jobs, want) |g, w| try t.expectEqual(w.raw_id, g.raw_id);
    // ids past 32 bits fall back to the comparison sort
    jobs[3].raw_id = 1 << 40;
    eio.sortJobsByRawId(&jobs, &scratch);
    for (jobs[0 .. jobs.len - 1], jobs[1..]) |x, y| try t.expect(x.raw_id <= y.raw_id);
    try t.expectEqual(@as(i64, 1 << 40), jobs[jobs.len - 1].raw_id);

    const lut = try t.allocator.create([65536]u16);
    defer t.allocator.destroy(lut);
    er.fillTable(lut);
    var codes: [256]u8 = undefined;
    var scales: [8]u8 = undefined;
    for (0..16) |_| {
        rng.random().bytes(&codes);
        rng.random().bytes(&scales);
        var exp: [256]u16 = undefined;
        try (er.Table{ .weights = &codes, .scales = &scales, .rows = 1 }).row(0, &exp);
        var got: [256]u16 = undefined;
        eio.dequantRow(lut, &codes, &scales, 256, &got);
        try t.expectEqualSlices(u16, &exp, &got);
    }
}

test "dsv41 engram safetensors: planned whole-prompt reads and per-request tickets stay bit-exact" {
    const a = t.allocator;
    const io = t.io;
    var ck = t.tmpDir(.{});
    defer ck.cleanup();
    var packed_tmp = t.tmpDir(.{});
    defer packed_tmp.cleanup();
    try fx.writeTwoLayerCheckpoint(a, io, ck.dir);
    const ck_dir = try ck.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ck_dir);
    try fx.packCheckpoint(a, io, ck_dir, packed_tmp.dir);
    const packed_dir = try packed_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(packed_dir);
    var p = try pk.Pack.open(a, io, ck_dir);
    defer p.deinit();
    const layers = [_]u32{ 1, 14 };
    const ref_rows = try er.Rows.open(a, packed_dir, 0, 1, &layers, 4096);
    defer ref_rows.close();

    // Whole-prompt planned read across two distant <=64-row runs with heavy repeats -> <= 2 preads, 0-ULP exact.
    const st = try eng_st.SafetensorsRows.open(a, &p, &layers, .{ .cache_slots = 256, .workers = 0, .max_ram_scale_bytes = 1 << 20 });
    defer st.deinit();
    const prompt_ids = [_]i64{ 210, 15, 250, 70, 15, 210, 12, 200, 70, 260, 10, 250 };
    var want: [prompt_ids.len * 256]u16 = undefined;
    var got: [prompt_ids.len * 256]u16 = undefined;
    try ref_rows.source().vtable.rows(ref_rows, 1, &prompt_ids, 256, &want);
    try st.rowsPlanned(1, &prompt_ids, 256, &got);
    try t.expectEqualSlices(u16, &want, &got);
    try t.expectEqual(@as(u64, 2), st.pread_calls.load(.monotonic));

    // Request B finishing rows() bumps done_gen, but Request A ticketed prefetch stays uncanceled and bit-exact.
    const par = try eng_st.SafetensorsRows.open(a, &p, &layers, .{ .cache_slots = 256, .workers = 2, .max_ram_scale_bytes = 1 << 20 });
    defer par.deinit();
    const t_a = par.beginTicket();
    defer par.endTicket(t_a);
    const req_a = [_]i64{ 20, 21, 22, 23 };
    const req_b = [_]i64{ 150, 151 };
    try par.issueWithTicket(t_a, 1, &req_a);
    var wb: [req_b.len * 256]u16 = undefined;
    var gb: [req_b.len * 256]u16 = undefined;
    try ref_rows.source().vtable.rows(ref_rows, 1, &req_b, 256, &wb);
    try par.rows(1, &req_b, 256, &gb);
    try t.expectEqualSlices(u16, &wb, &gb);
    try t.expect(!par.tickets.isCanceled(t_a));
    var wa: [req_a.len * 256]u16 = undefined;
    var ga: [req_a.len * 256]u16 = undefined;
    try ref_rows.source().vtable.rows(ref_rows, 1, &req_a, 256, &wa);
    try par.rows(1, &req_a, 256, &ga);
    try t.expectEqualSlices(u16, &wa, &ga);
}
