//! Pure-CPU tests for adaptive raw flat KV snapshots: 0-ULP parity, policy transitions, corruption, and OOM.
const std = @import("std");
const mg = @import("muse_glimmer");
const fix = @import("snapshot_test.zig");

const snap_mod = mg.snapshot;
const Config = mg.config.Config;
const DConfig = mg.dflash2.DConfig;
const HostBuf = fix.HostBuf;
const HostState = fix.HostState;
const HostDrafter = fix.HostDrafter;

test "Snapshot raw policy: headroom selects raw, tight budget/promises/overflow select exppack" {
    const GiB: u64 = 1 << 30;
    const MiB: u64 = 1 << 20;
    // 16 GiB cache with 230 MiB 8K snapshot -> raw while held <= 50% budget, then exppack.
    try std.testing.expectEqual(snap_mod.StorageMode.raw, snap_mod.chooseStorageMode(16 * GiB, 0, 0, 230 * MiB));
    try std.testing.expectEqual(snap_mod.StorageMode.raw, snap_mod.chooseStorageMode(16 * GiB, 7 * GiB, 0, 230 * MiB));
    try std.testing.expectEqual(snap_mod.StorageMode.exppack, snap_mod.chooseStorageMode(16 * GiB, 8 * GiB, 0, 230 * MiB));
    // Default 2 GiB cache: first snapshots use raw; switches to exppack once past 1 GiB.
    try std.testing.expectEqual(snap_mod.StorageMode.raw, snap_mod.chooseStorageMode(2 * GiB, 0, 0, 230 * MiB));
    try std.testing.expectEqual(snap_mod.StorageMode.exppack, snap_mod.chooseStorageMode(2 * GiB, 900 * MiB, 0, 230 * MiB));
    // Tight budget (256 MiB for 230 MiB raw) or concurrent lane promise -> exppack.
    try std.testing.expectEqual(snap_mod.StorageMode.exppack, snap_mod.chooseStorageMode(256 * MiB, 0, 0, 230 * MiB));
    try std.testing.expectEqual(snap_mod.StorageMode.exppack, snap_mod.chooseStorageMode(2 * GiB, 0, 1600 * MiB, 230 * MiB));
    // Small budget where BufferPool 128 KiB slack would exceed limit -> exppack.
    try std.testing.expectEqual(snap_mod.StorageMode.exppack, snap_mod.chooseStorageMode(128 * 1024, 0, 0, 40 * 1024));
    // Zero, underflow, and u64 saturation never panic and fail closed to exppack.
    try std.testing.expectEqual(snap_mod.StorageMode.exppack, snap_mod.chooseStorageMode(0, 0, 0, 1024));
    try std.testing.expectEqual(snap_mod.StorageMode.exppack, snap_mod.chooseStorageMode(1024, 0, 2048, 64));
    try std.testing.expectEqual(snap_mod.StorageMode.exppack, snap_mod.chooseStorageMode(16 * GiB, 0, 0, 0));
    try std.testing.expectEqual(snap_mod.StorageMode.exppack, snap_mod.chooseStorageMode(std.math.maxInt(u64), std.math.maxInt(u64) - 10, 0, 100));
    try std.testing.expectEqual(snap_mod.StorageMode.exppack, snap_mod.chooseStorageMode(std.math.maxInt(u64), 0, 0, std.math.maxInt(u64)));
}

test "Snapshot raw vs ExpPack: 0-ULP byte-for-byte identity across ring wrap, special BF16 bits, and pooled reuse" {
    const a = std.testing.allocator;
    const c = Config{ .layers = 4, .full_count = 1, .sliding_count = 3, .n_kv = 2, .head_dim = 128, .sliding_window = 512, .vocab = 128 };
    const dc = DConfig{ .layers = 4, .n_kv = 4, .head_dim = 128, .sliding_window = 512, .vocab = 128 };
    const max_ctx: u32 = 1024;
    const ring_size: u32 = 512;
    const kv_row: usize = @as(usize, c.n_kv) * c.head_dim;
    const df_row: usize = @as(usize, dc.n_kv) * dc.head_dim;
    const full_slot: usize = @as(usize, max_ctx) * kv_row;
    const slide_slot: usize = @as(usize, ring_size) * kv_row;
    const df_slot: usize = @as(usize, ring_size) * df_row;

    var st_raw = try HostState.init(a, c, .{ .slots = 2, .max_ctx = max_ctx, .ring_size = ring_size });
    defer st_raw.deinit();
    var dr_raw = try HostDrafter.init(a, dc, 2, ring_size);
    defer dr_raw.deinit();
    var st_ep = try HostState.init(a, c, .{ .slots = 2, .max_ctx = max_ctx, .ring_size = ring_size });
    defer st_ep.deinit();
    var dr_ep = try HostDrafter.init(a, dc, 2, ring_size);
    defer dr_ep.deinit();

    // Populate slot 0 with all 65,536 u16 patterns (including NaN, +/-Inf, -0.0, subnormals).
    var k_pat: usize = 0;
    for ([_][]HostBuf{ st_raw.full_k, st_raw.full_v, st_raw.slide_k, st_raw.slide_v }) |arr| {
        for (arr) |b| {
            for (b.data[0 .. b.data.len / 2]) |*v| {
                v.* = @truncate(k_pat);
                k_pat +%= 257;
            }
        }
    }
    for ([_][]HostBuf{ dr_raw.kc, dr_raw.vc }) |arr| {
        for (arr) |b| {
            for (b.data[0 .. b.data.len / 2]) |*v| {
                v.* = @truncate(k_pat);
                k_pat +%= 521;
            }
        }
    }
    for (0..c.full_count) |i| {
        @memcpy(st_ep.full_k[i].data, st_raw.full_k[i].data);
        @memcpy(st_ep.full_v[i].data, st_raw.full_v[i].data);
    }
    for (0..c.sliding_count) |i| {
        @memcpy(st_ep.slide_k[i].data, st_raw.slide_k[i].data);
        @memcpy(st_ep.slide_v[i].data, st_raw.slide_v[i].data);
    }
    for (0..dc.layers) |i| {
        @memcpy(dr_ep.kc[i].data, dr_raw.kc[i].data);
        @memcpy(dr_ep.vc[i].data, dr_raw.vc[i].data);
    }

    var logits_src: [128]f32 = undefined;
    for (&logits_src, 0..) |*l, i| l.* = @as(f32, @floatFromInt(i)) * 0.5 - 12.0;
    var logits_raw: [128]f32 = @splat(0);
    var logits_ep: [128]f32 = @splat(0);

    var pool: snap_mod.BufferPool = .{};
    defer pool.deinit(a);
    const dr_raw_c: ?*const HostDrafter = &dr_raw;
    const dr_raw_m: ?*HostDrafter = &dr_raw;
    const dr_ep_c: ?*const HostDrafter = &dr_ep;
    const dr_ep_m: ?*HostDrafter = &dr_ep;

    for ([_]u32{ 0, 1, 256, 512, 700, 700 }) |at| {
        const sp_raw = try snap_mod.saveAnyPooledMode(a, &pool, &st_raw, dr_raw_c, 0, at, &logits_src, 17, .raw);
        defer sp_raw.deinitPooled(a, &pool);
        const sp_ep = try snap_mod.saveAnyMode(a, &st_ep, dr_ep_c, 0, at, &logits_src, 17, .exppack);
        defer sp_ep.deinit(a);

        try std.testing.expectEqual(snap_mod.StorageMode.raw, sp_raw.mode);
        try std.testing.expectEqual(@as(usize, 0), sp_raw.chunk_offs.len);
        try std.testing.expectEqual(@as(usize, 0), sp_raw.df_chunk_offs.len);
        try std.testing.expect(sp_raw.kv_bytes.len + sp_raw.df_bytes.len + sp_raw.logits.len * 4 == snap_mod.rawBytesAny(&c, dr_raw_c, at));
        try std.testing.expect(snap_mod.rawBytesAny(&c, dr_raw_c, at) <= snap_mod.boundAny(&c, dr_raw_c, at));

        for (0..c.full_count) |fi| {
            @memset(st_raw.full_k[fi].data[full_slot..], 0xdead);
            @memset(st_raw.full_v[fi].data[full_slot..], 0xdead);
            @memset(st_ep.full_k[fi].data[full_slot..], 0xdead);
            @memset(st_ep.full_v[fi].data[full_slot..], 0xdead);
        }
        for (0..c.sliding_count) |si| {
            @memset(st_raw.slide_k[si].data[slide_slot..], 0xbeef);
            @memset(st_raw.slide_v[si].data[slide_slot..], 0xbeef);
            @memset(st_ep.slide_k[si].data[slide_slot..], 0xbeef);
            @memset(st_ep.slide_v[si].data[slide_slot..], 0xbeef);
        }
        for (0..dc.layers) |li| {
            @memset(dr_raw.kc[li].data[df_slot..], 0xface);
            @memset(dr_raw.vc[li].data[df_slot..], 0xface);
            @memset(dr_ep.kc[li].data[df_slot..], 0xface);
            @memset(dr_ep.vc[li].data[df_slot..], 0xface);
        }
        @memset(&logits_raw, 0);
        @memset(&logits_ep, 0);

        try snap_mod.restoreAny(&st_raw, dr_raw_m, 1, sp_raw, &logits_raw);
        try snap_mod.restoreAny(&st_ep, dr_ep_m, 1, sp_ep, &logits_ep);

        // Exact byte-for-byte identity between raw restore and ExpPack restore on every buffer.
        try std.testing.expectEqual(st_ep.streams[1].pos, st_raw.streams[1].pos);
        try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(&logits_ep), std.mem.sliceAsBytes(&logits_raw)));
        for (0..c.full_count) |fi| {
            try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(st_ep.full_k[fi].data[full_slot..]), std.mem.sliceAsBytes(st_raw.full_k[fi].data[full_slot..])));
            try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(st_ep.full_v[fi].data[full_slot..]), std.mem.sliceAsBytes(st_raw.full_v[fi].data[full_slot..])));
        }
        for (0..c.sliding_count) |si| {
            try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(st_ep.slide_k[si].data[slide_slot..]), std.mem.sliceAsBytes(st_raw.slide_k[si].data[slide_slot..])));
            try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(st_ep.slide_v[si].data[slide_slot..]), std.mem.sliceAsBytes(st_raw.slide_v[si].data[slide_slot..])));
        }
        for (0..dc.layers) |li| {
            try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(dr_ep.kc[li].data[df_slot..]), std.mem.sliceAsBytes(dr_raw.kc[li].data[df_slot..])));
            try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(dr_ep.vc[li].data[df_slot..]), std.mem.sliceAsBytes(dr_raw.vc[li].data[df_slot..])));
        }
    }
    try std.testing.expect(pool.spare() > 0);
}

test "Snapshot raw fail-closed corruption checks and OOM leak safety" {
    const a = std.testing.allocator;
    const c = Config{ .layers = 4, .full_count = 1, .sliding_count = 3, .n_kv = 2, .head_dim = 128, .sliding_window = 512, .vocab = 64 };
    const dc = DConfig{ .layers = 4, .n_kv = 4, .head_dim = 128, .sliding_window = 512, .vocab = 64 };
    var st = try HostState.init(a, c, .{ .slots = 2, .max_ctx = 512, .ring_size = 512 });
    defer st.deinit();
    var dr = try HostDrafter.init(a, dc, 2, 512);
    defer dr.deinit();
    for ([_][]HostBuf{ st.full_k, st.full_v, st.slide_k, st.slide_v, dr.kc, dr.vc }) |arr| {
        for (arr) |b| @memset(b.data, 0x2222);
    }
    var logits_src: [64]f32 = @splat(2.5);
    var logits_dst: [64]f32 = @splat(99.0);
    const dr_c: ?*const HostDrafter = &dr;
    const dr_m: ?*HostDrafter = &dr;

    const sp = try snap_mod.saveAnyMode(a, &st, dr_c, 0, 256, &logits_src, 9, .raw);
    defer sp.deinit(a);

    const full_off: usize = 512 * @as(usize, c.n_kv) * c.head_dim;
    const df_off: usize = 512 * @as(usize, dc.n_kv) * dc.head_dim;
    st.streams[1].pos = 55;
    @memset(st.full_k[0].data[full_off..], 0xbeef);
    @memset(dr.kc[0].data[df_off..], 0xface);

    // 1. Truncated kv_bytes / df_bytes rejected before mutating slot 1.
    var bad_kv_trunc = sp.*;
    bad_kv_trunc.kv_bytes = sp.kv_bytes[0 .. sp.kv_bytes.len - 2];
    try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_m, 1, &bad_kv_trunc, &logits_dst));
    var bad_df_trunc = sp.*;
    bad_df_trunc.df_bytes = sp.df_bytes[0 .. sp.df_bytes.len - 2];
    try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_m, 1, &bad_df_trunc, &logits_dst));

    // 2. Non-empty chunk_offs on raw snapshot rejected before mutating slot 1.
    var fake_offs = [_]u64{ 0, sp.kv_bytes.len };
    var bad_kv_offs = sp.*;
    bad_kv_offs.chunk_offs = &fake_offs;
    try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_m, 1, &bad_kv_offs, &logits_dst));
    var bad_df_offs = sp.*;
    bad_df_offs.df_chunk_offs = &fake_offs;
    try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_m, 1, &bad_df_offs, &logits_dst));

    // 3. Mode mismatch (raw bytes tagged as exppack) rejected cleanly.
    var bad_mode = sp.*;
    bad_mode.mode = .exppack;
    try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_m, 1, &bad_mode, &logits_dst));

    // 4. Truncated retained target/drafter sliding counts with resized payloads fail closed before mutating slot 1.
    const kv_row_b: usize = @as(usize, c.n_kv) * c.head_dim * 2;
    const short_slide_bytes = (@as(usize, c.full_count) * sp.at + @as(usize, c.sliding_count) * (sp.slide_kept - 1)) * kv_row_b * 2;
    var bad_slide_kept = sp.*;
    bad_slide_kept.slide_kept = sp.slide_kept - 1;
    bad_slide_kept.kv_bytes = sp.kv_bytes[0..short_slide_bytes];
    try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_m, 1, &bad_slide_kept, &logits_dst));

    const df_row_b: usize = @as(usize, dc.n_kv) * dc.head_dim * 2;
    const short_df_bytes = @as(usize, dc.layers) * (sp.df_kept - 1) * 2 * df_row_b;
    var bad_df_kept = sp.*;
    bad_df_kept.df_kept = sp.df_kept - 1;
    bad_df_kept.df_bytes = sp.df_bytes[0..short_df_bytes];
    try std.testing.expectError(error.CorruptSnapshot, snap_mod.restoreAny(&st, dr_m, 1, &bad_df_kept, &logits_dst));

    // Slot 1 must remain completely untouched after every pre-mutation rejection.
    try std.testing.expectEqual(@as(u32, 55), st.streams[1].pos);
    try std.testing.expectEqual(@as(u16, 0xbeef), st.full_k[0].data[full_off]);
    try std.testing.expectEqual(@as(u16, 0xface), dr.kc[0].data[df_off]);
    try std.testing.expectEqual(@as(f32, 99.0), logits_dst[0]);

    // 4. Exhaustive OOM check on raw save with drafter proves zero leaks.
    const RawOomCtx = struct {
        st_ptr: *const HostState,
        dr_ptr: ?*const HostDrafter,
        logits: []const f32,
        fn run(alloc: std.mem.Allocator, ctx: @This()) !void {
            const s = try snap_mod.saveAnyMode(alloc, ctx.st_ptr, ctx.dr_ptr, 0, 256, ctx.logits, 1, .raw);
            s.deinit(alloc);
        }
    };
    try std.testing.checkAllAllocationFailures(a, RawOomCtx.run, .{RawOomCtx{
        .st_ptr = &st,
        .dr_ptr = dr_c,
        .logits = &logits_src,
    }});
}
