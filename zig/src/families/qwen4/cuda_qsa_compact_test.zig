//! Host tests for lossless Qwen4 CUDA QSA indexer history compaction, round-trip parity, and negative controls.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const cfg = @import("config.zig");
const layout_mod = @import("state_layout.zig");
const admission = @import("native_admission.zig");
const sim = @import("cuda_qsa_compact_sim.zig");
const Rig = sim.Rig;

fn qwen435bConfig(c: *cfg.Config) void {
    c.layers = 40;
    c.hidden = 2048;
    c.streams = 4;
    c.lowrank = 256;
    c.intermediate = 512;
    c.experts = 256;
    c.top_k = 8;
    c.heads = 16;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.index_heads = 4;
    c.index_dim = 128;
    c.index_ratio = 4;
    c.index_budget = 2048;
    c.rotary = 64;
    c.key_heads = 16;
    c.value_heads = 32;
    c.key_dim = 128;
    c.value_dim = 128;
    c.conv = 4;
    c.vocab = 248320;
    c.context = 1048576;
    c.ple_count = 1;
    c.ple = @splat(false);
    c.ple[2] = true;
    c.ple_dim = 2048;
    c.ple_conv = 4;
    c.ngram = 3;
    c.ngram_parts = 128;
    for (0..c.layers) |i| c.kinds[i] = if (i % 4 == 3) .indexed_attention else .linear_attention;
}

fn simConfig(c: *cfg.Config) void {
    c.layers = 2;
    c.kinds[0] = .linear_attention;
    c.kinds[1] = .indexed_attention;
    c.ple = @splat(false);
    c.ple_count = 0;
    c.hidden = 256;
    c.streams = 4;
    c.lowrank = 64;
    c.intermediate = 256;
    c.experts = 0;
    c.top_k = 0;
    c.heads = 4;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.index_heads = 4;
    c.index_dim = 128;
    c.index_ratio = 4;
    c.index_budget = 12;
    c.rotary = 64;
    c.key_heads = 2;
    c.value_heads = 4;
    c.key_dim = 128;
    c.value_dim = 128;
    c.conv = 4;
    c.vocab = 64;
    c.context = 256;
    c.eps = 1e-6;
    c.theta = 10000.0;
}

fn makeProjections(rows: usize, pw: usize, seed: u64) ![]u16 {
    const data = try a.alloc(u16, rows * pw);
    var rng = std.Random.DefaultPrng.init(seed);
    for (data) |*w| w.* = sim.f32ToBf(rng.random().float(f32) * 2.0 - 1.0);
    return data;
}

fn pooledSlice(st: *const Rig.State, blocks: usize) []const u8 {
    const l = st.layout.layers[1];
    return st.buffer.backing.?[l.pooled.offset..][0 .. blocks * st.c.index_dim * 2];
}

fn kvSlice(st: *const Rig.State, range: layout_mod.Range, rows: usize) []const u8 {
    return st.buffer.backing.?[range.offset..][0 .. rows * st.c.kv_heads * st.c.head_dim * 2];
}

test "Qwen4 CUDA QSA compaction: exact before/after per-session and snapshot byte accounting" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    qwen435bConfig(&c);
    const window: usize = admission.serving_window;
    for ([_]usize{ 4096, 32768, 36864, 65536, 131072, 262144, 1048576 }) |cap| {
        const full = try layout_mod.Layout.of(&c, cap);
        const compact = try layout_mod.Layout.ofCompact(&c, cap);
        const before_raw = try full.rawIndexBytes(window);
        const after_raw = try compact.rawIndexBytes(window);
        try t.expectEqual(10 * cap * 128 * 2, before_raw);
        try t.expectEqual(10 * (window + 2) * 3 * 128 * 2, after_raw);
        try t.expectEqual(@as(usize, 138_240), after_raw);
        const before_dev = try full.deviceBytes(window);
        const after_dev = try compact.deviceBytes(window);
        try t.expectEqual(before_raw - after_raw, before_dev - after_dev);
        const o: admission.Options = .{ .capacity = cap, .window = window, .streams = 1, .budget = std.math.maxInt(u64) };
        const cuda_plan = try admission.Plan.make(&c, .cuda, 0, o, &p);
        const metal_plan = try admission.Plan.make(&c, .metal, 0, o, &p);
        try t.expectEqual(after_dev, cuda_plan.state);
        try t.expectEqual(before_dev, metal_plan.state);
        for (compact.layers[0..c.layers], 0..) |layer, li| {
            const st = [_]layout_mod.Range{ layer.conv, layer.recurrent, layer.ple, compact.indexTail(li) };
            const kv = [_]layout_mod.Range{ layer.key, layer.value, compact.indexKv(li), layer.pooled };
            for ([_][]const layout_mod.Range{ &st, &kv }) |ranges| for (ranges, 0..) |x, i| for (ranges[i + 1 ..]) |y| {
                if (x.bytes == 0 or y.bytes == 0) continue;
                try t.expect(x.offset + x.bytes <= y.offset or y.offset + y.bytes <= x.offset);
            };
        }
    }
    const full_64k = try layout_mod.Layout.of(&c, 65536);
    const compact_64k = try layout_mod.Layout.ofCompact(&c, 65536);
    const snap_before = try full_64k.savedBytes(&c, 65536);
    const snap_after = try compact_64k.savedBytes(&c, 65536);
    try t.expectEqual(@as(usize, 10 * 65536 * 256 - 10 * 3 * 256), snap_before - snap_after);
    c.index_ratio = 1;
    const r1 = try layout_mod.Layout.ofCompact(&c, 4096);
    try t.expectEqual(@as(usize, 0), try r1.rawIndexBytes(window));
    try t.expectEqual(@as(usize, 0), r1.indexTail(3).bytes);
}

test "Qwen4 CUDA QSA compaction: bit-exact parity across chunked prefill, decode, rollback, and snapshots" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    simConfig(&c);
    var rig: Rig = .{};
    try rig.init(&c, 64, 32);
    defer rig.deinit();

    const total: usize = 29;
    const proj = try makeProjections(total, rig.pw, 0x6567a);
    defer a.free(proj);
    const alt_proj = try makeProjections(total, rig.pw, 0x6567b);
    defer a.free(alt_proj);

    var ref = try Rig.State.openWithLayout(a, &rig.storage, &c, try layout_mod.Layout.of(&c, 64), 16, std.math.maxInt(u64));
    defer ref.deinitDrained();
    var cmp = try Rig.State.openWithLayout(a, &rig.storage, &c, try layout_mod.Layout.ofCompact(&c, 64), 16, std.math.maxInt(u64));
    defer cmp.deinitDrained();
    try ref.reset();
    try cmp.reset();

    const cuts = [_]struct { rows: usize, last_only: bool }{
        .{ .rows = 1, .last_only = false },
        .{ .rows = 2, .last_only = false },
        .{ .rows = 5, .last_only = true },
        .{ .rows = 3, .last_only = false },
        .{ .rows = 7, .last_only = true },
        .{ .rows = 1, .last_only = false },
        .{ .rows = 4, .last_only = false },
    };
    var pos: usize = 0;
    for (cuts) |cut| {
        try rig.step(&ref, proj, pos, cut.rows, cut.last_only);
        const ref_scores = try a.dupe(f32, rig.drv.last_scores);
        defer a.free(ref_scores);
        const ref_ids = try a.dupe(i32, rig.drv.last_ids);
        defer a.free(ref_ids);
        const ref_nkr = try a.dupe(i32, rig.drv.last_nkr);
        defer a.free(ref_nkr);
        const ref_spr = try a.dupe(i32, rig.drv.last_spr);
        defer a.free(ref_spr);
        try ref.keep(cut.rows);

        const prev_media = rig.drv.pool_media_calls;
        const prev_copy = rig.drv.copy_cols_calls;
        try rig.step(&cmp, proj, pos, cut.rows, cut.last_only);
        try t.expectEqual(@as(u32, @intCast(c.heads + c.kv_heads + c.index_heads)), rig.drv.prep_grid_y);
        const want_pools = (pos + cut.rows) / c.index_ratio - pos / c.index_ratio;
        if (want_pools > 0) {
            try t.expectEqual(prev_media + 1, rig.drv.pool_media_calls);
            try t.expectEqual(@as(u32, @intCast(want_pools)), rig.drv.pool_media_grid_x);
            try t.expectEqual(@as(c_int, 0), rig.drv.pool_media_n);
            try t.expectEqual(@as(c_int, @intCast((pos / c.index_ratio) * c.index_ratio)), rig.drv.pool_media_delta);
            try t.expect(rig.drv.pool_media_rope3 != 0);
        } else {
            try t.expectEqual(prev_media, rig.drv.pool_media_calls);
        }
        if (cut.rows > 1) try t.expectEqual(prev_copy + 1, rig.drv.copy_cols_calls);
        try cmp.keep(cut.rows);
        pos += cut.rows;
        try t.expectEqualSlices(u8, pooledSlice(&ref, pos / c.index_ratio), pooledSlice(&cmp, pos / c.index_ratio));
        try t.expectEqualSlices(u8, kvSlice(&ref, ref.layout.layers[1].key, pos), kvSlice(&cmp, cmp.layout.layers[1].key, pos));
        try t.expectEqualSlices(u8, kvSlice(&ref, ref.layout.layers[1].value, pos), kvSlice(&cmp, cmp.layout.layers[1].value, pos));
        if (pos > c.index_budget + c.index_ratio - 1) {
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ref_scores), std.mem.sliceAsBytes(rig.drv.last_scores));
            try t.expectEqualSlices(i32, ref_ids, rig.drv.last_ids);
            try t.expectEqualSlices(i32, ref_nkr, rig.drv.last_nkr);
            try t.expectEqualSlices(i32, ref_spr, rig.drv.last_spr);
        }
    }

    // Verify canonical zeroing of unused tail slots after aligned block boundary and partial keep (0..6) + abort.
    for (0..7) |keep_n| {
        try rig.step(&ref, alt_proj, pos, 6, false);
        try ref.keep(keep_n);
        try rig.step(&cmp, alt_proj, pos, 6, false);
        try cmp.keep(keep_n);
        const cur_pos = pos + keep_n;
        try t.expectEqual(cur_pos, cmp.pos);
        const tv = try cmp.current(cmp.layout.indexTail(1));
        const used = (cur_pos % c.index_ratio) * c.index_dim * 2;
        try t.expect(std.mem.allEqual(u8, cmp.buffer.backing.?[tv.offset + used ..][0 .. tv.len - used], 0));
        var p_cur = cur_pos;
        for (0..4) |_| {
            try rig.step(&ref, proj, p_cur % total, 1, false);
            const r_sc = try a.dupe(f32, rig.drv.last_scores);
            defer a.free(r_sc);
            const r_id = try a.dupe(i32, rig.drv.last_ids);
            defer a.free(r_id);
            try ref.keep(1);
            try rig.step(&cmp, proj, p_cur % total, 1, false);
            try cmp.keep(1);
            p_cur += 1;
            try t.expectEqualSlices(u8, pooledSlice(&ref, p_cur / c.index_ratio), pooledSlice(&cmp, p_cur / c.index_ratio));
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(r_sc), std.mem.sliceAsBytes(rig.drv.last_scores));
            try t.expectEqualSlices(i32, r_id, rig.drv.last_ids);
        }
        try ref.reset();
        try cmp.reset();
        try rig.step(&ref, proj, 0, pos, true);
        try ref.keep(pos);
        try rig.step(&cmp, proj, 0, pos, true);
        try cmp.keep(pos);
    }

    // Abort from last_only wide prefill must restore pre-step tail bit-for-bit.
    try rig.step(&cmp, alt_proj, pos, 6, true);
    try cmp.abort();
    try t.expectEqual(pos, cmp.pos);

    var snap_ref = try Rig.Snap.open(a, &ref, @splat(7), try Rig.Snap.charge(&ref));
    defer snap_ref.deinitDrained();
    try snap_ref.capture(&ref, @splat(7));
    var snap_cmp = try Rig.Snap.open(a, &cmp, @splat(7), try Rig.Snap.charge(&cmp));
    defer snap_cmp.deinitDrained();
    try snap_cmp.capture(&cmp, @splat(7));
    try t.expect(snap_cmp.bytes < snap_ref.bytes);

    var dst = try Rig.State.openWithLayout(a, &rig.storage, &c, try layout_mod.Layout.ofCompact(&c, 128), 16, std.math.maxInt(u64));
    defer dst.deinitDrained();
    try dst.reset();
    try snap_cmp.restore(&dst, @splat(7));
    try t.expectEqual(pos, dst.pos);
    for (0..6) |step_i| {
        try rig.step(&ref, proj, pos + step_i, 1, false);
        const r_sc = try a.dupe(f32, rig.drv.last_scores);
        defer a.free(r_sc);
        const r_id = try a.dupe(i32, rig.drv.last_ids);
        defer a.free(r_id);
        try ref.keep(1);
        try rig.step(&dst, proj, pos + step_i, 1, false);
        try dst.keep(1);
        try t.expectEqualSlices(u8, pooledSlice(&ref, (pos + step_i + 1) / c.index_ratio), pooledSlice(&dst, (pos + step_i + 1) / c.index_ratio));
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(r_sc), std.mem.sliceAsBytes(rig.drv.last_scores));
        try t.expectEqualSlices(i32, r_id, rig.drv.last_ids);
    }
}

test "Qwen4 CUDA QSA compaction: planted negative controls catch corruption, off-by-one, and OOM cleanly" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    simConfig(&c);
    var rig: Rig = .{};
    try rig.init(&c, 64, 32);
    defer rig.deinit();
    const proj = try makeProjections(24, rig.pw, 0xbadc0de);
    defer a.free(proj);

    var ref = try Rig.State.openWithLayout(a, &rig.storage, &c, try layout_mod.Layout.of(&c, 64), 16, std.math.maxInt(u64));
    defer ref.deinitDrained();
    var cmp = try Rig.State.openWithLayout(a, &rig.storage, &c, try layout_mod.Layout.ofCompact(&c, 64), 16, std.math.maxInt(u64));
    defer cmp.deinitDrained();
    try ref.reset();
    try cmp.reset();
    try rig.step(&ref, proj, 0, 19, true);
    try ref.keep(19);
    try rig.step(&cmp, proj, 0, 19, true);
    try cmp.keep(19);

    // Control A: 1-bit corruption in persisted index_tail must change pooled block 4 and downstream scores.
    const tail_view = try cmp.current(cmp.layout.indexTail(1));
    cmp.buffer.backing.?[tail_view.offset + 1] ^= 0x40;
    try rig.step(&ref, proj, 19, 1, false);
    const ref_sc = try a.dupe(f32, rig.drv.last_scores);
    defer a.free(ref_sc);
    try ref.keep(1);
    try rig.step(&cmp, proj, 19, 1, false);
    try cmp.keep(1);
    try t.expect(!std.mem.eql(u8, pooledSlice(&ref, 5), pooledSlice(&cmp, 5)));
    try t.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(ref_sc), std.mem.sliceAsBytes(rig.drv.last_scores)));

    // Control B: off-by-one RoPE delta (+1) in fn_qsa_pool_media must diverge pooled bits and scores.
    try ref.reset();
    try cmp.reset();
    try rig.step(&ref, proj, 0, 20, true);
    const ref_sc2 = try a.dupe(f32, rig.drv.last_scores);
    defer a.free(ref_sc2);
    try ref.keep(20);
    rig.drv.inject_delta_offset = 1;
    try rig.step(&cmp, proj, 0, 20, true);
    rig.drv.inject_delta_offset = 0;
    try cmp.keep(20);
    try t.expect(!std.mem.eql(u8, pooledSlice(&ref, 5), pooledSlice(&cmp, 5)));
    try t.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(ref_sc2), std.mem.sliceAsBytes(rig.drv.last_scores)));

    // Control C: off-by-one misaligned history row read (+1) must diverge pooled bits and scores.
    try cmp.reset();
    rig.drv.inject_tail_shift = 1;
    try rig.step(&cmp, proj, 0, 20, true);
    rig.drv.inject_tail_shift = 0;
    try cmp.keep(20);
    try t.expect(!std.mem.eql(u8, pooledSlice(&ref, 5), pooledSlice(&cmp, 5)));
    try t.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(ref_sc2), std.mem.sliceAsBytes(rig.drv.last_scores)));

    // Control D: cross-mode snapshot restore refuses without mutating destination bytes.
    var snap_cmp = try Rig.Snap.open(a, &cmp, @splat(3), try Rig.Snap.charge(&cmp));
    defer snap_cmp.deinitDrained();
    try snap_cmp.capture(&cmp, @splat(3));
    const before_ref = try a.dupe(u8, ref.buffer.backing.?);
    defer a.free(before_ref);
    try t.expectError(error.Qwen4SnapshotLayout, snap_cmp.restore(&ref, @splat(3)));
    try t.expectEqualSlices(u8, before_ref, ref.buffer.backing.?);

    // Control E: compact rewind refuses cross-block non-boundary rewind and allows block-boundary rewind.
    try rig.step(&cmp, proj, 20, 2, false);
    try cmp.keep(2);
    try t.expectError(error.Qwen4StatePhase, cmp.rewind(17));
    try cmp.rewind(21);
    try cmp.rewind(16);
    try t.expectEqual(@as(usize, 16), cmp.pos);

    // Control F: missing captured(indexed_layer) is refused before committing compact state.
    try cmp.begin(1);
    try cmp.captured(0);
    try t.expectError(error.Qwen4StateMissingRow, cmp.advanced(&.{1}));
    try cmp.abort();

    // Control G: host OOM unwinding leaks zero bytes during compact State and Snapshot open.
    for (0..4) |fail_idx| {
        var fa = t.FailingAllocator.init(a, .{ .fail_index = fail_idx, .resize_fail_index = 0 });
        const lay = try layout_mod.Layout.ofCompact(&c, 32);
        var s = Rig.State.openWithLayout(fa.allocator(), &rig.storage, &c, lay, 4, std.math.maxInt(u64)) catch |err| {
            try t.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer s.deinitDrained();
        try s.reset();
        var sn = Rig.Snap.open(fa.allocator(), &s, @splat(9), try Rig.Snap.charge(&s)) catch |err| {
            try t.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer sn.deinitDrained();
    }
}
