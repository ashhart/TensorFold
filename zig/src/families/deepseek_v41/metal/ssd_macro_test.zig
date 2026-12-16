//! dsv41 ssd macro: the layer-major prompt plan's budget, refusals, pass order and order-exactness oracle.
const std = @import("std");
const host = @import("dsv41");
const macro = @import("ssd_macro.zig");
const ref = @import("ssd_macro_ref.zig");

const Config = host.config.Config;
const t = std.testing;
const gib: u64 = 1 << 30;

/// One release layer's routed MXFP4 experts (w1, w3 codes and scales, then w2's): fsr.expertStrides summed, times 384.
fn releaseLayerBytes(c: *const Config) u64 {
    const hd: u64 = c.hidden;
    const w: u64 = c.expert_width;
    const one = 2 * (w * (hd / 2) + w * (hd / 32)) + hd * (w / 2) + hd * (w / 32);
    return one * c.experts;
}

test "dsv41 ssd macro: a 32K release prompt on a 64 GiB Mac reads each encoder layer once instead of 8 times" {
    const c: Config = .{ .format = .release_fp8 };
    try t.expectEqual(@as(u32, 20), try macro.encoderLayers(&c));
    const per = releaseLayerBytes(&c);
    var bytes: [20]u64 = @splat(per);
    bytes[3] = per + 4096;
    const ends = try macro.uniformEnds(t.allocator, 32768, 4096);
    defer t.allocator.free(ends);
    const in: macro.Input = .{ .enabled = true, .ends = ends, .chunk = 4096, .layer_bytes = &bytes, .resident_bytes = 12 * gib, .ceiling_bytes = 48 * gib };
    const p = try macro.plan(&c, in);
    const row: u64 = 2 * (4 * 5120 * 2 + 4 * 4);
    const stream = 20 * per + 4096;
    try t.expectEqual(macro.Mode.layer_major, p.mode);
    try t.expectEqual(@as(u32, 8), p.chunks);
    try t.expectEqual(@as(u32, 32768), p.rows);
    try t.expectEqual(row, p.row_carry);
    try t.expectEqual(row * 32768, p.carry_bytes);
    try t.expectEqual(2 * (per + 4096), p.window_bytes);
    try t.expectEqual(12 * gib + row * 32768 + 2 * (per + 4096), p.total_bytes);
    try t.expect(p.total_bytes <= 48 * gib);
    try t.expectEqual(stream, p.stream_bytes);
    try t.expectEqual(stream, p.reads_layer_major);
    try t.expectEqual(8 * stream, p.reads_chunk_major);
    // the default is main's order, whatever the saving
    var off = in;
    off.enabled = false;
    const q = try macro.plan(&c, off);
    try t.expectEqual(macro.Mode.chunk_major, q.mode);
    try t.expectEqual(row * 4096, q.carry_bytes);
    try t.expectEqual(8 * stream, q.reads_chunk_major);
}

test "dsv41 ssd macro: no saving keeps main's order (one chunk, or every layer cached)" {
    const c = host.config.tiny();
    const bytes = [_]u64{ 100_000, 200_000, 300_000, 400_000 };
    const S: u64 = 1_000_000;
    const one = [_]u32{7};
    var in: macro.Input = .{ .enabled = true, .ends = &one, .chunk = 8, .layer_bytes = &bytes, .resident_bytes = 0, .ceiling_bytes = 1 << 30 };
    try t.expectEqual(macro.Mode.chunk_major, (try macro.plan(&c, in)).mode);
    const ends = [_]u32{ 8, 16, 21 };
    in.ends = &ends;
    const row = try macro.rowCarry(&c);
    try t.expectEqual(@as(u64, 2 * (4 * 256 * 2 + 4 * 4)), row);
    // the streamed bytes fit beside the chunk buffers, so chunk-major reads them once too
    in.ceiling_bytes = row * 8 + S;
    const cached = try macro.plan(&c, in);
    try t.expectEqual(macro.Mode.chunk_major, cached.mode);
    try t.expectEqual(S, cached.reads_chunk_major);
    // one byte short of caching them: three reads chunk-major, one layer-major
    in.ceiling_bytes = row * 8 + S - 1;
    const lm = try macro.plan(&c, in);
    try t.expectEqual(macro.Mode.layer_major, lm.mode);
    try t.expectEqual(3 * S, lm.reads_chunk_major);
    try t.expectEqual(S, lm.reads_layer_major);
    try t.expectEqual(row * 21 + 800_000, lm.total_bytes);
    // the saving, but a byte short of two prompts' streams and two layers: refused
    in.ceiling_bytes = row * 21 + 800_000 - 1;
    try t.expectError(error.MemoryCeilingExceeded, macro.plan(&c, in));
    // without prefetch one layer is held
    in.prefetch = false;
    in.ceiling_bytes = row * 21 + 400_000;
    try t.expectEqual(macro.Mode.layer_major, (try macro.plan(&c, in)).mode);
    in.ceiling_bytes -= 1;
    try t.expectError(error.MemoryCeilingExceeded, macro.plan(&c, in));
    // resident bytes count against both orders
    in.ceiling_bytes += 1 + 5;
    in.resident_bytes = 5;
    try t.expectEqual(row * 21 + 400_005, (try macro.plan(&c, in)).total_bytes);
}

test "dsv41 ssd macro: malformed inputs and unsupported configs are refused before any plan" {
    const c = host.config.tiny();
    const bytes = [_]u64{ 1, 2, 3, 4 };
    const ok = [_]u32{ 8, 16, 21 };
    const base: macro.Input = .{ .enabled = true, .ends = &ok, .chunk = 8, .layer_bytes = &bytes, .resident_bytes = 0, .ceiling_bytes = 1 };
    const bad_ends = [_][]const u32{ &.{}, &.{0}, &.{ 8, 8 }, &.{ 8, 4 }, &.{9}, &.{ 8, 17 } };
    for (bad_ends) |e| {
        var in = base;
        in.ends = e;
        try t.expectError(error.BadChunks, macro.plan(&c, in));
    }
    var in = base;
    in.chunk = 0;
    try t.expectError(error.BadRows, macro.plan(&c, in));
    in = base;
    in.layer_bytes = bytes[0..3];
    try t.expectError(error.BadLayerBytes, macro.plan(&c, in));
    in = base;
    const huge = [_]u64{ std.math.maxInt(u64), 1, 0, 0 };
    in.layer_bytes = &huge;
    try t.expectError(error.Overflow, macro.plan(&c, in));
    // an encoder layer reading candidates an earlier encoder layer wrote would need them for the whole prompt
    var cand = c;
    cand.candidate_source = 2;
    cand.index_sources = host.config.Ids.of(&.{ 2, 3, 4 });
    try t.expect(cand.usesCandidates(3));
    try t.expectError(error.CandidatesInEncoder, macro.plan(&cand, base));
    var flat = c;
    flat.compress_ratios = host.config.Ids.of(&.{ 0, 0, 2, 2, 2, 2, 2, 2 });
    try t.expectError(error.NoDecoder, macro.plan(&flat, base));
    var deep: Config = .{};
    deep.layers = macro.max_layers + 1;
    try t.expectError(error.TooManyLayers, macro.plan(&deep, base));
    var streams = c;
    streams.hc_mult = 0;
    try t.expectError(error.BadRows, macro.plan(&streams, base));
}

test "dsv41 ssd macro: both orders run every (layer, chunk) once, layer-major chunks ascending within a layer" {
    const ends = [_]u32{ 8, 13, 21, 29 };
    const p: macro.Plan = .{ .mode = .layer_major, .rows = 29, .chunks = 4, .encoder_layers = 3, .row_carry = 0, .carry_bytes = 0, .window_bytes = 0, .total_bytes = 0, .stream_bytes = 0, .reads_chunk_major = 0, .reads_layer_major = 0 };
    for ([_]macro.Mode{ .chunk_major, .layer_major }) |mode| {
        var q = p;
        q.mode = mode;
        var o = macro.Order.of(q, &ends);
        try t.expectEqual(@as(usize, 12), o.len());
        var seen: [3][4]bool = @splat(@splat(false));
        var i: usize = 0;
        while (o.next()) |st| : (i += 1) {
            try t.expect(!seen[st.layer][st.chunk]);
            seen[st.layer][st.chunk] = true;
            try t.expectEqual(if (st.chunk == 0) @as(u32, 0) else ends[st.chunk - 1], st.a);
            try t.expectEqual(ends[st.chunk], st.b);
            try t.expectEqual(st.layer == 0, st.first);
            try t.expectEqual(st.layer == 2, st.last);
            const want_layer: usize = if (mode == .chunk_major) i % 3 else i / 4;
            const want_chunk: usize = if (mode == .chunk_major) i / 3 else i % 4;
            try t.expectEqual(want_layer, st.layer);
            try t.expectEqual(want_chunk, st.chunk);
        }
        try t.expectEqual(@as(usize, 12), i);
        try t.expectEqual(@as(?macro.Step, null), o.next());
    }
    const u = try macro.uniformEnds(t.allocator, 21, 8);
    defer t.allocator.free(u);
    try t.expectEqualSlices(u32, &.{ 8, 16, 21 }, u);
    try t.expectError(error.BadRows, macro.uniformEnds(t.allocator, 0, 8));
}

test "dsv41 ssd macro: a final partial chunk whose rounded end passes u32 still ends at rows" {
    const max = std.math.maxInt(u32);
    const cases = [_][3]u32{ .{ 4_000_000_000, 3_000_000_000, 2 }, .{ max, max - 1, 2 }, .{ max, (max - 1) / 2, 3 } };
    for (cases) |c| {
        const u = try macro.uniformEnds(t.allocator, c[0], c[1]);
        defer t.allocator.free(u);
        try t.expectEqual(@as(usize, c[2]), u.len);
        for (u, 0..) |e, k| try t.expect(e > (if (k == 0) 0 else u[k - 1]) and (k + 1 == u.len or e == (k + 1) * c[1]));
        try t.expectEqual(c[0], u[u.len - 1]);
    }
}

fn prompt(a: std.mem.Allocator, rows: usize, seed: u64) ![]u32 {
    const ids = try a.alloc(u32, rows);
    var prng = std.Random.DefaultPrng.init(seed);
    for (ids) |*id| id.* = prng.random().int(u16);
    return ids;
}

fn runBoth(c: *const Config, ids: []const u32, ends: []const u32, fault: ref.Fault) !bool {
    var cm = try ref.run(t.allocator, c, ids, ends, .chunk_major, fault);
    defer cm.deinit(t.allocator);
    var lm = try ref.run(t.allocator, c, ids, ends, .layer_major, fault);
    defer lm.deinit(t.allocator);
    return cm.same(&lm);
}

test "dsv41 ssd macro oracle: layer-major leaves chunk-major's streams, keys and blocks bit for bit" {
    const release: Config = .{ .format = .release_fp8 };
    for ([_]Config{ host.config.tiny(), release }) |c| {
        const ids = try prompt(t.allocator, 37, 0x55d1 + c.layers);
        defer t.allocator.free(ids);
        // uneven cuts (an image span ends a chunk early) and the single-row and single-chunk edges
        const cuts = [_][]const u32{ &.{ 8, 16, 24, 32, 37 }, &.{ 5, 13, 14, 22, 30, 37 }, &.{37}, &.{ 1, 2, 3, 37 } };
        for (cuts) |ends| try t.expect(try runBoth(&c, ids, ends, .none));
        // one-row chunks equal one chunk of the whole prompt: the oracle's own chunk-invariance
        var each: [37]u32 = undefined;
        for (&each, 1..) |*e, i| e.* = @intCast(i);
        var whole = try ref.run(t.allocator, &c, ids, &.{37}, .chunk_major, .none);
        defer whole.deinit(t.allocator);
        var rows = try ref.run(t.allocator, &c, ids, &each, .layer_major, .none);
        defer rows.deinit(t.allocator);
        try t.expect(whole.same(&rows));
        try t.expect(whole.filled[2] > 0);
    }
}

test "dsv41 ssd macro oracle: planted controls (unmasked blocks, a chunk of carried streams, reversed chunks) differ" {
    const release: Config = .{ .format = .release_fp8 };
    for ([_]Config{ host.config.tiny(), release }) |c| {
        const ids = try prompt(t.allocator, 37, 0xc0de + c.layers);
        defer t.allocator.free(ids);
        const ends = [_]u32{ 8, 16, 24, 32, 37 };
        try t.expect(!try runBoth(&c, ids, &ends, .unmasked));
        try t.expect(!try runBoth(&c, ids, &ends, .chunk_carry));
        try t.expectError(error.BlockNotReady, runBoth(&c, ids, &ends, .reversed));
        // a fault only layer-major's runner plants leaves chunk-major as it was
        var cm = try ref.run(t.allocator, &c, ids, &ends, .chunk_major, .none);
        defer cm.deinit(t.allocator);
        var carry = try ref.run(t.allocator, &c, ids, &ends, .chunk_major, .chunk_carry);
        defer carry.deinit(t.allocator);
        try t.expect(cm.same(&carry));
    }
}

test "dsv41 ssd macro oracle: a run's state survives every allocation failure" {
    const c = host.config.tiny();
    const ids = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5 };
    const ends = [_]u32{ 4, 9 };
    const S = struct {
        fn go(a: std.mem.Allocator, cc: *const Config, i: []const u32, e: []const u32) !void {
            var s = try ref.run(a, cc, i, e, .layer_major, .none);
            s.deinit(a);
        }
    };
    try t.checkAllAllocationFailures(t.allocator, S.go, .{ &c, @as([]const u32, &ids), @as([]const u32, &ends) });
}

test "dsv41 ssd macro: enabled plans never exceed ceiling_bytes on single-chunk or imbalanced prefetch" {
    const c = host.config.tiny();
    const row = try macro.rowCarry(&c);

    // Case 1: imbalanced encoder layers where 2*widest prefetch window exceeds sum(layer_bytes) and ceiling.
    const skewed = [_]u64{ 50_000, 50_000, 50_000, 850_000 };
    const multi = [_]u32{ 8, 16, 21 };
    const cm_carry = row * 8;
    var in: macro.Input = .{
        .enabled = true,
        .ends = &multi,
        .chunk = 8,
        .layer_bytes = &skewed,
        .resident_bytes = 0,
        .ceiling_bytes = cm_carry + 1_000_000,
        .prefetch = true,
    };
    try t.expectError(error.MemoryCeilingExceeded, macro.plan(&c, in));
    // Raising ceiling to cover the 2*widest prefetch window admits cleanly with total_bytes <= ceiling_bytes.
    in.ceiling_bytes = cm_carry + 1_700_000;
    const ok_skew = try macro.plan(&c, in);
    try t.expect(ok_skew.total_bytes <= in.ceiling_bytes);

    // Case 2: single-chunk enabled prompt whose chunk-major footprint exceeds ceiling_bytes must refuse.
    const one = [_]u32{8};
    const balanced = [_]u64{ 100_000, 200_000, 300_000, 400_000 };
    var single: macro.Input = .{
        .enabled = true,
        .ends = &one,
        .chunk = 8,
        .layer_bytes = &balanced,
        .resident_bytes = 1000,
        .ceiling_bytes = 1000 + cm_carry + 800_000 - 1,
        .prefetch = true,
    };
    try t.expectError(error.MemoryCeilingExceeded, macro.plan(&c, single));
    single.ceiling_bytes += 1;
    const ok_single = try macro.plan(&c, single);
    try t.expectEqual(macro.Mode.chunk_major, ok_single.mode);
    try t.expect(ok_single.total_bytes <= single.ceiling_bytes);

    // Control: disabled opt-in still returns chunk-major regardless of ceiling_bytes.
    single.enabled = false;
    single.ceiling_bytes = 1;
    const off = try macro.plan(&c, single);
    try t.expectEqual(macro.Mode.chunk_major, off.mode);
}
