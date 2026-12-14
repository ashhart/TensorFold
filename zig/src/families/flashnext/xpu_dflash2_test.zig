//! Host checks of the Flash Next DFlash2 drafter without a device: Q4-G32 packing, ring cursors, RoPE and TP splits.
const std = @import("std");
const ld = @import("xpu_load.zig");
const df2 = @import("xpu_dflash2.zig");
const t = std.testing;
const bfVal = df2.bfVal;
const toBf = df2.toBf;
const rbf = df2.rbf;

fn gaussBf16(rng: std.Random, out: []u16, scale: f32) void {
    for (out) |*v| v.* = toBf(rng.floatNorm(f32) * scale);
}

fn cosine(a: []const f64, b: []const f64) f64 {
    var ab: f64 = 0;
    var aa: f64 = 0;
    var bb: f64 = 0;
    for (a, b) |x, y| {
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    return ab / @sqrt(aa * bb);
}

const Quantized = struct {
    w: []u32,
    s: []u16,
    b: []u16,
    fn init(src: []const u16, n: usize, k: usize) !Quantized {
        const q: Quantized = .{ .w = try t.allocator.alloc(u32, n * k / 8), .s = try t.allocator.alloc(u16, n * k / 32), .b = try t.allocator.alloc(u16, n * k / 32) };
        try df2.quantize(null, std.mem.sliceAsBytes(src), n, k, q.w, q.s, q.b);
        return q;
    }
    fn deinit(q: Quantized) void {
        t.allocator.free(q.w);
        t.allocator.free(q.s);
        t.allocator.free(q.b);
    }
};

test "dflash2 q4: quantizeBf16ToQ4G32 round trip keeps cosine above 0.995 (weights and their products)" {
    const n = 64;
    const k = 2048;
    var prng: std.Random.DefaultPrng = .init(0x0df1a5);
    const rng = prng.random();
    const src = try t.allocator.alloc(u16, n * k);
    defer t.allocator.free(src);
    gaussBf16(rng, src, 0.02);
    const q = try Quantized.init(src, n, k);
    defer q.deinit();

    const ref = try t.allocator.alloc(f64, n * k);
    defer t.allocator.free(ref);
    const got = try t.allocator.alloc(f64, n * k);
    defer t.allocator.free(got);
    for (0..n) |row| for (0..k) |i| {
        ref[row * k + i] = bfVal(src[row * k + i]);
        got[row * k + i] = df2.dequant(q.w, q.s, q.b, k, row, i);
    };
    const c_all = cosine(ref, got);
    try t.expect(c_all > 0.995);
    for (0..n) |row| try t.expect(cosine(ref[row * k ..][0..k], got[row * k ..][0..k]) > 0.99);

    // y = W x through the quantized rows
    var x: [k]f64 = undefined;
    for (&x) |*v| v.* = bfVal(toBf(rng.floatNorm(f32)));
    var y_ref: [n]f64 = undefined;
    var y_got: [n]f64 = undefined;
    for (0..n) |row| {
        y_ref[row] = 0;
        y_got[row] = 0;
        for (0..k) |i| {
            y_ref[row] += ref[row * k + i] * x[i];
            y_got[row] += got[row * k + i] * x[i];
        }
    }
    try t.expect(cosine(&y_ref, &y_got) > 0.995);
}

test "dflash2 q4: a constant group and a group on a 16-level grid round trip exactly" {
    var x: [32]f32 = @splat(bfVal(toBf(-0.375)));
    var w: [4]u32 = undefined;
    var r = df2.quantGroup(&x, &w);
    for (0..32) |i| try t.expectEqual(x[i], @as(f32, @floatFromInt((w[i / 8] >> @intCast(4 * (i % 8))) & 15)) * bfVal(r.s) + bfVal(r.b));
    for (&x, 0..) |*v, i| v.* = -1.0 + 0.25 * @as(f32, @floatFromInt((i * 7) % 16));
    r = df2.quantGroup(&x, &w);
    for (0..32) |i| try t.expectEqual(x[i], @as(f32, @floatFromInt((w[i / 8] >> @intCast(4 * (i % 8))) & 15)) * bfVal(r.s) + bfVal(r.b));
}

test "dflash2 q4: PackJob tiles hold the quantized rows (packing parity with xpu_load) and row views address them" {
    const n = 40; // two full 16-column tiles and a partial one
    const k = 96; // 3 groups
    const groups = k / 32;
    const nb_total = (n + 15) / 16;
    var prng: std.Random.DefaultPrng = .init(7);
    var src: [n * k]u16 = undefined;
    gaussBf16(prng.random(), &src, 1.0);
    const q = try Quantized.init(&src, n, k);
    defer q.deinit();

    // stacked parts quantize row by row: q | k | v quantized apart equal the whole
    const top = try Quantized.init(src[0 .. 32 * k], 32, k);
    defer top.deinit();
    const tail = try Quantized.init(src[32 * k ..], n - 32, k);
    defer tail.deinit();
    try t.expectEqualSlices(u32, q.w[0 .. 32 * k / 8], top.w);
    try t.expectEqualSlices(u32, q.w[32 * k / 8 ..], tail.w);
    try t.expectEqualSlices(u16, q.s[32 * groups ..], tail.s);
    try t.expectEqualSlices(u16, q.b[0 .. 32 * groups], top.b);

    var w_out: [nb_total * groups * 64]u32 = undefined;
    var s_out: [nb_total * groups * 16]u16 = undefined;
    var b_out: [nb_total * groups * 16]u16 = undefined;
    const job: ld.PackJob = .{
        .w_in = std.mem.sliceAsBytes(q.w),
        .s_in = std.mem.sliceAsBytes(q.s),
        .b_in = std.mem.sliceAsBytes(q.b),
        .w_out = &w_out,
        .s_out = &s_out,
        .b_out = &b_out,
        .n = n,
        .groups = groups,
        .nb_total = nb_total,
        .per = nb_total,
    };
    job.packRange(0, nb_total);
    for ([_]usize{ 0, 16, 32 }) |lo| {
        const at = df2.viewOffsets(k, lo);
        const vw: []const u32 = @as([*]const u32, @ptrCast(&w_out))[at.w / 4 ..][0 .. w_out.len - at.w / 4];
        const vs: []const u16 = s_out[at.sb / 2 ..];
        const vb: []const u16 = b_out[at.sb / 2 ..];
        for (lo..n) |row| for (0..k) |i| {
            const local = row - lo;
            const tg = (local / 16) * groups + i / 32;
            const lane = local % 16;
            const word = vw[tg * 64 + ((i % 32) / 8) * 16 + lane];
            const v = @as(f32, @floatFromInt((word >> @intCast(4 * (i % 8))) & 15)) * bfVal(vs[tg * 16 + lane]) + bfVal(vb[tg * 16 + lane]);
            try t.expectEqual(df2.dequant(q.w, q.s, q.b, k, row, i), v);
        };
    }
}

// The ring's cursors, against a simulated ring of positions.

const Ring = struct {
    slot: []i64,
    cur: df2.Cursor = .{},

    fn absorb(r: *Ring, pos0: usize, n: usize, skip_below: usize) void {
        const lo = df2.Cursor.firstRow(pos0, n, skip_below, r.slot.len);
        for (pos0 + lo..pos0 + n) |p| r.slot[p % r.slot.len] = @intCast(p);
        r.cur.absorbed(pos0, n, lo);
    }

    /// Every key a block at `committed` reads holds its own position.
    fn expectLive(r: *const Ring, committed: usize, window: usize) !void {
        try t.expectEqual(committed, r.cur.end);
        for (r.cur.first(committed, window)..committed) |p| try t.expectEqual(@as(i64, @intCast(p)), r.slot[p % r.slot.len]);
    }
};

test "dflash2 ring: prefill skips rows before the prompt's last window and the ring holds that window" {
    const window = 2048;
    var slot: [window]i64 = @splat(-1);
    var r: Ring = .{ .slot = &slot };
    const prompt = 5000;
    const skip = prompt - window;
    try t.expectEqual(@as(usize, 2048), df2.Cursor.firstRow(0, 2048, skip, window));
    var at: usize = 0;
    while (at < prompt) {
        const n = @min(2048, prompt - at);
        r.absorb(at, n, skip);
        at += n;
    }
    try t.expectEqual(@as(usize, skip), r.cur.from);
    try t.expectEqual(@as(usize, prompt), r.cur.end);
    try t.expectEqual(@as(usize, prompt - window + 1), r.cur.first(prompt, window));
    try r.expectLive(prompt, window);
    // nothing from before the skip was written
    for (slot) |p| try t.expect(p >= skip);
}

test "dflash2 ring: a window keeps only its accepted rows, and a long run of rounds keeps every live key" {
    const window = 2048;
    var slot: [window]i64 = @splat(-1);
    var r: Ring = .{ .slot = &slot };
    r.absorb(0, 100, 0);
    // an 8-row window at 100 of which 3 rows are kept
    r.absorb(100, 3, 0);
    try t.expectEqual(@as(usize, 103), r.cur.end);
    try t.expectEqual(@as(i64, -1), slot[103]);
    try r.expectLive(103, window);
    var prng: std.Random.DefaultPrng = .init(11);
    const rng = prng.random();
    var pos: usize = 103;
    for (0..3000) |_| {
        const n = switch (rng.uintLessThan(u8, 4)) {
            0 => 1, // a plain step
            1, 2 => 1 + rng.uintLessThan(usize, 16), // the kept rows of a verify window
            else => 1 + rng.uintLessThan(usize, 2048), // a prompt chunk
        };
        r.absorb(pos, n, 0);
        pos += n;
        try r.expectLive(pos, window);
    }
}

test "dflash2 ring: a prompt-cache restore brings back the saved keys and cursors, and a reset forgets them" {
    const window = 64;
    var slot: [window]i64 = @splat(-1);
    var r: Ring = .{ .slot = &slot };
    r.absorb(0, 50, 0);
    const saved_slot = slot;
    const saved = r.cur;
    r.absorb(50, 40, 0);
    r.absorb(90, 5, 0);
    try t.expect(!std.mem.eql(i64, &saved_slot, &slot));
    slot = saved_slot;
    r.cur = saved;
    try r.expectLive(50, window);
    // the restored stream continues from the snapshot's position
    r.absorb(50, 10, 0);
    try r.expectLive(60, window);
    // a reset: no context, and a later prompt starts it where it begins
    r.cur = .{};
    try t.expectEqual(@as(usize, 0), r.cur.first(0, window));
    r.absorb(0, 8, 0);
    try t.expectEqual(@as(usize, 0), r.cur.from);
    // a gap restarts the context after it, a rewind before `from` restarts it at the rewind
    r.absorb(20, 4, 0);
    try t.expectEqual(@as(usize, 20), r.cur.from);
    r.absorb(10, 4, 0);
    try t.expectEqual(@as(usize, 10), r.cur.from);
    try t.expectEqual(@as(usize, 14), r.cur.end);
}

test "dflash2: RoPE inverse frequencies match HF's default rope at theta 1e7" {
    const inv = df2.invFreq(10_000_000);
    try t.expectEqual(@as(f32, 1.0), inv[0]);
    try t.expectApproxEqRel(@as(f32, @floatCast(1.0 / std.math.pow(f64, 1e7, 126.0 / 128.0))), inv[63], 1e-6);
    for (1..64) |i| try t.expect(inv[i] < inv[i - 1]);
}

test "dflash2 tp: tpCheck and shardCopy partition full-vocab draft logits across TP={2,4}" {
    try df2.tpCheck(248320, 2, 8);
    try df2.tpCheck(248320, 4, 8);
    try t.expectError(error.DrafterVocabSplit, df2.tpCheck(248320, 3, 8));
    try t.expectError(error.DrafterBlockTooWide, df2.tpCheck(248320, 2, 17));
    const cp = df2.shardCopy(3, 1, 248320, 124160);
    try t.expectEqual(@as(usize, (3 * 248320 + 124160) * 2), cp.dst);
    try t.expectEqual(@as(usize, 3 * 124160 * 2), cp.src);
    try t.expectEqual(@as(usize, 124160 * 2), cp.len);
}

test "dflash2 dense: rowView offsets dense BF16 tile matrices by lo * k * 2 bytes" {
    var buf: [64]u8 = undefined;
    const base: *anyopaque = @ptrCast(&buf[0]);
    const q: ld.Projection = .{ .w = base, .n = 2560, .k = 2048 };
    const v = df2.rowView(q, 2048, 512);
    try t.expectEqual(@intFromPtr(base) + 2048 * 2048 * 2, @intFromPtr(v.w.?));
    try t.expect(v.s == null and v.b == null);
    try t.expectEqual(@as(usize, 512), v.n);
    try t.expectEqual(@as(usize, 2048), v.k);
}

test "dflash2 target: a 4-bit target refuses the drafter by name, and an FP8 target takes it" {
    try t.expectError(error.DrafterNeedsFp8Target, df2.targetCheck(false));
    try df2.targetCheck(true);
}
