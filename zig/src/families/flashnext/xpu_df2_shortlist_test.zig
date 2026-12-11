//! Host unit tests for DFlash2 shortlist hysteresis and offset-aware top-16 merge.
const std = @import("std");
const sl = @import("xpu_df2_shortlist.zig");

fn bfVal(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn toBf(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if (std.math.isNan(f)) return @intCast((u >> 16) | 0x40);
    return @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

fn rbf(f: f32) f32 {
    return bfVal(toBf(f));
}

fn dfBeats(av: f32, ai: i32, bv: f32, bi: i32) bool {
    return av > bv or (av == bv and ai < bi);
}

fn dfLogit(x: u16, mult: f32, softcap: f32) f32 {
    var v = bfVal(x);
    if (mult != 1.0) v = rbf(v * mult);
    if (softcap > 0.0) v = rbf(std.math.tanh(v / softcap) * softcap);
    return if (std.math.isNan(v)) -std.math.inf(f32) else v;
}

const Top16 = struct {
    v: [16]f32,
    i: [16]i32,
};

/// Exact host mirror of `fn_df2_topk16_stage1_off` and `fn_df2_topk16_stage2` for one row.
fn hostTopk16Slice(logits: []const u16, id_offset: i32, mult: f32, softcap: f32) Top16 {
    const n_cols = logits.len;
    const per = (n_cols + 31) / 32;
    var pv: [512]f32 = @splat(-std.math.inf(f32));
    var pi: [512]i32 = @splat(std.math.maxInt(i32));

    for (0..32) |w| {
        const lo = w * per;
        const hi = @min(n_cols, lo + per);
        var prev_v: f32 = std.math.inf(f32);
        var prev_i: i32 = -1;
        for (0..16) |k| {
            var bv: f32 = -std.math.inf(f32);
            var bi: i32 = std.math.maxInt(i32);
            for (lo..hi) |idx| {
                const v = dfLogit(logits[idx], mult, softcap);
                const id: i32 = id_offset + @as(i32, @intCast(idx));
                if (dfBeats(prev_v, prev_i, v, id) and dfBeats(v, id, bv, bi)) {
                    bv = v;
                    bi = id;
                }
            }
            pv[w * 16 + k] = bv;
            pi[w * 16 + k] = bi;
            prev_v = bv;
            prev_i = bi;
        }
    }

    var out: Top16 = .{ .v = @splat(-std.math.inf(f32)), .i = @splat(std.math.maxInt(i32)) };
    var prev_v: f32 = std.math.inf(f32);
    var prev_i: i32 = -1;
    for (0..16) |k| {
        var bv: f32 = -std.math.inf(f32);
        var bi: i32 = std.math.maxInt(i32);
        for (0..512) |idx| {
            if (dfBeats(prev_v, prev_i, pv[idx], pi[idx]) and dfBeats(pv[idx], pi[idx], bv, bi)) {
                bv = pv[idx];
                bi = pi[idx];
            }
        }
        out.v[k] = bv;
        out.i[k] = bi;
        prev_v = bv;
        prev_i = bi;
    }
    return out;
}

/// Exact host mirror of `fn_df2_topk16_merge` for one row.
fn hostTopk16Merge(sources: []const Top16) Top16 {
    var out: Top16 = .{ .v = @splat(-std.math.inf(f32)), .i = @splat(std.math.maxInt(i32)) };
    var prev_v: f32 = std.math.inf(f32);
    var prev_i: i32 = -1;
    for (0..16) |k| {
        var bv: f32 = -std.math.inf(f32);
        var bi: i32 = std.math.maxInt(i32);
        for (sources) |src| {
            for (0..16) |c| {
                if (dfBeats(prev_v, prev_i, src.v[c], src.i[c]) and dfBeats(src.v[c], src.i[c], bv, bi)) {
                    bv = src.v[c];
                    bi = src.i[c];
                }
            }
        }
        out.v[k] = bv;
        out.i[k] = bi;
        prev_v = bv;
        prev_i = bi;
    }
    return out;
}

/// Brute-force reference top-16 over a list of `(slice, id_offset)` ranges.
fn refTopk16Ranges(ranges: []const struct { data: []const u16, off: i32 }, mult: f32, softcap: f32) Top16 {
    var out: Top16 = .{ .v = @splat(-std.math.inf(f32)), .i = @splat(std.math.maxInt(i32)) };
    var prev_v: f32 = std.math.inf(f32);
    var prev_i: i32 = -1;
    for (0..16) |k| {
        var bv: f32 = -std.math.inf(f32);
        var bi: i32 = std.math.maxInt(i32);
        for (ranges) |rg| {
            for (rg.data, 0..) |x, idx| {
                const v = dfLogit(x, mult, softcap);
                const id: i32 = rg.off + @as(i32, @intCast(idx));
                if (dfBeats(prev_v, prev_i, v, id) and dfBeats(v, id, bv, bi)) {
                    bv = v;
                    bi = id;
                }
            }
        }
        out.v[k] = bv;
        out.i[k] = bi;
        prev_v = bv;
        prev_i = bi;
    }
    return out;
}

test "WidenTracker hysteresis: narrow, stray, 6-in-32, short prompt, reset" {
    var t: sl.WidenTracker = .{};
    for (0..64) |i| {
        t.observe(@intCast(i * 100));
        t.observe(@intCast(248000 + (i % 320)));
    }
    try std.testing.expect(!t.widened);

    t.observe(150000);
    try std.testing.expect(!t.widened);

    for (0..4) |_| t.observe(150001);
    try std.testing.expect(!t.widened);
    t.observe(150002);
    try std.testing.expect(t.widened);

    t.reset();
    try std.testing.expect(!t.widened);
    try std.testing.expectEqual(@as(u32, 0), t.total);

    t.observeSlice(&.{ 10, 150000, 20, 150001, 30, 150002 });
    try std.testing.expect(!t.widened);
    t.observeSlice(&.{ 40, 150003 });
    try std.testing.expect(t.widened);
}

test "rankShortlistSlice alignment for Qwen4 TP=2" {
    const vp = sl.vocab_qwen4 / 2;
    const s0 = sl.rankShortlistSlice(0, vp).?;
    const s1 = sl.rankShortlistSlice(1, vp).?;
    try std.testing.expectEqual(@as(usize, 0), s0.local_lo);
    try std.testing.expectEqual(@as(usize, sl.head_rows), s0.len);
    try std.testing.expectEqual(@as(usize, 0), s0.global_lo);
    try std.testing.expectEqual(@as(usize, 123840), s1.local_lo);
    try std.testing.expectEqual(@as(usize, sl.tail_rows), s1.len);
    try std.testing.expectEqual(@as(usize, sl.tail_lo), s1.global_lo);
    try std.testing.expectEqual(@as(usize, 0), s0.local_lo % 16);
    try std.testing.expectEqual(@as(usize, 0), s0.len % 16);
    try std.testing.expectEqual(@as(usize, 0), s1.local_lo % 16);
    try std.testing.expectEqual(@as(usize, 0), s1.len % 16);
    try std.testing.expectEqual(@as(usize, sl.total_rows), s0.len + s1.len);
    try std.testing.expect(sl.tpShortlistSupported(sl.vocab_qwen4, 2));
    try std.testing.expect(!sl.tpShortlistSupported(sl.vocab_qwen4, 4));
}

test "topk16_stage1_off and topk16_merge match full-range top-16 across TP=1 and TP=2" {
    const gpa = std.testing.allocator;
    const logits = try gpa.alloc(u16, sl.vocab_qwen4);
    defer gpa.free(logits);

    var prng = std.Random.DefaultPrng.init(0x5eed_11b);
    const rng = prng.random();
    for (logits) |*x| x.* = toBf(rng.float(f32) * 16.0 - 8.0);
    const tie_hi = toBf(12.5);
    logits[17] = tie_hi;
    logits[98303] = tie_hi;
    logits[124160] = tie_hi;
    logits[248000] = tie_hi;
    logits[248319] = tie_hi;
    logits[500] = 0x7fc0;
    logits[248010] = 0x7fc0;

    const mult: f32 = 1.0;
    const softcap: f32 = 30.0;

    const vp = sl.vocab_qwen4 / 2;
    const tp2_r0 = hostTopk16Slice(logits[0..vp], 0, mult, softcap);
    const tp2_r1 = hostTopk16Slice(logits[vp..sl.vocab_qwen4], @intCast(vp), mult, softcap);
    const tp2_merged = hostTopk16Merge(&.{ tp2_r0, tp2_r1 });
    const tp2_ref = hostTopk16Slice(logits, 0, mult, softcap);
    try std.testing.expectEqual(tp2_ref.i, tp2_merged.i);
    for (0..16) |k| try std.testing.expectEqual(@as(u32, @bitCast(tp2_ref.v[k])), @as(u32, @bitCast(tp2_merged.v[k])));

    const sl_head = hostTopk16Slice(logits[0..sl.head_rows], 0, mult, softcap);
    const sl_tail = hostTopk16Slice(logits[sl.tail_lo .. sl.tail_lo + sl.tail_rows], @intCast(sl.tail_lo), mult, softcap);
    const sl_merged = hostTopk16Merge(&.{ sl_head, sl_tail });
    const sl_ref = refTopk16Ranges(&.{
        .{ .data = logits[0..sl.head_rows], .off = 0 },
        .{ .data = logits[sl.tail_lo .. sl.tail_lo + sl.tail_rows], .off = @intCast(sl.tail_lo) },
    }, mult, softcap);
    try std.testing.expectEqual(sl_ref.i, sl_merged.i);
    for (0..16) |k| try std.testing.expectEqual(@as(u32, @bitCast(sl_ref.v[k])), @as(u32, @bitCast(sl_merged.v[k])));
}
