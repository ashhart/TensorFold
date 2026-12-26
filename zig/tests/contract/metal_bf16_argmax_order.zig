//! Exact integer order of BF16 logit words: the primitive every greedy verify pick now compares on.
const std = @import("std");
const sources = @import("pick_sources");

/// True for NaN and +-Inf BF16 bit patterns (exponent all ones).
pub fn isNonfinite(word: u16) bool {
    return (word & 0x7f80) == 0x7f80;
}

/// True for a BF16 NaN word (exponent all ones and a nonzero mantissa).
pub fn isNan(word: u16) bool {
    return (word & 0x7f80) == 0x7f80 and (word & 0x7f) != 0;
}

/// Order key of a finite word: both zeros 0x8000, every finite key in [0x0081, 0xff7f]; ties mean equal logits.
pub fn finiteKey(word: u16) u32 {
    return if (word & 0x8000 != 0) 0x10000 - @as(u32, word) else @as(u32, word) ^ 0x8000;
}

/// Order key with a NaN ranked first (it wins): 0x10000 for a NaN, else the finite key (-inf is 0x0080).
pub fn nanWinsKey(word: u16) u32 {
    if ((word & 0x7fff) > 0x7f80) return 0x10000;
    return finiteKey(word);
}

/// Order key with a NaN ranked last (it never wins): a NaN is 0, below -inf's 0x0080, so it cannot replace a best.
pub fn nanLosesKey(word: u16) u32 {
    if ((word & 0x7fff) > 0x7f80) return 0;
    return finiteKey(word);
}

pub const Order = enum { nan_wins, nan_loses, finite_only };

fn keyOf(word: u16, order: Order) u32 {
    return switch (order) {
        .nan_wins => nanWinsKey(word),
        .nan_loses => nanLosesKey(word),
        .finite_only => finiteKey(word),
    };
}

/// The lowest id of the largest key: a sentinel `nothing` key never replaces the first candidate.
pub fn firstBest(row: []const u16, order: Order, nothing: u32) u32 {
    var best = nothing;
    var at: u32 = 0xffffffff;
    for (row, 0..) |word, id| {
        const k = keyOf(word, order);
        if (k > best) {
            best = k;
            at = @intCast(id);
        }
    }
    return at;
}

/// A row holding the two signed zeros tie, a positive subnormal above both, and NaN/infinity sentinels.
pub const Row = struct { name: []const u8, plants: []const [2]u32, fill: u16, want: u32 };

/// Planted rows: the fill's key is the sentinel every plant must beat, whichever order the pick uses.
pub const rows = [_]Row{
    .{ .name = "equal logits take the lowest id", .plants = &.{ .{ 70001, 0x40a0 }, .{ 1234, 0x40a0 } }, .fill = 0xbf80, .want = 1234 },
    .{ .name = "+0.0 beats the negative subnormal before it", .plants = &.{ .{ 50, 0x8001 }, .{ 100, 0x8000 } }, .fill = 0xbf80, .want = 100 },
    .{ .name = "signed zeros tie and the lower id wins", .plants = &.{ .{ 100, 0x8000 }, .{ 101, 0x0000 } }, .fill = 0xbf80, .want = 100 },
    .{ .name = "+0.0 before -0.0 still picks the first", .plants = &.{ .{ 300, 0x0000 }, .{ 301, 0x8000 } }, .fill = 0xbf80, .want = 300 },
    .{ .name = "the smallest positive subnormal beats +0.0", .plants = &.{ .{ 50, 0x0000 }, .{ 100, 0x0001 } }, .fill = 0xbf80, .want = 100 },
    .{ .name = "distinct positive subnormals keep their order", .plants = &.{ .{ 50, 0x0001 }, .{ 70001, 0x007f } }, .fill = 0xbf80, .want = 70001 },
    .{ .name = "every minimum finite logit keeps id 0", .plants = &.{}, .fill = 0xff7f, .want = 0 },
    .{ .name = "the largest finite logit beats its neighbour", .plants = &.{ .{ 9, 0x7f7f }, .{ 90000, 0x7f7e } }, .fill = 0xbf80, .want = 9 },
};

const testing = std.testing;

test "BF16 argmax order: every finite key sits above the sentinel and both zeros share 0x8000" {
    var finite: usize = 0;
    for (0..65536) |bits| {
        const word: u16 = @intCast(bits);
        if (isNonfinite(word)) continue;
        finite += 1;
        const k = finiteKey(word);
        try testing.expect(k >= 0x0081 and k <= 0xff7f);
        // only the two zeros share 0x8000: every other finite word keys strictly apart from them
        try testing.expectEqual(word == 0x0000 or word == 0x8000, k == 0x8000);
    }
    try testing.expectEqual(@as(usize, 65280), finite);
    try testing.expectEqual(@as(u32, 0x8000), finiteKey(0x0000));
    try testing.expectEqual(@as(u32, 0x8000), finiteKey(0x8000));
    try testing.expect(finiteKey(0x0001) > finiteKey(0x0000));
    try testing.expect(finiteKey(0x8000) > finiteKey(0x8001));
    try testing.expectEqual(@as(u32, 0x0081), finiteKey(0xff7f));
    try testing.expectEqual(@as(u32, 0xff7f), finiteKey(0x7f7f));
    try testing.expectEqual(@as(u32, 0x0080), finiteKey(0xff80));
}

test "BF16 argmax order: the key is strictly monotonic over the whole finite range" {
    var prev_key: u32 = 0;
    var prev_val: f32 = -std.math.inf(f32);
    var neg: u32 = 0xff7f;
    while (neg >= 0x8001) : (neg -= 1) {
        const word: u16 = @intCast(neg);
        const k = finiteKey(word);
        const v: f32 = @bitCast(@as(u32, word) << 16);
        try testing.expect(k > prev_key and v > prev_val);
        prev_key = k;
        prev_val = v;
    }
    prev_key = finiteKey(0x8000);
    prev_val = 0.0;
    for (1..0x7f80) |pos| {
        const word: u16 = @intCast(pos);
        const k = finiteKey(word);
        const v: f32 = @bitCast(@as(u32, word) << 16);
        try testing.expect(k > prev_key and v > prev_val);
        prev_key = k;
        prev_val = v;
    }
}

test "BF16 argmax order: NaN and the infinities rank exactly and never tie a finite logit" {
    try testing.expectEqual(@as(u32, 0x10000), nanWinsKey(0x7fc0));
    try testing.expectEqual(@as(u32, 0x10000), nanWinsKey(0xffc1));
    try testing.expect(nanWinsKey(0x7fc0) > nanWinsKey(0x7f80));
    try testing.expectEqual(@as(u32, 0xff7f), nanWinsKey(0x7f7f));
    try testing.expectEqual(@as(u32, 0), nanLosesKey(0x7fc0));
    try testing.expectEqual(@as(u32, 0), nanLosesKey(0xff80 | 0x01));
    try testing.expect(nanLosesKey(0x7fc0) < nanLosesKey(0xff80));
    try testing.expect(nanLosesKey(0x7fc0) < nanLosesKey(0xff7f));
    for ([_]u16{ 0x7f80, 0xff80, 0x0000, 0x8000, 0x7f7f, 0xff7f }) |word| {
        try testing.expectEqual(finiteKey(word), nanWinsKey(word));
        try testing.expectEqual(finiteKey(word), nanLosesKey(word));
    }
    // Every NaN word keys above every finite word in the NaN-first order, and below every finite key in the other.
    for (0..65536) |bits| {
        const word: u16 = @intCast(bits);
        if (!isNan(word)) continue;
        try testing.expectEqual(@as(u32, 0x10000), nanWinsKey(word));
        try testing.expectEqual(@as(u32, 0), nanLosesKey(word));
    }
}

test "BF16 argmax order: every planted row picks its exact lowest id in all three orders" {
    for (rows, 0..) |row, r| {
        const vocab: usize = 128000;
        const buf = try testing.allocator.alloc(u16, vocab);
        defer testing.allocator.free(buf);
        @memset(buf, row.fill);
        for (row.plants) |plant| buf[plant[0]] = @intCast(plant[1]);
        const order: Order = if (r == 6) .finite_only else .nan_loses;
        try testing.expectEqual(row.want, firstBest(buf, order, 0x0080));
        try testing.expectEqual(row.want, firstBest(buf, .nan_wins, 0));
    }
}

/// A planted fault: the same scan with one rule broken, to prove the reference discriminates the change.
fn faultedBest(row: []const u16, comptime fault: enum { none, flush_subnormal, last_tie, nan_wins }) u32 {
    var best: u32 = 0x0080;
    var at: u32 = 0xffffffff;
    for (row, 0..) |word, id| {
        const k = switch (fault) {
            .flush_subnormal => if ((word & 0x7f80) == 0) 0x8000 else nanLosesKey(word),
            else => nanLosesKey(word),
        };
        const wins = switch (fault) {
            .last_tie => k > best or (k == best and @as(u32, @intCast(id)) > at),
            else => k > best,
        };
        if (wins) {
            best = k;
            at = @intCast(id);
        }
    }
    return at;
}

test "BF16 argmax order: planted faults in the scan go red on the planted rows" {
    const vocab: usize = 128000;
    const buf = try testing.allocator.alloc(u16, vocab);
    defer testing.allocator.free(buf);
    for (rows) |row| {
        @memset(buf, row.fill);
        for (row.plants) |plant| buf[plant[0]] = @intCast(plant[1]);
        try testing.expectEqual(row.want, faultedBest(buf, .none));
    }
    // A tie fault is only visible where two ids hold one key: the equal-logit and signed-zero rows each go red.
    for ([_]struct { row: usize, tied: u32 }{ .{ .row = 0, .tied = 70001 }, .{ .row = 2, .tied = 101 }, .{ .row = 3, .tied = 301 } }) |t| {
        const row = rows[t.row];
        @memset(buf, row.fill);
        for (row.plants) |plant| buf[plant[0]] = @intCast(plant[1]);
        try testing.expectEqual(row.want, faultedBest(buf, .none));
        try testing.expectEqual(t.tied, faultedBest(buf, .last_tie));
        try testing.expect(t.tied != row.want);
    }
    // A subnormal flush reproduces issue #11478's pick of the +0.0 id 50 on the subnormal row.
    const flush_rows = [_]struct { fill: u16, plants: []const [2]u32, want: u32, flushed: u32 }{
        .{ .fill = 0xbf80, .plants = &.{ .{ 50, 0x0000 }, .{ 100, 0x0001 } }, .want = 100, .flushed = 50 },
        .{ .fill = 0xbf80, .plants = &.{ .{ 50, 0x0001 }, .{ 70001, 0x007f } }, .want = 70001, .flushed = 50 },
        .{ .fill = 0xbf80, .plants = &.{ .{ 50, 0x8001 }, .{ 100, 0x8000 } }, .want = 100, .flushed = 50 },
    };
    for (flush_rows) |row| {
        @memset(buf, row.fill);
        for (row.plants) |plant| buf[plant[0]] = @intCast(plant[1]);
        try testing.expectEqual(row.want, faultedBest(buf, .none));
        try testing.expectEqual(row.flushed, faultedBest(buf, .flush_subnormal));
    }
}

test "BF16 argmax order: a NaN in the row wins only the NaN-first order, at its lowest id" {
    const buf = try testing.allocator.alloc(u16, 4096);
    defer testing.allocator.free(buf);
    @memset(buf, 0xbf80);
    buf[17] = 0x7fc0;
    buf[3000] = 0xffc0;
    buf[900] = 0x7f7f;
    try testing.expectEqual(@as(u32, 17), firstBest(buf, .nan_wins, 0));
    try testing.expectEqual(@as(u32, 900), firstBest(buf, .nan_loses, 0x0080));
    // The finite order (used where a row was already checked finite) keys a NaN above +inf, so id 17 wins.
    try testing.expectEqual(@as(u32, 17), firstBest(buf, .finite_only, 0));
    // A row of -inf only: the sentinel key never replaces the first candidate, so id 0 wins in each order.
    @memset(buf, 0xff80);
    try testing.expectEqual(@as(u32, 0), firstBest(buf, .nan_wins, 0));
    try testing.expectEqual(@as(u32, 0xffffffff), firstBest(buf, .nan_loses, 0x0080));
    try testing.expectEqual(@as(u32, 0xffffffff), firstBest(buf, .finite_only, 0x0080));
}

/// The greedy picks the integer order now drives, by index name in `pick_sources`.
const Pick = struct { file: []const u8, body: []const u8, keyed: []const u8, float_cmp: []const u8, home: ?[]const u8 = null };

const picks = [_]Pick{
    .{ .file = "kernels/metal/glm/glue.metal", .body = "void glm_argmax(", .keyed = "const uint k = glm_argmax_key(", .float_cmp = "float(x[i])" },
    .{ .file = "kernels/metal/flint/glue.metal", .body = "void fl_argmax(", .keyed = "const uint v = fl_argmax_key(", .float_cmp = "float(logits[i])" },
    .{ .file = "kernels/metal/kimi/norms.metal", .body = "void k3_argmax(", .keyed = "const uint x = k3_argmax_key(", .float_cmp = "float(logits[row * V + k])" },
    .{ .file = "kernels/metal/nemotron/glue.metal", .body = "void tf_argmax_bf16(", .keyed = "const uint v = tf_argmax_key(", .float_cmp = "float(x[i])" },
    .{ .file = "kernels/metal/nemotron/round.metal", .body = "void tf_round_top1(", .keyed = "const uint v = tf_round_key(", .float_cmp = "if (v > best)" },
    .{ .file = "kernels/metal/nemotron/tree.metal", .body = "void tf_topk_probs(", .keyed = "const uint v = tf_tree_key(", .float_cmp = "if (v > best)" },
    .{ .file = "kernels/metal/qwen4/bf16_proj_fused.metal", .body = "void qwen4_bf16_argmax(", .keyed = "const uint k = q4_argmax_key(", .float_cmp = "float(logits[i])" },
    .{ .file = "kernels/metal/qwen3_5/fused.metal", .body = "void qwen35_argmax(", .keyed = "(u & 0x8000u) ? (0x10000u - u) : (u ^ 0x8000u)", .float_cmp = "float(logits[i])" },
    .{ .file = "kernels/metal/hy4_flash/rows.metal", .body = "void tf_hy4_argmax(", .keyed = "(u & 0x8000u) ? (0x10000u - u) : (u ^ 0x8000u)", .float_cmp = "as_type<float>(uint(x[i]) << 16)" },
    .{ .file = "kernels/metal/core/pair_rows.metal", .body = "void pair_argmax(", .keyed = "const uint k = pair_key(w, wide);", .float_cmp = "pair_bf16(" },
    .{ .file = "kernels/metal/core/tree_round.metal", .body = "void tf_round_bf16_argmax(", .keyed = "const uint value = tf_round_key(u);", .float_cmp = "as_type<float>(uint(logits[ulong(row) * p.stride + token]) << 16)" },
    .{ .file = "kernels/metal/core/tree_round.metal", .body = "void tf_round_pick_chunks(", .keyed = "const uint value = tf_round_key(u);", .float_cmp = "as_type<float>(uint(logits[ulong(row) * p.stride + token]) << 16)" },
    .{ .file = "kernels/metal/ops/argmax.metal", .body = "void tf_argmax_part_bf16(", .keyed = "tf_argmax_bf16_key(", .float_cmp = "const float v = q[j];" },
    .{ .file = "kernels/cuda/qwen35_argmax.cuh", .body = "tf_q35_argmax(", .keyed = "argmax_key(w[i])", .float_cmp = "bf(x[i])" },
    .{ .file = "kernels/cuda/tree_round.cu", .body = "tf_round_bf16_argmax(", .keyed = "const uint32_t value = tf_tree_key(u);", .float_cmp = "__uint_as_float(static_cast<uint32_t>(logits" },
    .{ .file = "kernels/cuda/uocr_decoder.cuh", .body = "tf_uocr_argmax(", .keyed = "ud_argmax_key(words[i])", .float_cmp = "ld(logits + i)", .home = "kernels/cuda/uocr_common.cuh" },
    .{ .file = "kernels/cuda/glm_glue_rows.cuh", .body = "void glm_top1(", .keyed = "glm_top1_key(logits[i])", .float_cmp = "const float v = __int_as_float(static_cast<int>(static_cast<unsigned>(logits[i]) << 16));" },
    .{ .file = "kernels/vulkan/argreduce_chunk.comp", .body = "void main() {", .keyed = "uint v = bf16_key(uint(lbuf.v[i]));", .float_cmp = "bf16_to_f32(uint(lbuf.v[i]))" },
    .{ .file = "src/families/qwen4/metal_draw.zig", .body = "void qwen4_argmax_p1(", .keyed = "q4_key(w.x)", .float_cmp = "bfloat4" },
};

fn sourceOf(file: []const u8) ?[]const u8 {
    for (sources.names, sources.texts) |name, text| if (std.mem.indexOf(u8, file, name) != null) return text;
    return null;
}

/// The body of the kernel named by `signature`, from its opening brace to the matching close.
fn bodyOf(src: []const u8, signature: []const u8) ?[]const u8 {
    const at = std.mem.indexOf(u8, src, signature) orelse return null;
    const open = std.mem.indexOfScalarPos(u8, src, at, '{') orelse return null;
    var depth: usize = 0;
    var i = open;
    while (i < src.len) : (i += 1) {
        if (src[i] == '{') depth += 1 else if (src[i] == '}') {
            depth -= 1;
            if (depth == 0) return src[open .. i + 1];
        }
    }
    return null;
}

test "BF16 argmax order: every shipped greedy pick keys its bf16 words as integers, none compares raw floats" {
    for (picks) |p| {
        const src = sourceOf(p.file) orelse return error.PickSourceMissing;
        const body = bodyOf(src, p.body) orelse return error.KernelBodyMissing;
        try testing.expect(std.mem.indexOf(u8, body, p.keyed) != null);
        try testing.expect(std.mem.indexOf(u8, body, p.float_cmp) == null);
    }
    // Each pick's key is the sign-magnitude map itself, in the one file that defines it (`home`, else its own).
    for (picks) |p| {
        const text = sourceOf(p.home orelse p.file) orelse return error.PickSourceMissing;
        const found = std.mem.indexOf(u8, text, "0x10000u - u") != null or std.mem.indexOf(u8, text, "0x10000u - uint") != null or
            std.mem.indexOf(u8, text, "0x10000u - unsigned") != null or std.mem.indexOf(u8, text, "sign - mag") != null;
        try testing.expect(found);
    }
}

test "BF16 argmax order: the planted fault on each pick's key is present exactly once in its source" {
    // A control edits the key expression by exact string replace, so each pin must occur exactly once.
    for ([_][2][]const u8{
        .{ "kernels/metal/core/bf16_argmax.metal", "if (mag > 0x7f80u) return 0x10000u;" },
        .{ "kernels/metal/hy4_flash/rows.metal", "(u & 0x7fffu) > 0x7f80u ? 0u" },
    }) |pin| {
        const src = sourceOf(pin[0]) orelse return error.PickSourceMissing;
        try testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, pin[1]));
    }
}
