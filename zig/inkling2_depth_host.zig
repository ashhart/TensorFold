//! Main-source pins and operation-order witnesses; no Metal compiler or GPU.
const std = @import("std");
const t = std.testing;
const frozen = @embedFile("tests/contract/baselines/inkling2_depth_prompt_main.metal.txt");
const current = @embedFile("kernels/metal/inkling2/prompt_attention.metal");
const raw = @embedFile("kernels/metal/inkling2/decode_depth.metal");
const scalar = @embedFile("kernels/metal/inkling2/attention.metal");

fn pin(text: []const u8, expected: []const u8) !void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(text, &digest, .{});
    try t.expectEqualStrings(expected, &std.fmt.bytesToHex(digest, .lower));
}

fn kernel(text: []const u8, start: []const u8, end: []const u8) []const u8 {
    const first = std.mem.indexOf(u8, text, start).?;
    return text[first..std.mem.indexOfPos(u8, text, first, end).?];
}

test "depth source: main's shader and fragment helpers remain frozen under the sliding-window prompt edits" {
    try pin(frozen, "48888dc59bdcfabbb1610c6228ab00535e0d2ed13ffbe6a0107e6f93fc1002b5");
    try pin(scalar, "0969f2367a5955f0215ee82017fe536b85d5b9a5f763942383a4f90d1cda6f60");
    try pin(@embedFile("kernels/metal/nax.h"), "e74f7baedfe3532e5b8d2004cffe69a596b9e6cf4a82b262eabe2356c97b97ca");
    // The sliding-window prompt path is the only change since main: undoing its 7 edits leaves main's bytes.
    const window_edits = [_][2][]const u8{
        .{
            \\struct InkPromptArgs { uint heads, kv_heads, ring, chunk, c0, chunks; float scale; uint window; };
            ++ "\n",
            \\struct InkPromptArgs { uint heads, kv_heads, ring, chunk, c0, chunks; float scale; };
            ++ "\n",
        },
        .{
            \\  return (size_t(s.row0) + pair / group) * heads + kvh * group + pair % group;
            \\}
            \\
            \\inline uint ink_prompt_first(constant InkPromptArgs& a, uint pos) {
            \\  return a.window ? (pos + 1 > a.window ? pos + 1 - a.window : 0u) / a.chunk : a.c0;
            ++ "\n",
            \\  return (size_t(s.row0) + pair / group) * heads + kvh * group + pair % group;
            ++ "\n",
        },
        .{
            \\  if (b_lo > tile_hi) return;
            \\  const uint first_pos = uint(s.p0) + m0 / group;
            \\  if (a.window && first_pos + 1 > a.window && b_lo + a.chunk <= first_pos + 1 - a.window) return;
            ++ "\n",
            \\  if (b_lo > tile_hi) return;
            ++ "\n",
        },
        .{
            \\    const uint row = min(m + uint(home.y) + 8 * h, total - 1), pos = uint(s.p0) + row / group, first = ink_prompt_first(a, pos);
            \\    stored[h] = m + uint(home.y) + 8 * h < total && b_lo <= pos && c >= first;
            \\    slot[h] = (ink_prompt_rh(s, a.heads, group, kvh, row) * a.chunks + c - (stored[h] ? first : c)) * D + uint(home.x);
            ++ "\n",
            \\    const uint row = min(m + uint(home.y) + 8 * h, total - 1), pos = uint(s.p0) + row / group;
            \\    stored[h] = m + uint(home.y) + 8 * h < total && b_lo <= pos;
            \\    slot[h] = (ink_prompt_rh(s, a.heads, group, kvh, row) * a.chunks + c - a.c0) * D + uint(home.x);
            ++ "\n",
        },
        .{
            \\      if (a.window == 0u && kt + KEYS - 1 + EXTENT <= far_pos) {
            ++ "\n",
            \\      if (kt + KEYS - 1 + EXTENT <= far_pos) {
            ++ "\n",
        },
        .{
            \\          const bool live = row_live && kp <= pos && kp >= sub_lo && kp <= sub_hi && (a.window == 0u || kp + a.window > pos);
            ++ "\n",
            \\          const bool live = row_live && kp <= pos && kp >= sub_lo && kp <= sub_hi;
            ++ "\n",
        },
        .{
            \\    const uint first = ink_prompt_first(a, uint(s.p0) + row / group);
            \\    if (c < first) continue;
            \\    part_ml[prow * a.chunks + c - first] = float2(upper[h], whole[h]);
            ++ "\n",
            \\    part_ml[prow * a.chunks + c - a.c0] = float2(upper[h], whole[h]);
            ++ "\n",
        },
    };
    var reverted: []u8 = try t.allocator.dupe(u8, current);
    defer t.allocator.free(reverted);
    for (window_edits) |edit| {
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, reverted, edit[0]));
        const next = try std.mem.replaceOwned(u8, t.allocator, reverted, edit[0], edit[1]);
        t.allocator.free(reverted);
        reverted = next;
    }
    try t.expectEqualStrings(frozen, reverted);
    try t.expect(std.mem.indexOf(u8, raw, "#pragma METAL fp contract(off)") != null);
}

test "depth source: reverse only raw-state transport and recover every main arithmetic byte" {
    const want = kernel(frozen, "// 128 (row, head) pairs", "struct InkPromptTreeArgs");
    const producer = kernel(raw, "// One original 1,024-key state;", "struct InkDepthFoldArgs");
    const edits = [_][2][]const u8{
        .{
            \\// One original 1,024-key state; all three heads keep their original fragment rows and share KV staging.
            ++ "\n",
            \\// 128 (row, head) pairs and one key head/chunk a 256-thread group; each simdgroup owns 16 pairs.
            ++ "\n",
        },
        .{ "kernel void tf_ink2_attn_depth_raw(", "kernel void tf_ink2_attn_prompt(" },
        .{
            \\  tfp::frag<float> acc[8];
            \\  for (uint d = 0; d < 8; ++d) acc[d] = tfp::frag<float>(0);
            ++ "\n",
            \\  tfp::frag<float> acc[8], out[8];
            \\  for (uint d = 0; d < 8; ++d) { acc[d] = tfp::frag<float>(0); out[d] = tfp::frag<float>(0); }
            ++ "\n",
        },
        .{
            \\  float top[2] = {-INFINITY, -INFINITY}, mass[2] = {0.0f, 0.0f};
            ++ "\n",
            \\  float top[2] = {-INFINITY, -INFINITY}, mass[2] = {0.0f, 0.0f};
            \\  float upper[2] = {-INFINITY, -INFINITY}, whole[2] = {0.0f, 0.0f};
            ++ "\n",
        },
        .{
            \\    // The ordered fold runs after every raw 1,024-key state is stored.
            ++ "\n",
            \\    const bool fold_now = (kt - b_lo) % 1024 == 960 || kt + KEYS > k_hi;
            \\    if (fold_now && m < total) for (uint h = 0; h < 2; ++h) {
            \\      if (top[h] == -INFINITY) continue;
            \\      float x, y;
            \\      ink_fold(upper[h], whole[h], top[h], mass[h], x, y);
            \\      for (uint d = 0; d < 8; ++d) for (uint e = 4 * h; e < 4 * h + 4; ++e) out[d][e] = out[d][e] * x + acc[d][e] * y;
            \\    }
            ++ "\n",
        },
        .{
            \\    part_o[(prow * a.chunks + c - a.c0) * D + 16 * d + col] = acc[d][e];
            ++ "\n",
            \\    part_o[(prow * a.chunks + c - a.c0) * D + 16 * d + col] = out[d][e];
            ++ "\n",
        },
        .{
            \\    part_ml[prow * a.chunks + c - a.c0] = float2(top[h], mass[h]);
            ++ "\n",
            \\    part_ml[prow * a.chunks + c - a.c0] = float2(upper[h], whole[h]);
            ++ "\n",
        },
        // #4645: on M5 the prompt kernel reads tiles from the cache; transport only, under #ifdef TF_SIMD_FRAGS / #else
        .{
            \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint t [[thread_index_in_threadgroup]]) {
            \\  threadgroup bfloat ks[KEYS * D], vs[KEYS * D];
            ++ "\n",
            \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint t [[thread_index_in_threadgroup]]) {
            \\#ifdef TF_SIMD_FRAGS
            \\  threadgroup bfloat ks[KEYS * D], vs[KEYS * D];
            ++ "\n",
        },
        .{
            \\  threadgroup bfloat ks[KEYS * D], vs[KEYS * D];
            \\  const InkPromptSeg s = segs[0];
            ++ "\n",
            \\  threadgroup bfloat ks[KEYS * D], vs[KEYS * D];
            \\#endif
            \\  const InkPromptSeg s = segs[0];
            ++ "\n",
        },
        .{
            \\    const uint tile_end = min(kt + KEYS, k_hi + 1);
            \\    for (uint e = t; e < KEYS * D; e += 256) {
            ++ "\n",
            \\    const uint tile_end = min(kt + KEYS, k_hi + 1);
            \\#ifdef TF_SIMD_FRAGS
            \\    for (uint e = t; e < KEYS * D; e += 256) {
            ++ "\n",
        },
        .{
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    if ((kt - b_lo) % 1024 == 0) {
            ++ "\n",
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\#else
            \\    // Tiles start at multiples of 64 and rings are multiples of 64 rows (attention_plan.attend), so none wraps.
            \\    const device bfloat* tile_k = kc + hb + size_t(kt % a.ring) * D;
            \\    const device bfloat* tile_v = vc + hb + size_t(kt % a.ring) * D;
            \\    const int keys = int(tile_end - kt);
            \\#endif
            \\    if ((kt - b_lo) % 1024 == 0) {
            ++ "\n",
        },
        .{
            \\        tfp::frag_get_rows(qa, qb0, qb1, 16 * d, home, row_a < total, row_b < total);
            \\        tfp::frag_get_t(kb0, ks, D, 0, 16 * d, home);
            ++ "\n",
            \\        tfp::frag_get_rows(qa, qb0, qb1, 16 * d, home, row_a < total, row_b < total);
            \\#ifdef TF_SIMD_FRAGS
            \\        tfp::frag_get_t(kb0, ks, D, 0, 16 * d, home);
            ++ "\n",
        },
        .{
            \\        tfp::frag_get_t(kb3, ks, D, 48, 16 * d, home);
            \\        tfp::mma_16x32<false, true>(score[0], score[1], qa, kb0, kb1);
            ++ "\n",
            \\        tfp::frag_get_t(kb3, ks, D, 48, 16 * d, home);
            \\#else
            \\        ink_tile_get(kb0, tile_k, 0, 16 * d, home, keys);
            \\        ink_tile_get(kb1, tile_k, 16, 16 * d, home, keys);
            \\        ink_tile_get(kb2, tile_k, 32, 16 * d, home, keys);
            \\        ink_tile_get(kb3, tile_k, 48, 16 * d, home, keys);
            \\#endif
            \\        tfp::mma_16x32<false, true>(score[0], score[1], qa, kb0, kb1);
            ++ "\n",
        },
        .{
            \\        tfp::frag<bfloat> v0, v1;
            \\        tfp::frag_get(v0, vs, D, 16 * f, 16 * d, home);
            ++ "\n",
            \\        tfp::frag<bfloat> v0, v1;
            \\#ifdef TF_SIMD_FRAGS
            \\        tfp::frag_get(v0, vs, D, 16 * f, 16 * d, home);
            ++ "\n",
        },
        .{
            \\        tfp::frag_get(v1, vs, D, 16 * f, 16 * d + 16, home);
            \\        tfp::mma_16x32<false, false>(acc[d], acc[d + 1], p[f], v0, v1);
            ++ "\n",
            \\        tfp::frag_get(v1, vs, D, 16 * f, 16 * d + 16, home);
            \\#else
            \\        ink_tile_get(v0, tile_v, 16 * f, 16 * d, home, keys);
            \\        ink_tile_get(v1, tile_v, 16 * f, 16 * d + 16, home, keys);
            \\#endif
            \\        tfp::mma_16x32<false, false>(acc[d], acc[d + 1], p[f], v0, v1);
            ++ "\n",
        },
        .{
            \\    }
            \\    threadgroup_barrier(mem_flags::mem_threadgroup); // no simdgroup reads ks/vs when the next tile overwrites them
            ++ "\n",
            \\    }
            \\#ifdef TF_SIMD_FRAGS
            \\    threadgroup_barrier(mem_flags::mem_threadgroup); // no simdgroup reads ks/vs when the next tile overwrites them
            ++ "\n",
        },
        .{
            \\    threadgroup_barrier(mem_flags::mem_threadgroup); // no simdgroup reads ks/vs when the next tile overwrites them
            \\  }
            ++ "\n",
            \\    threadgroup_barrier(mem_flags::mem_threadgroup); // no simdgroup reads ks/vs when the next tile overwrites them
            \\#endif
            \\  }
            ++ "\n",
        },
        // #4666: four-value query loads, the fold kept in part_o, and a far tile skipping its bias and key tests
        .{
            \\  const size_t hb = s.off + size_t(kvh) * a.ring * D;
            \\  tfp::frag<float> acc[8], out[8];
            \\  for (uint d = 0; d < 8; ++d) { acc[d] = tfp::frag<float>(0); out[d] = tfp::frag<float>(0); }
            \\  float top[2] = {-INFINITY, -INFINITY}, mass[2] = {0.0f, 0.0f};
            ++ "\n",
            \\  const size_t hb = s.off + size_t(kvh) * a.ring * D;
            \\  tfp::frag<float> acc[8];
            \\  for (uint d = 0; d < 8; ++d) acc[d] = tfp::frag<float>(0);
            \\  // Where each of the lane's two rows keeps this chunk's folded sums, and whether it has a slot in this chunk at all.
            \\  size_t slot[2];
            \\  bool stored[2];
            \\  for (uint h = 0; h < 2; ++h) {
            \\    const uint row = min(m + uint(home.y) + 8 * h, total - 1), pos = uint(s.p0) + row / group;
            \\    stored[h] = m + uint(home.y) + 8 * h < total && b_lo <= pos;
            \\    slot[h] = (ink_prompt_rh(s, a.heads, group, kvh, row) * a.chunks + c - a.c0) * D + uint(home.x);
            \\  }
            \\  // The earlier of the lane's two rows: a tile wholly EXTENT or more before it is live and unbiased for both.
            \\  const uint far_pos = uint(s.p0) + min(row_a, total - 1) / group;
            \\  float top[2] = {-INFINITY, -INFINITY}, mass[2] = {0.0f, 0.0f};
            ++ "\n",
        },
        .{
            \\        tfp::frag<bfloat> qa, kb0, kb1, kb2, kb3;
            \\        tfp::frag_get_rows(qa, qb0, qb1, 16 * d, home, row_a < total, row_b < total);
            ++ "\n",
            \\        tfp::frag<bfloat> qa, kb0, kb1, kb2, kb3;
            \\#ifdef TF_SIMD_FRAGS
            \\        tfp::frag_get_rows(qa, qb0, qb1, 16 * d, home, row_a < total, row_b < total);
            ++ "\n",
        },
        .{
            \\        tfp::frag_get_rows(qa, qb0, qb1, 16 * d, home, row_a < total, row_b < total);
            \\#ifdef TF_SIMD_FRAGS
            \\        tfp::frag_get_t(kb0, ks, D, 0, 16 * d, home);
            ++ "\n",
            \\        tfp::frag_get_rows(qa, qb0, qb1, 16 * d, home, row_a < total, row_b < total);
            \\        tfp::frag_get_t(kb0, ks, D, 0, 16 * d, home);
            ++ "\n",
        },
        .{
            \\#else
            \\        ink_tile_get(kb0, tile_k, 0, 16 * d, home, keys);
            ++ "\n",
            \\#else
            \\        ink_rows_get(qa, qb0, qb1, 16 * d + home.x, row_a < total, row_b < total);
            \\        ink_tile_get(kb0, tile_k, 0, 16 * d, home, keys);
            ++ "\n",
        },
        .{
            \\      const uint sub_lo = b_lo + ((kt - b_lo) / 1024) * 1024, sub_hi = sub_lo + 1023;
            \\      for (uint h = 0; h < 2; ++h) {
            \\        const uint row = m + uint(home.y) + 8 * h;
            ++ "\n",
            \\      const uint sub_lo = b_lo + ((kt - b_lo) / 1024) * 1024, sub_hi = sub_lo + 1023;
            \\      // A 64-key tile lies inside one 1,024-key fold; one ending EXTENT or more before both rows is live and unbiased.
            \\      if (kt + KEYS - 1 + EXTENT <= far_pos) {
            \\        for (uint f = 0; f < 4; ++f) for (uint e = 0; e < 8; ++e)
            \\          score[f][e] = (e >> 2 ? row_b : row_a) < total ? (score[f][e] * a.scale + 0.0f) * LOG2E : -INFINITY;
            \\      } else for (uint h = 0; h < 2; ++h) {
            \\        const uint row = m + uint(home.y) + 8 * h;
            ++ "\n",
        },
        .{
            \\    const bool fold_now = (kt - b_lo) % 1024 == 960 || kt + KEYS > k_hi;
            \\    if (fold_now && m < total) for (uint h = 0; h < 2; ++h) {
            ++ "\n",
            \\    const bool fold_now = (kt - b_lo) % 1024 == 960 || kt + KEYS > k_hi;
            \\    // The chunk's first fold stores, a later one folds into what is stored; a row with no key yet stores zeros.
            \\    const bool opening = kt - b_lo < 1024;
            \\    if (fold_now && m < total) for (uint h = 0; h < 2; ++h) {
            ++ "\n",
        },
        .{
            \\    if (fold_now && m < total) for (uint h = 0; h < 2; ++h) {
            \\      if (top[h] == -INFINITY) continue;
            \\      float x, y;
            \\      ink_fold(upper[h], whole[h], top[h], mass[h], x, y);
            \\      for (uint d = 0; d < 8; ++d) for (uint e = 4 * h; e < 4 * h + 4; ++e) out[d][e] = out[d][e] * x + acc[d][e] * y;
            \\    }
            ++ "\n",
            \\    if (fold_now && m < total) for (uint h = 0; h < 2; ++h) {
            \\      const bool some = top[h] != -INFINITY;
            \\      if (!some && !opening) continue;
            \\      float x = 0.0f, y = 0.0f;
            \\      if (some) ink_fold(upper[h], whole[h], top[h], mass[h], x, y);
            \\      if (!stored[h]) continue;
            \\      for (uint d = 0; d < 8; ++d) for (uint e = 4 * h; e < 4 * h + 4; ++e) {
            \\        device float* o = part_o + slot[h] + 16 * d + TF_COL(e);
            \\        const float before = opening ? 0.0f : *o;
            \\        *o = some ? before * x + acc[d][e] * y : before;
            \\      }
            \\    }
            ++ "\n",
        },
        .{
            \\  if (m >= total) return;
            \\  for (uint d = 0; d < 8; ++d) for (uint e = 0; e < 8; ++e) {
            \\    const uint row = m + uint(home.y) + (e >> 2) * 8, col = uint(home.x) + TF_COL(e);
            \\    if (row >= total) continue;
            \\    const uint pos = uint(s.p0) + row / group;
            \\    if (b_lo > pos) continue;
            \\    const size_t prow = ink_prompt_rh(s, a.heads, group, kvh, row);
            \\    part_o[(prow * a.chunks + c - a.c0) * D + 16 * d + col] = out[d][e];
            \\  }
            \\  if (home.x == 0) for (uint h = 0; h < 2; ++h) {
            ++ "\n",
            \\  if (m >= total) return;
            \\  if (home.x == 0) for (uint h = 0; h < 2; ++h) {
            ++ "\n",
        },
    };
    var out = try t.allocator.dupe(u8, producer);
    defer t.allocator.free(out);
    for (edits) |edit| {
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, out, edit[0]));
        const next = try std.mem.replaceOwned(u8, t.allocator, out, edit[0], edit[1]);
        t.allocator.free(out);
        out = next;
    }
    try t.expectEqualStrings(want, out);
    const tail_start = "    const float mn = max(mm, cm), x = precise::exp2(mm - mn), y = precise::exp2(cm - mn);";
    try t.expect(std.mem.indexOf(u8, scalar, tail_start) != null);
    try t.expect(std.mem.indexOf(u8, raw, "ink_fold(mm, ll, ml.x, ml.y, x, y);") != null);
    try t.expect(std.mem.indexOf(u8, raw, "if (ml.x == -INFINITY) continue;") != null);
    try t.expect(std.mem.indexOf(u8, raw, "threadgroup_barrier(mem_flags::mem_device);") != null);
    const fold_call = std.mem.indexOf(u8, raw, "ink_fold(mm, ll, ml.x, ml.y, x, y);").?;
    const fence = std.mem.indexOf(u8, raw, "threadgroup_barrier(mem_flags::mem_device);").?;
    const store = std.mem.indexOf(u8, raw, "part_o[dst * D + d] = o;").?;
    try t.expect(fold_call < fence and fence < store);
    for ([_][]const u8{ "for (uint c = 0; c <= pos / a.chunk; ++c)", "for (uint u = 0; u <= last; ++u)", "float mm = -INFINITY, ll = 0.0f, o = 0.0f;", "o = o * x + part_o[at * D + d] * y;", "part_ml[dst] = float2(mm, ll);" }) |op| try t.expectEqual(@as(usize, 1), std.mem.count(u8, raw, op));
}

const State = struct { m: f32 = 0, l: f32 = 1, o: f32 };
fn fold(states: []const State, skip_empty: bool) State {
    @setFloatMode(.strict);
    var result = State{ .m = -std.math.inf(f32), .l = 0, .o = 0 };
    for (states) |s| {
        if (skip_empty and s.m == -std.math.inf(f32)) continue;
        const mn = @max(result.m, s.m);
        const x = @exp2(result.m - mn);
        const y = @exp2(s.m - mn);
        result.l = result.l * x + s.l * y;
        result.m = mn;
        result.o = result.o * x + s.o * y;
    }
    return result;
}

test "depth fold witnesses reject a flat fold, reversed raw order and a missing empty-state skip" {
    var states: [32]State = @splat(.{ .o = 0 });
    states[15].o = 16777216;
    states[16].o = 1;
    states[17].o = -16777216;
    const chunks = [_]State{ fold(states[0..16], true), fold(states[16..32], true) };
    try t.expectEqual(@as(f32, 1), fold(&chunks, false).o);
    try t.expectEqual(@as(f32, 0), fold(&states, true).o);
    const order = [_]State{ .{ .o = 16777216 }, .{ .o = 1 }, .{ .o = -16777216 } };
    const reverse = [_]State{ order[2], order[1], order[0] };
    try t.expectEqual(@as(f32, 0), fold(&order, true).o);
    try t.expectEqual(@as(f32, 1), fold(&reverse, true).o);
    const empty = [_]State{ .{ .m = -std.math.inf(f32), .l = std.math.nan(f32), .o = std.math.nan(f32) }, .{ .o = 3 } };
    try t.expectEqual(@as(f32, 3), fold(&empty, true).o);
    try t.expect(std.math.isNan(fold(&empty, false).o));
}

test {
    _ = @import("src/families/inkling2/metal/decode_depth.zig");
}
