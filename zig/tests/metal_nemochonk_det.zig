//! NemoChonk Metal determinism: ordered replay/log rows, index-ordered DSA top-k, every GDP head, every tile.
const std = @import("std");

/// One repo file's bytes; the tests read sources at most a few tens of KiB, so the page allocator suffices.
const root = "zig/";

fn read(name: []const u8) []const u8 {
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, name, std.heap.page_allocator, .limited(1 << 20)) catch
        std.debug.panic("read {s}", .{name});
}

fn at(text: []const u8, needle: []const u8) usize {
    return std.mem.indexOf(u8, text, needle) orelse std.debug.panic("missing: {s}", .{needle});
}

fn overlaps(text: []const u8, needle: []const u8) bool {
    return std.mem.indexOf(u8, text, needle) != null;
}

fn count(text: []const u8, needle: []const u8) usize {
    var n: usize = 0;
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, text, i, needle)) |p| : (i = p + needle.len) n += 1;
    return n;
}

/// One kernel's source: its signature to the next kernel's signature (a `//`-commented [[kernel line is no end).
fn body(text: []const u8, name: []const u8) []const u8 {
    const start = at(text, name);
    var next = start + at(text[start..], "{\n");
    while (std.mem.indexOfPos(u8, text, next, "\n[[kernel")) |p| {
        if (p == 0 or text[p - 1] != '/') return text[start..p];
        next = p + 1;
    }
    return text[start..];
}

/// One top-level function's source, from its `pub fn name(` to the first `\n}\n`.
fn function(text: []const u8, name: []const u8) []const u8 {
    const start = at(text, name);
    return text[start .. start + at(text[start..], "\n}\n") + 3];
}

const device_barrier = "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);";

test "nemochonk metal determinism: the decode replay reads finish before the log writes of the same rows" {
    // Pin the kernel bodies at their own names: "void nc_gdp_dec(" is also a prefix of dec4/dec8's names.
    const dec = body(read(root ++ "kernels/metal/nemochonk/gdp_dec.metal"), "void nc_gdp_dec(");
    // The replay reads lg/lk/lu; the !commit flush and the main loop write those rows of the same slot.
    const barrier = at(dec, device_barrier);
    const replay = at(dec, "if (seg.kept > 0u) {");
    try std.testing.expect(replay < barrier);
    try std.testing.expect(replay < at(dec[replay..], "const float ge = lg_slot[r * H_NUM + h];") + replay);
    try std.testing.expect(replay < at(dec[replay..], "lk_slot + ((r * H_NUM + h) * NH + m) * DK") + replay);
    try std.testing.expect(replay < at(dec[replay..], "lu_slot + ((r * H_NUM + h) * NH + m) * DV") + replay);
    try std.testing.expect(barrier < at(dec, "lg_slot[r * H_NUM + h] = ge;"));
    try std.testing.expect(barrier < at(dec, "lk_slot + ((r * H_NUM + h) * NH + m) * DK + 4u * lane) = km;"));
    try std.testing.expect(barrier < at(dec, "up[j] = delta;"));
    try std.testing.expect(barrier < at(dec, "lxr[ch_lc[c]] = bfloat(x);"));
    try std.testing.expect(barrier < at(dec, "conv_head[0u * HEAD_CH + ch_lc[c]] = bfloat(win[c][0]);"));
    // The other decode entries never read a log row another threadgroup writes.
    for ([_][]const u8{ "void nc_gdp_dec4_commit(", "void nc_gdp_dec_fast(" }) |name| {
        const k = body(read(root ++ "kernels/metal/nemochonk/gdp_dec.metal"), name);
        try std.testing.expect(!overlaps(k, "lg_slot") and !overlaps(k, "lk_slot"));
        try std.testing.expect(overlaps(k, "threadgroup_barrier(mem_flags::mem_threadgroup);"));
    }
    // In the fast path only the q/k owner writes conv_head; its V replay branch must never reach it.
    const fast = body(read(root ++ "kernels/metal/nemochonk/gdp_dec.metal"), "void nc_gdp_dec_fast(");
    const v_replay = at(fast, "} else if (is_v) {\n      const uint vo = base_lc - (DK + NH * DK);");
    try std.testing.expect(!overlaps(fast[v_replay .. v_replay + at(fast[v_replay..], "} else if (sg == 6u && lane < nr) {")], "conv_head"));
    // The only conv_head write of the fast path keeps its q/k-only condition.
    try std.testing.expectEqual(@as(usize, 1), count(fast, "  if (is_qk || is_v) {\n    *reinterpret_cast<device uint2*>(conv_head"));
}

test "nemochonk metal determinism: gdp_state keeps all four V tiles of a head in one threadgroup" {
    const gdp_round_src = read(root ++ "kernels/metal/nemochonk/gdp_round.metal");
    const state = body(gdp_round_src, "void nc_gdp_state(");
    try std.testing.expect(overlaps(gdp_round_src, "max_total_threads_per_threadgroup(512)]] void nc_gdp_state("));
    try std.testing.expectEqual(@as(usize, 1), count(state, "const uint h = tg.x;"));
    try std.testing.expect(!overlaps(state, "tg.x >> 2"));
    // Sixteen simdgroups (512 threads): sg >> 2 picks the V tile (0..3), sg & 3 the four-row quad, all DV = 64 rows.
    try std.testing.expect(overlaps(state, "const uint tile = sg >> 2;"));
    try std.testing.expect(overlaps(state, "const uint quad = sg & 3u;"));
    // Replay reads of lg/lk/lu all precede the barrier; every main-loop log write follows it.
    const barrier = at(state, device_barrier);
    try std.testing.expect(at(state, "const float ge = lg_slot[r * H_NUM + h];") < barrier);
    try std.testing.expect(at(state, "lk_slot + ((r * H_NUM + h) * NH + m) * DK") < barrier);
    try std.testing.expect(at(state, "lu_slot + ((r * H_NUM + h) * NH + m) * DV") < barrier);
    try std.testing.expect(barrier < at(state, "lg_slot[r * H_NUM + h] = ge;"));
    try std.testing.expect(barrier < at(state, "lk_slot + ((r * H_NUM + h) * NH + m) * DK + 4u * lane) = km;"));
    try std.testing.expect(barrier < at(state, "up[j] = delta;"));
    // One threadgroup owns the head's lk rows (v_base is always 0 for lk) and writes each lu row from one quad.
    try std.testing.expect(overlaps(state, "if (!commit && tile == 0u && quad == 0u) {"));
    try std.testing.expect(overlaps(state, "for (uint j = 0; j < 4; ++j) st[j] = fma(float4(up[j]), km, st[j]);"));
}

test "nemochonk metal determinism: every gdp_state launch matches the 512-thread single-threadgroup kernel" {
    const dir = "zig/src/families/nemochonk/layer";
    const prefill_path = "zig/src/families/nemochonk/kernels_prefill.zig";
    const sites = [_]struct { path: []const u8, line: []const u8 }{
        .{ .path = dir ++ ".zig", .line = "e.dispatchGroups(mtl.Size.of(a.h_num, sc.nseg, 1), mtl.Size.of(512, 1, 1));" },
        .{ .path = dir ++ "_concurrent.zig", .line = "e.dispatchGroups(mtl.Size.of(ga.h_num, sc.nseg, 1), mtl.Size.of(512, 1, 1));" },
        .{ .path = prefill_path, .line = "e.dispatchGroups(mtl.Size.of(a.h_num, nseg, 1), mtl.Size.of(512, 1, 1));" },
    };
    for (sites) |site| {
        const src = read(site.path);
        try std.testing.expectEqual(@as(usize, 1), count(src, site.line));
        try std.testing.expect(!overlaps(src, "h_num * 4, sc.nseg"));
        try std.testing.expect(!overlaps(src, "mtl.Size.of(ga.h_num * 4, sc.nseg"));
    }
    // No launch of nc_gdp_state anywhere still carries the four-threadgroup or the old 32-/128-thread grid.
    const round = function(read(prefill_path), "pub fn gdpRound(");
    try std.testing.expect(!overlaps(round, "64, nseg), mtl.Size.of(32, 1, 1)"));
    try std.testing.expect(!overlaps(round, "mtl.Size.of(128, 1, 1)"));
    for ([_][]const u8{ dir ++ ".zig", dir ++ "_concurrent.zig" }) |path| {
        try std.testing.expect(!overlaps(read(path), "sc.nseg, 1), mtl.Size.of(128, 1, 1)"));
    }
}

test "nemochonk metal determinism: the fast DSA top-k is emitted in index order, never by atomics" {
    const dsa = read(root ++ "kernels/metal/nemochonk/dsa.metal");
    const topk = body(dsa, "void nc_dsa_ix_topk(");
    try std.testing.expect(!overlaps(topk, "out_cnt"));
    try std.testing.expect(!overlaps(topk, "eq_cnt"));
    // The radix histogram keeps its per-bin atomics; the emission that orders the output takes none.
    try std.testing.expectEqual(@as(usize, 1), count(topk, "threadgroup atomic_uint hist[2048];"));
    try std.testing.expect(at(topk, "// Index-ordered emission") > at(topk, "matched_mask = 0xFFFFFFFFu;"));
    // Per-warp counts over ascending, coalesced 128-key tiles feed the threadgroup prefix.
    try std.testing.expect(overlaps(topk, "threadgroup uint sg_g[8];"));
    try std.testing.expect(overlaps(topk, "threadgroup uint sg_e[8];"));
    try std.testing.expect(overlaps(topk, "const uint ntile = (c_end + 127u) >> 7;"));
    try std.testing.expect(overlaps(topk, "const uint t_lo = (sg * ntile) >> 3, t_hi = ((sg + 1u) * ntile) >> 3;"));
    try std.testing.expect(overlaps(topk, "const uint ex = simd_prefix_exclusive_sum(pc);"));
    // Boundary ties keep the first `target` keys by index, so replays pick the same ids.
    try std.testing.expect(overlaps(topk, "const uint pos = gl + ((el < target) ? el : target);"));
    try std.testing.expect(overlaps(topk, "if (rank < target && gl + rank < a.topk) dst[gl + rank] = j0 + k;"));
    // The kept set is still every key above the threshold plus the first `target` ties.
    try std.testing.expect(overlaps(topk, "if ((gm >> k) & 1u) {"));
    try std.testing.expect(overlaps(topk, "} else if ((em >> k) & 1u) {"));
    // Below the threshold the dense arange path is untouched and needs no ordering.
    try std.testing.expect(overlaps(topk, "if (c_end <= a.topk) {"));
    try std.testing.expect(overlaps(topk, "for (uint j = t; j < c_end; j += 256u) dst[j] = j;"));
    // A zero target owns no bin: the row must leave before the radix selection, from an uninitialized extent.
    try std.testing.expect(at(topk, "if (a.topk == 0u) return;") < at(topk, "if (c_end <= a.topk) {"));
    try std.testing.expect(at(topk, "if (a.topk == 0u) return;") < at(topk, "// Pass 1: top 11 bits"));
}

test "nemochonk metal determinism: the GDP decode helpers dispatch every head, not a hardcoded 24" {
    const round = function(read(root ++ "src/families/nemochonk/kernels_prefill.zig"), "pub fn gdpRound(");
    const chunk = function(read(root ++ "src/families/nemochonk/kernels_prefill.zig"), "pub fn gdpChunkNax(");
    try std.testing.expect(!overlaps(round, "mtl.Size.of(24,"));
    try std.testing.expect(!overlaps(chunk, "mtl.Size.of(24,"));
    try std.testing.expectEqual(@as(usize, 3), count(round, "mtl.Size.of(a.h_num,"));
    try std.testing.expectEqual(@as(usize, 3), count(chunk, "mtl.Size.of(ca.h_num,"));
    try std.testing.expectEqual(@as(usize, 1), count(chunk, "mtl.Size.of(2, ca.h_num,"));
}

test "nemochonk metal determinism: the committed decode kernels keep their full per-head tiling" {
    // dec8_wv: eight 128-thread threadgroups per head, two V dims per simdgroup (tile * 8 + sg * 2).
    const dec8_src = read(root ++ "kernels/metal/nemochonk/gdp_dec8.metal");
    const dec8 = body(dec8_src, "void nc_gdp_dec8_wv(");
    try std.testing.expect(overlaps(dec8, "const uint h = tg >> 3;"));
    try std.testing.expect(overlaps(dec8, "const uint tile = tg & 7u;"));
    try std.testing.expect(overlaps(dec8, "const uint j_base = tile * 8u + sg * 2u;"));
    try std.testing.expect(overlaps(dec8, "const uint v_off_h = v_m * DV + tile * 8u + v_d;"));
    // Every tile publishes its own head_ss slot and its own wave-pack lane.
    try std.testing.expect(overlaps(dec8, "head_ss[(ulong(row) * H_NUM + h) * 8ul + tile] = dot(u0v, u0v) + dot(u1v, u1v);"));
    try std.testing.expect(overlaps(dec8, "const ulong dst = (ulong(wv_id * seg.rows + row) * 32ul + ln_id) * 2ul;"));
    // onorm_2d: tid owns lane tid>>3, offset tid&7 and sums all eight tiles, so 64 threads store 64 lanes.
    const onorm = body(dec8_src, "void nc_gdp_onorm_2d(");
    try std.testing.expect(overlaps(onorm, "const uint tile = tid >> 3, sub = tid & 7u;"));
    try std.testing.expect(overlaps(onorm, "const float4 s0 = SS4[hi * 2ul], s1 = SS4[hi * 2ul + 1ul];"));
    try std.testing.expect(overlaps(onorm, "const ulong src = (ulong(wv_id * rows + r) * 32ul + ln_id) * 8ul + sub;"));
    try std.testing.expect(overlaps(onorm, "gdp_y[ulong(r) * (H_NUM * DV) + h * DV + tid] = yv;"));
    try std.testing.expect(!overlaps(onorm, "const uint tile = 0u"));
    // dec4_commit: four threadgroups of 128 threads per head, each simdgroup's four rows starting at tile * 16.
    const dec4 = body(read(root ++ "kernels/metal/nemochonk/gdp_dec.metal"), "void nc_gdp_dec4_commit(");
    try std.testing.expect(overlaps(dec4, "const uint h = tg.x >> 2;"));
    try std.testing.expect(overlaps(dec4, "const uint tile = tg.x & 3u;"));
    try std.testing.expect(overlaps(dec4, "const uint v_base = tile * 16u;"));
    try std.testing.expect(!overlaps(dec4, "const uint v_base = 0u;"));
    // The launches size the groups to the tiles each kernel indexes.
    const launch = read(root ++ "src/families/nemochonk/kernels.zig");
    try std.testing.expectEqual(@as(usize, 1), count(launch, "e.dispatchGroups(mtl.Size.of(a.h_num * 8, 1, 1), mtl.Size.of(128, 1, 1));"));
    try std.testing.expectEqual(@as(usize, 1), count(launch, "e.dispatchGroups(mtl.Size.of(a.h_num * 4, 1, 1), mtl.Size.of(128, 1, 1));"));
    try std.testing.expectEqual(@as(usize, 1), count(launch, "e.dispatchGroups(mtl.Size.of(a.h_num, rows, 1), mtl.Size.of(64, 1, 1));"));
    try std.testing.expect(!overlaps(launch, "mtl.Size.of(a.h_num, 1, 1), mtl.Size.of(128, 1, 1)"));
    // layer.zig's dec4 part 1 is the fourth launch of the same 4-tile grid.
    const layer = read(root ++ "src/families/nemochonk/layer.zig");
    const part1 = function(layer, "pub fn encodeGdpDec4Part1(");
    try std.testing.expect(overlaps(part1, "e.dispatchGroups(mtl.Size.of(a.h_num * 4, 1, 1), mtl.Size.of(128, 1, 1));"));
}

test "nemochonk metal determinism: no kernel sums across threadgroups with a float compare-exchange" {
    const dense = read(root ++ "kernels/metal/nemochonk/dense_bf16.metal");
    try std.testing.expect(!overlaps(dense, "nc_bf16_u4_gemv_r1_wide"));
    try std.testing.expect(!overlaps(dense, "nc_bf16_u4_gemv_r1_normed"));
    try std.testing.expect(!overlaps(dense, "atomic_compare_exchange"));
}

test "nemochonk metal determinism: parallel DSA radix top-k uses disjoint per-pass state with device barrier" {
    const dsa = read(root ++ "kernels/metal/nemochonk/dsa.metal");
    const long = read(root ++ "kernels/metal/nemochonk/dsa_long.metal");
    // Both single-TG and parallel top-k map NaN below -Inf consistently.
    try std.testing.expect(overlaps(dsa, "if (isnan(v)) return 0u;"));
    try std.testing.expect(overlaps(long, "if (isnan(v)) return 0u;"));
    // nc_dsa_topk_pick stages state[pass] before a device|threadgroup barrier and writes disjoint state[pass + 1].
    const pick = body(long, "void nc_dsa_topk_pick(");
    const read0 = at(pick, "sh_state[0] = state[r_loc * LONG_TOPK_STATE_WORDS + a.pass * 2u + 0u];");
    const read1 = at(pick, "sh_state[1] = state[r_loc * LONG_TOPK_STATE_WORDS + a.pass * 2u + 1u];");
    const barrier = at(pick, device_barrier);
    const write0 = at(pick, "state[r_loc * LONG_TOPK_STATE_WORDS + (a.pass + 1u) * 2u + 0u] =");
    const write1 = at(pick, "state[r_loc * LONG_TOPK_STATE_WORDS + (a.pass + 1u) * 2u + 1u] =");
    try std.testing.expect(read0 < barrier and read1 < barrier);
    try std.testing.expect(barrier < write0 and barrier < write1);
    try std.testing.expect(overlaps(pick, "if (a.topk == 0u || a.pass >= 4u) return;"));
    // Parallel hist/count/emit read disjoint pass/final slots and guard a.topk == 0u.
    const hist = body(long, "void nc_dsa_topk_hist(");
    try std.testing.expect(overlaps(hist, "state[r_loc * LONG_TOPK_STATE_WORDS + a.pass * 2u + 0u]"));
    try std.testing.expect(overlaps(hist, "a.topk == 0u"));
    const cnt = body(long, "void nc_dsa_topk_count(");
    try std.testing.expect(overlaps(cnt, "state[r_loc * LONG_TOPK_STATE_WORDS + 8u]"));
    try std.testing.expect(overlaps(cnt, "a.topk == 0u"));
    const emit = body(long, "void nc_dsa_topk_emit(");
    try std.testing.expect(overlaps(emit, "state[r_loc * LONG_TOPK_STATE_WORDS + 8u]"));
    try std.testing.expect(overlaps(emit, "state[r_loc * LONG_TOPK_STATE_WORDS + 9u]"));
    try std.testing.expect(overlaps(emit, "a.topk == 0u"));
}

/// Flags missing or repeated per-simdgroup threadgroup reduction array writes (`<name>[sg] =`).
fn hasThreadgroupReductionWarHazard(src: []const u8) bool {
    var written: [8][]const u8 = undefined;
    var n_written: usize = 0;
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        const eq = std.mem.indexOf(u8, line, "[sg] =") orelse continue;
        var start = eq;
        while (start > 0) : (start -= 1) {
            const c = line[start - 1];
            if (!std.ascii.isAlphanumeric(c) and c != '_') break;
        }
        const name = line[start..eq];
        if (name.len == 0) continue;
        for (written[0..n_written]) |prev| {
            if (std.mem.eql(u8, prev, name)) return true;
        }
        if (n_written < written.len) {
            written[n_written] = name;
            n_written += 1;
        }
    }
    return n_written < 2;
}

test "nemochonk metal determinism: nc_dsa_kv_ix_write uses disjoint threadgroup reduction arrays" {
    const dsa = body(read(root ++ "kernels/metal/nemochonk/dsa.metal"), "void nc_dsa_kv_ix_write(");
    try std.testing.expect(overlaps(dsa, "part_sum[4]"));
    try std.testing.expect(overlaps(dsa, "part_var[4]"));
    try std.testing.expect(overlaps(dsa, "part_sum[0]"));
    try std.testing.expect(overlaps(dsa, "part_var[0]"));
    try std.testing.expect(!overlaps(dsa, "part[sg]"));
    try std.testing.expect(!hasThreadgroupReductionWarHazard(dsa));

    // Negative control: reusing a single shared array across sum and variance reductions is flagged.
    const buggy =
        \\if (lane == 0) part[sg] = s;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (lane == 0) part[sg] = v;
    ;
    try std.testing.expect(hasThreadgroupReductionWarHazard(buggy));
}
