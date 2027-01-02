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

test "nemochonk metal determinism: nc_dsa_kv_ix_write and tree commit use disjoint reduction arrays" {
    const dsa = body(read(root ++ "kernels/metal/nemochonk/dsa.metal"), "void nc_dsa_kv_ix_write(");
    const tree = body(read(root ++ "kernels/metal/nemochonk/dsa_tree.metal"), "void nc_dsa_tree_commit_kv(");
    for ([_][]const u8{ dsa, tree }) |k| {
        try std.testing.expect(overlaps(k, "part_sum[4]") and overlaps(k, "part_var[4]"));
        try std.testing.expect(overlaps(k, "part_sum[0]") and overlaps(k, "part_var[0]"));
        try std.testing.expect(!overlaps(k, "part[sg]") and !hasThreadgroupReductionWarHazard(k));
    }

    // Negative control: reusing a single shared array across sum and variance reductions is flagged.
    const buggy =
        \\if (lane == 0) part[sg] = s;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if (lane == 0) part[sg] = v;
    ;
    try std.testing.expect(hasThreadgroupReductionWarHazard(buggy));
}

fn f32Ord(v: f32) u32 {
    if (std.math.isNan(v)) return 0;
    const fb: u32 = @bitCast(v);
    return if ((fb & 0x80000000) != 0) ~fb else (fb ^ 0x80000000);
}

fn selectJointTopk(scores: []const f32, topk: usize, out: []u32) usize {
    const n = scores.len;
    if (n <= topk) {
        for (0..n) |i| out[i] = @intCast(i);
        return n;
    }
    var idx_buf: [2064]u32 = undefined;
    for (0..n) |i| idx_buf[i] = @intCast(i);
    const Ctx = struct {
        sc: []const f32,
        pub fn lessThan(ctx: @This(), a: u32, b: u32) bool {
            const oa = f32Ord(ctx.sc[a]);
            const ob = f32Ord(ctx.sc[b]);
            if (oa != ob) return oa > ob;
            return a < b;
        }
    };
    std.sort.pdq(u32, idx_buf[0..n], Ctx{ .sc = scores }, Ctx.lessThan);
    @memcpy(out[0..topk], idx_buf[0..topk]);
    std.sort.pdq(u32, out[0..topk], {}, std.sort.asc(u32));
    return topk;
}

fn simMqaScalar(q: f32, keys: []const f32, vals: []const f32, idxs: []const u32) u16 {
    var m: f32 = -std.math.inf(f32);
    var l: f32 = 0.0;
    var acc: f32 = 0.0;
    for (idxs) |k| {
        const s = q * keys[k];
        const nm = @max(m, s);
        const e_old = if (m == -std.math.inf(f32)) 0.0 else @exp(m - nm);
        const e_new = @exp(s - nm);
        l = @mulAdd(f32, l, e_old, e_new);
        m = nm;
        acc = @mulAdd(f32, acc, e_old, e_new * vals[k]);
    }
    const out_f = acc * (if (l > 0.0) 1.0 / l else 0.0);
    const u: u32 = @bitCast(out_f);
    return @truncate((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

test "nemochonk metal determinism: tree DSA ranks prefix and live ancestors jointly from pos 2048" {
    const lt = read(root ++ "src/families/nemochonk/layer_tree.zig");
    const dt = read(root ++ "kernels/metal/nemochonk/dsa_tree.metal");
    const kd = read(root ++ "src/families/nemochonk/kernels_dsa.zig");

    // Sparse activation must trigger from max_active_len > topk (pos >= 2048), never prefix_len > topk.
    try std.testing.expectEqual(@as(usize, 0), count(lt, "prefix_len > c.dsa_topk"));
    try std.testing.expectEqual(@as(usize, 2), count(lt, "max_active_len > c.dsa_topk"));
    try std.testing.expectEqual(@as(usize, 2), count(lt, "scores_stride: u32 = (max_active_len + 15) & ~@as(u32, 15)"));
    try std.testing.expectEqual(@as(usize, 2), count(lt, "treeIxScores("));
    try std.testing.expectEqual(@as(usize, 2), count(lt, "dsaIxTopk(e, sc.ref(\"ix_scores\"), joint_mrows, sc.ref(\"topk_idx\"), max_active_len"));
    try std.testing.expectEqual(@as(usize, 2), count(lt, "dsaIxTopkSingle(e, sc.ref(\"ix_scores\"), joint_mrows, sc.ref(\"topk_idx\"), ia)"));

    // Tree indexer kernel computes exact BF16 LayerNorm + ReLU weighted dot matching serial decode.
    const tix = body(dt, "void nc_dsa_tree_ix_scores(");
    try std.testing.expect(overlaps(tix, "rsqrt(var + 1e-6f)"));
    try std.testing.expect(overlaps(tix, "dst_row[a.prefix_len + m] = total;"));
    try std.testing.expect(overlaps(tix, "joint_mrows[r] = {a.slot, (active_len > 0u) ? (active_len - 1u) : 0u};"));

    // Tree MQA split must attend min(active_len, topk) keys, never n_pref + live_count.
    const split = body(dt, "void nc_dsa_tree_mqa_split(");
    try std.testing.expect(!overlaps(split, "n_pref + live_count"));
    try std.testing.expect(!overlaps(split, "a.prefix_len > a.topk"));
    try std.testing.expect(overlaps(split, "const bool sparse = (a.use_sparse != 0u && active_len > a.topk);"));
    try std.testing.expect(overlaps(split, "const uint n_keys = sparse ? a.topk : active_len;"));
    try std.testing.expect(overlaps(split, "(key_pos < a.prefix_len)"));
    try std.testing.expect(overlaps(split, "s_live[key_pos - a.prefix_len]"));
    try std.testing.expect(overlaps(kd, "nc_dsa_tree_ix_scores"));
    // NAX skips c_end <= topk, so 16-row tree prefix dispatches at prefix_len <= topk must avoid NAX.
    const nax = read(root ++ "kernels/metal/nemochonk/dsa_nax.metal");
    try std.testing.expect(overlaps(body(nax, "nc_dsa_ix_scores_nax("), "max_cend <= a.topk"));
    const ix_fn = function(kd, "pub fn ixScores(");
    try std.testing.expect(overlaps(ix_fn, "single_slot and a.rows >= 16 and active_len > a.topk"));
}

/// Two-stage tree simulator: poisoned prefix buffer, optional prefix write, live anc_mask write, joint top-k.
fn simTreeJointMqa(
    prefix_scores: []const f32,
    prefix_k: []const f32,
    prefix_v: []const f32,
    anc_mask: u64,
    live_scores: []const f32,
    live_k: []const f32,
    live_v: []const f32,
    topk: usize,
    skip_prefix_write: bool,
    out_idx: []u32,
) struct { n: usize, bf16: u16 } {
    var joint_scores: [2064]f32 = @splat(0.0); // stale buffer catches skipped prefix writes
    const plen = prefix_scores.len;
    if (!skip_prefix_write) {
        @memcpy(joint_scores[0..plen], prefix_scores);
    }
    var m: usize = 0;
    var phys_live: [64]usize = undefined;
    for (0..64) |b| {
        if ((anc_mask & (@as(u64, 1) << @intCast(b))) != 0) {
            joint_scores[plen + m] = live_scores[m];
            phys_live[m] = b;
            m += 1;
        }
    }
    const active_len = plen + m;
    const n = selectJointTopk(joint_scores[0..active_len], topk, out_idx);
    // Physical gather: key_pos < prefix_len reads prefix KV; else reads live ancestor slot.
    var max_l: f32 = -std.math.inf(f32);
    var den: f32 = 0.0;
    var num: f32 = 0.0;
    for (out_idx[0..n]) |pos| {
        const k = if (pos < plen) prefix_k[pos] else live_k[pos - plen];
        const v = if (pos < plen) prefix_v[pos] else live_v[pos - plen];
        _ = phys_live[if (pos < plen) 0 else pos - plen];
        const nm = @max(max_l, k);
        const e_old = if (max_l == -std.math.inf(f32)) 0.0 else @exp(max_l - nm);
        const e_new = @exp(k - nm);
        den = @mulAdd(f32, den, e_old, e_new);
        max_l = nm;
        num = @mulAdd(f32, num, e_old, e_new * v);
    }
    const out_f = num * (if (den > 0.0) 1.0 / den else 0.0);
    const u: u32 = @bitCast(out_f);
    return .{ .n = n, .bf16 = @truncate((u + 0x7FFF + ((u >> 16) & 1)) >> 16) };
}

test "nemochonk metal determinism: tree DSA joint top-2048 matches serial decode bit-for-bit across pos 2047..2051" {
    const topk: usize = 2048;
    const Case = struct { prefix_len: usize, anc_mask: u64, anc_scores: []const f32, expect_sparse: bool };
    const cases = [_]Case{
        // pos=2047: 2048 keys total -> dense on both serial and tree.
        .{ .prefix_len = 2047, .anc_mask = 0b1, .anc_scores = &.{0.1}, .expect_sparse = false },
        // pos=2048 (prefix=2047, depth=1): 2049 keys -> sparse joint top-2048 drops low-scoring ancestor.
        .{ .prefix_len = 2047, .anc_mask = 0b11, .anc_scores = &.{ 9.0, -5.0 }, .expect_sparse = true },
        // pos=2048 (prefix=2048, root): 2049 keys -> sparse joint top-2048 drops low-scoring root vs old 2049-key bug.
        .{ .prefix_len = 2048, .anc_mask = 0b1, .anc_scores = &.{-5.0}, .expect_sparse = true },
        // pos=2051 (prefix=2048, non-contiguous depth-3 branch 0,2,3,6): 2052 keys with exact tie broken by index.
        .{ .prefix_len = 2048, .anc_mask = 0b1001101, .anc_scores = &.{ 2.0, -5.0, 9.0, 0.5 }, .expect_sparse = true },
    };

    var scores_buf: [2064]f32 = undefined;
    var keys_buf: [2064]f32 = undefined;
    var vals_buf: [2064]f32 = undefined;
    var serial_idx: [2064]u32 = undefined;
    var tree_idx: [2064]u32 = undefined;
    var buggy_idx: [2064]u32 = undefined;

    for (cases) |tc| {
        const live_count: usize = @popCount(tc.anc_mask);
        const active_len = tc.prefix_len + live_count;
        try std.testing.expectEqual(tc.anc_scores.len, live_count);

        // Build deterministic prefix scores/keys/values; prefix[0] has tie score 0.5, prefix[1..2047] >= 1.0.
        for (0..tc.prefix_len) |i| {
            scores_buf[i] = if (i == 0) 0.5 else 1.0 + @as(f32, @floatFromInt(i % 17)) * 0.1;
            keys_buf[i] = 0.25;
            vals_buf[i] = 1.0;
        }
        for (0..live_count) |m| {
            scores_buf[tc.prefix_len + m] = tc.anc_scores[m];
            keys_buf[tc.prefix_len + m] = 1.5;
            vals_buf[tc.prefix_len + m] = -20.0; // strong value contrast so any excess key changes BF16 output
        }

        // Serial decode: joint top-2048 over [0..active_len-1].
        const n_serial = selectJointTopk(scores_buf[0..active_len], topk, &serial_idx);
        try std.testing.expectEqual(@min(active_len, topk), n_serial);
        try std.testing.expectEqual(tc.expect_sparse, active_len > topk);

        // Independent two-stage tree decode: prefix write + anc_mask live write + physical gather.
        const bf_serial = simMqaScalar(1.0, keys_buf[0..active_len], vals_buf[0..active_len], serial_idx[0..n_serial]);
        const tree = simTreeJointMqa(
            scores_buf[0..tc.prefix_len],
            keys_buf[0..tc.prefix_len],
            vals_buf[0..tc.prefix_len],
            tc.anc_mask,
            tc.anc_scores,
            keys_buf[tc.prefix_len..active_len],
            vals_buf[tc.prefix_len..active_len],
            topk,
            false,
            &tree_idx,
        );
        try std.testing.expectEqual(n_serial, tree.n);
        try std.testing.expectEqualSlices(u32, serial_idx[0..n_serial], tree_idx[0..tree.n]);
        try std.testing.expectEqual(bf_serial, tree.bf16);

        // Contrast against the legacy buggy policy (rank prefix only when prefix_len > topk, then append all live).
        if (tc.expect_sparse) {
            const n_pref = if (tc.prefix_len > topk) selectJointTopk(scores_buf[0..tc.prefix_len], topk, &buggy_idx) else blk: {
                for (0..tc.prefix_len) |i| buggy_idx[i] = @intCast(i);
                break :blk tc.prefix_len;
            };
            for (0..live_count) |m| buggy_idx[n_pref + m] = @intCast(tc.prefix_len + m);
            const n_buggy = n_pref + live_count;
            try std.testing.expect(n_buggy > topk);
            const bf_buggy = simMqaScalar(1.0, keys_buf[0..active_len], vals_buf[0..active_len], buggy_idx[0..n_buggy]);
            try std.testing.expect(bf_buggy != bf_serial);
        }
    }
}

test "nemochonk metal determinism: 16-row NAX prefix<=2048 guard and exact tie at the 2048th cutoff" {
    const topk: usize = 2048;
    const prefix_len: usize = 2048;
    const anc_mask: u64 = 0b101; // 2 live ancestors -> active_len = 2050
    var scores: [2050]f32 = undefined;
    var keys: [2050]f32 = undefined;
    var vals: [2050]f32 = undefined;
    // 2047 keys exceed 0.5 (prefix[1..2047]); prefix[0] and live[0] (2048) tie at 0.5 for slot 2048.
    scores[0] = 0.5;
    keys[0] = 0.25;
    vals[0] = 1.0;
    for (1..prefix_len) |i| {
        scores[i] = 1.0 + @as(f32, @floatFromInt(i % 17)) * 0.1;
        keys[i] = 0.25;
        vals[i] = 1.0;
    }
    scores[2048] = 0.5; // exact tie at the 2048th slot -> must lose to lower index 0
    scores[2049] = -5.0;
    for (2048..2050) |i| {
        keys[i] = 1.5;
        vals[i] = -20.0;
    }

    var serial_idx: [2050]u32 = undefined;
    var tree_idx: [2050]u32 = undefined;
    var stale_idx: [2050]u32 = undefined;
    const n_serial = selectJointTopk(&scores, topk, &serial_idx);
    try std.testing.expectEqual(topk, n_serial);
    try std.testing.expectEqual(@as(u32, 0), serial_idx[0]);
    try std.testing.expectEqual(@as(u32, 2047), serial_idx[topk - 1]);
    const bf_serial = simMqaScalar(1.0, &keys, &vals, serial_idx[0..n_serial]);

    // Fixed 16-row dispatch avoids NAX at prefix_len == 2048, writing prefix scores before joint top-k.
    const fixed = simTreeJointMqa(scores[0..prefix_len], keys[0..prefix_len], vals[0..prefix_len], anc_mask, scores[2048..2050], keys[2048..2050], vals[2048..2050], topk, false, &tree_idx);
    try std.testing.expectEqual(topk, fixed.n);
    try std.testing.expectEqualSlices(u32, serial_idx[0..n_serial], tree_idx[0..fixed.n]);
    try std.testing.expectEqual(bf_serial, fixed.bf16);

    // Unguarded NAX skips prefix writes at prefix_len <= topk, so stale 0.0 lets live[0]=0.5 evict prefix[0].
    const stale = simTreeJointMqa(scores[0..prefix_len], keys[0..prefix_len], vals[0..prefix_len], anc_mask, scores[2048..2050], keys[2048..2050], vals[2048..2050], topk, true, &stale_idx);
    try std.testing.expect(stale.bf16 != bf_serial);
}

test "nemochonk metal determinism: NAX DSA indexer and sparse MQA use dynamic heads and 2D head-tile offsets" {
    const nax = read(root ++ "kernels/metal/nemochonk/dsa_nax.metal");
    const prefill = read("zig/src/families/nemochonk/kernels_prefill.zig");

    // Indexer NAX scoring must not hardcode Nano-95B 4-head constants or weight scale.
    try std.testing.expect(overlaps(nax, "constant constexpr uint IDX_HEADS_MAX = 8u;"));
    try std.testing.expect(!overlaps(nax, "IDX_HEADS = 4"));
    try std.testing.expect(!overlaps(nax, "IDX_W_SCALE"));
    try std.testing.expect(!overlaps(nax, "0.04419417382415922f"));

    const ix = body(nax, "void nc_dsa_ix_scores_nax(");
    try std.testing.expect(overlaps(ix, "const uint ih = a.ix_heads;"));
    try std.testing.expect(overlaps(ix, "if (r0 >= a.rows || ih == 0u || ih > IDX_HEADS_MAX) return;"));
    try std.testing.expect(overlaps(ix, "threadgroup float sm_w[64][IDX_HEADS_MAX];"));
    try std.testing.expect(!overlaps(ix, "sm_w[64][4]"));
    try std.testing.expect(overlaps(ix, "device const bfloat* wr = w_ix + ulong(r) * ih;"));
    try std.testing.expect(overlaps(ix, "for (uint h = 0u; h < ih; ++h) sm_w[tid][h] = float(wr[h]) * a.ix_w_scale;"));
    try std.testing.expect(overlaps(ix, "ulong(a.row_base + r0) * (ulong(ih) * IDX_DIM)"));
    try std.testing.expect(overlaps(ix, "dextents<int32_t, 2>(int(ih * IDX_DIM), int(q_rem))"));
    try std.testing.expect(overlaps(ix, "for (uint h = 0u; h < ih; ++h) {"));

    // Sparse NAX MQA must accept the 2D (row, head_tile) grid and offset Q and output by h_base and a.n_heads.
    const sp = body(nax, "void nc_dsa_mqa_nax_sparse(");
    try std.testing.expect(overlaps(sp, "uint2 tg [[threadgroup_position_in_grid]],"));
    try std.testing.expect(!overlaps(sp, "uint r [[threadgroup_position_in_grid]],"));
    try std.testing.expect(overlaps(sp, "const uint r = tg.x;"));
    try std.testing.expect(overlaps(sp, "const uint h_base = tg.y * N_HEADS;"));
    try std.testing.expect(overlaps(sp, "if (r >= a.rows || h_base >= a.n_heads) return;"));
    try std.testing.expect(overlaps(sp, "qkv + ulong(r) * a.qkv_stride + h_base * HEAD_DIM"));
    try std.testing.expect(overlaps(sp, "out + ulong(r) * (a.n_heads * HEAD_DIM) + h_base * HEAD_DIM"));
    try std.testing.expect(!overlaps(sp, "out + ulong(r) * (N_HEADS * HEAD_DIM);"));
    // Scope the 2D launch assertion strictly to the dsa_mqa_nax_sparse branch (not the scalar fallback below it).
    const fn_direct = function(prefill, "pub fn dsaMqaDirect(");
    const sparse_start = at(fn_direct, "if (k.dsa_mqa_nax_sparse) |p| {");
    const sparse_end = sparse_start + at(fn_direct[sparse_start..], "return;\n");
    const sparse_branch = fn_direct[sparse_start..sparse_end];
    try std.testing.expect(overlaps(sparse_branch, "e.setPipeline(p);"));
    try std.testing.expect(overlaps(sparse_branch, "e.dispatchGroups(mtl.Size.of(a.rows, (a.n_heads + 15) / 16, 1), mtl.Size.of(256, 1, 1));"));
}

test "nemochonk metal determinism: partial MQA head tiles use bounded scalar loads and stores" {
    const prefill = read("zig/src/families/nemochonk/kernels_prefill.zig");
    const direct = function(prefill, "pub fn dsaMqaDirect(");
    const full_tiles = "if (a.rows >= 32 and a.n_heads % 16 == 0) {";
    const start = std.mem.indexOf(u8, direct, full_tiles) orelse return error.TestUnexpectedResult;
    const branches = direct[start + full_tiles.len ..];
    const end = at(branches, "\n    }\n");
    for ([_][]const u8{ "if (k.dsa_mqa_nax_sparse)", "if (k.dsa_mqa_nax)" }) |pipeline| {
        try std.testing.expectEqual(@as(usize, 1), count(direct, pipeline));
        try std.testing.expect(overlaps(branches[0..end], pipeline));
    }
    const fallback = branches[end..];
    try std.testing.expect(overlaps(fallback, "e.setPipeline(k.dsa_mqa_direct);"));
    try std.testing.expect(overlaps(fallback, "mtl.Size.of(a.rows, (a.n_heads + 15) / 16, 1)"));

    const scalar = body(read(root ++ "kernels/metal/nemochonk/dsa.metal"), "void nc_dsa_mqa_direct(");
    try std.testing.expect(overlaps(scalar, "const bool valid0 = h0 < a.n_heads, valid1 = h1 < a.n_heads;"));
    try std.testing.expect(overlaps(scalar, "q0[i] = valid0 ? float(q_base[h0 * HEAD_DIM + d]) * MQA_SCALE : 0.0f;"));
    try std.testing.expect(overlaps(scalar, "q1[i] = valid1 ? float(q_base[h1 * HEAD_DIM + d]) * MQA_SCALE : 0.0f;"));
    try std.testing.expect(overlaps(scalar, "if (valid0) y_row[h0 * HEAD_DIM + d] = bfloat(acc0[i] * inv0);"));
    try std.testing.expect(overlaps(scalar, "if (valid1) y_row[h1 * HEAD_DIM + d] = bfloat(acc1[i] * inv1);"));
}

test "nemochonk metal determinism: NAX MQA barriers before sm_a overwrite and strict FP32 accumulation" {
    const nax = read(root ++ "kernels/metal/nemochonk/dsa_nax.metal");
    try std.testing.expect(!overlaps(nax, "if (blk + 32u < n_keys) threadgroup_barrier("));
    const sp = body(nax, "void nc_dsa_mqa_nax_sparse(");
    const pv = at(sp, "op_pv.run(ps, v0s, o0);");
    const sm_w = at(sp, "sm_a[sg * 2u + hi] =");
    try std.testing.expect(overlaps(sp[pv..sm_w], "threadgroup_barrier(mem_flags::mem_threadgroup);\n  }\n"));
    inline for ([_][]const u8{ "gdp_chunk_nax.metal", "vision.metal" }) |f| {
        const src = read(root ++ "kernels/metal/nemochonk/" ++ f);
        try std.testing.expect(!overlaps(src, ", true, matmul2d_descriptor::mode::"));
    }
}
