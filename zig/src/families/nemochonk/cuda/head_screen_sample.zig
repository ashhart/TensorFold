// Exact min_p sampling eligibility, compacted CPU sampling, and GPU screening encoder for NemoChonk.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const hs = @import("head_screen.zig");

const Stream = cuda.Stream;
const Args = cuda.Args;
const DeviceBuffer = cuda.DeviceBuffer;

pub fn canScreenSample(s: lanes.Sampling, has_mask: bool) bool {
    if (has_mask) return false;
    if (!std.math.isFinite(s.temperature) or s.temperature <= 0.0) return false;
    // top_p nucleus requires full probability mass normalization across all tokens.
    const top_p_f32: f32 = @floatCast(s.top_p);
    if (std.math.isNan(s.top_p) or (top_p_f32 > 0.0 and top_p_f32 < 1.0)) return false;
    // Require a strictly interior finite min_p in (0, 1) for tight analytical cutoff.
    if (!std.math.isFinite(s.min_p) or s.min_p <= 0.0 or s.min_p >= 1.0) return false;
    const r = lanes.gpu_rule.rule(s);
    if (!std.math.isFinite(r.inv_t) or r.inv_t <= 0.0 or !std.math.isFinite(r.min_log)) return false;
    return true;
}

pub const stack_cap: usize = 256;

/// Pairwise ascending-ID sort + `lanes.gpu_full.sample` over compacted exact `min_p` survivors.
pub fn sampleFromCompacted(
    gpa: std.mem.Allocator,
    ids_in: []const u32,
    vals_in: []const f32,
    s: lanes.Sampling,
    pos: u32,
) !u32 {
    if (ids_in.len == 0 or ids_in.len != vals_in.len) return error.EmptyScreenSurvivors;
    const Pair = struct {
        id: u32,
        val: f32,
        fn lt(_: void, a: @This(), b: @This()) bool {
            return a.id < b.id;
        }
    };
    const n = ids_in.len;
    if (n <= stack_cap) {
        var pairs_buf: [stack_cap]Pair = undefined;
        var ids_buf: [stack_cap]u32 = undefined;
        var vals_buf: [stack_cap]f32 = undefined;
        const pairs = pairs_buf[0..n];
        for (pairs, ids_in, vals_in) |*p, id, v| p.* = .{ .id = id, .val = v };
        std.mem.sort(Pair, pairs, {}, Pair.lt);
        const s_ids = ids_buf[0..n];
        const s_vals = vals_buf[0..n];
        for (pairs, s_ids, s_vals) |p, *id, *v| {
            id.* = p.id;
            v.* = p.val;
        }
        return lanes.gpu_full.sample(gpa, s_vals, s, pos, s_ids);
    }
    const pairs = try gpa.alloc(Pair, n);
    defer gpa.free(pairs);
    for (pairs, ids_in, vals_in) |*p, id, v| p.* = .{ .id = id, .val = v };
    std.mem.sort(Pair, pairs, {}, Pair.lt);

    const s_ids = try gpa.alloc(u32, n);
    defer gpa.free(s_ids);
    const s_vals = try gpa.alloc(f32, n);
    defer gpa.free(s_vals);
    for (pairs, s_ids, s_vals) |p, *id, *v| {
        id.* = p.id;
        v.* = p.val;
    }
    return lanes.gpu_full.sample(gpa, s_vals, s, pos, s_ids);
}

/// Pack a read-only 4-bit shadow proxy + FP64 Cauchy-Schwarz `err_norm` directly on GPU from `lo` and `hi`.
pub fn encodeSampleMinP(
    f: *const hs.Funcs,
    stream: Stream,
    proxy: hs.Proxy,
    lo: hs.DenseWeight,
    hi: ?hs.DenseWeight,
    x: hs.Ref,
    x_stride: u32,
    rows: u32,
    hs_buf: hs.Ref,
    layout: hs.Layout,
    cap_override: ?u32,
    sample_cap_override: ?u32,
) !void {
    std.debug.assert(rows >= 1 and rows <= hs.max_rows);
    const nb = hs.numBlocks(proxy.vocab);
    const scan_grid = @min(nb, hs.scan_grid_cap);
    const cap_b = cap_override orelse hs.cap_blocks;
    const s_cap = sample_cap_override orelse hs.sample_cap;

    // 1. Outward-rounded row L2 norm + reset (including sample_cnt).
    {
        var a = Args{};
        a.add(x.ptr);
        a.add(proxy.hidden);
        a.add(x_stride);
        a.add(rows);
        a.add(layout.ptr(hs_buf, layout.off_xnorm));
        a.add(layout.ptr(hs_buf, layout.off_row_fb));
        a.add(layout.ptr(hs_buf, layout.off_fb_any));
        a.add(layout.ptr(hs_buf, layout.off_ucount));
        a.add(layout.ptr(hs_buf, layout.off_best_u64));
        a.add(layout.ptr(hs_buf, layout.off_sample_cnt));
        try hs.launch(f.xnorm, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, stream, &a);
    }

    // 2. 4-bit shadow proxy scan.
    if (rows == 1) {
        var a = Args{};
        a.add(x.ptr);
        a.add(proxy.q4.ptr);
        a.add(proxy.sb.ptr);
        a.add(proxy.err_norm.ptr);
        a.add(layout.ptr(hs_buf, layout.off_xnorm));
        a.add(proxy.vocab);
        a.add(proxy.hidden);
        a.add(layout.ptr(hs_buf, layout.off_b_proxy));
        a.add(layout.ptr(hs_buf, layout.off_b_seed));
        a.add(layout.ptr(hs_buf, layout.off_b_ub));
        try hs.launch(f.scan_r1, .{ .grid = .{ .x = scan_grid }, .block = .{ .x = 128 }, .pdl = f.pdl }, stream, &a);
    } else {
        var a = Args{};
        a.add(x.ptr);
        a.add(proxy.q4.ptr);
        a.add(proxy.sb.ptr);
        a.add(proxy.err_norm.ptr);
        a.add(layout.ptr(hs_buf, layout.off_xnorm));
        a.add(proxy.vocab);
        a.add(proxy.hidden);
        a.add(x_stride);
        a.add(rows);
        a.add(layout.ptr(hs_buf, layout.off_b_proxy));
        a.add(layout.ptr(hs_buf, layout.off_b_seed));
        a.add(layout.ptr(hs_buf, layout.off_b_ub));
        try hs.launch(if (rows <= 4) f.scan_mr else f.scan_r8, .{ .grid = .{ .x = scan_grid }, .block = .{ .x = 128 }, .pdl = f.pdl }, stream, &a);
    }

    // 3. Fused top-1 seed selection + exact seed eval.
    try hs.launchSeed(f, stream, proxy, lo, hi, x, x_stride, rows, nb, hs_buf, layout);

    // 4. Certified min_p filter + ascending block compaction.
    {
        var a = Args{};
        a.add(layout.ptr(hs_buf, layout.off_b_ub));
        a.add(layout.ptr(hs_buf, layout.off_seed_val));
        a.add(layout.ptr(hs_buf, layout.off_inv_t));
        a.add(layout.ptr(hs_buf, layout.off_min_log));
        a.add(nb);
        a.add(rows);
        a.add(cap_b);
        a.add(hs.never_span);
        a.add(layout.ptr(hs_buf, layout.off_row_fb));
        a.add(layout.ptr(hs_buf, layout.off_fb_any));
        a.add(layout.ptr(hs_buf, layout.off_lo_scaled));
        a.add(layout.ptr(hs_buf, layout.off_uni));
        a.add(layout.ptr(hs_buf, layout.off_umask));
        a.add(layout.ptr(hs_buf, layout.off_ucount));
        try hs.launch(f.filter_compact, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1024 } }, stream, &a);
    }

    // 5. Exact rescore on compacted suspect blocks (sample mode = 1).
    try hs.launchRescore(f, stream, proxy, lo, hi, x, x_stride, hs_buf, layout, 1, s_cap);
}

test "head_screen_sample: stack fast-path, boundary 256, and heap fallback match bit-for-bit" {
    const t = std.testing;
    const gpa = t.allocator;
    const s: lanes.Sampling = .{ .seed = 2027, .temperature = 0.8, .top_k = 0, .top_p = 1.0, .min_p = 0.01 };
    for ([_]usize{ 12, stack_cap, stack_cap + 64 }) |n| {
        const ids = try gpa.alloc(u32, n);
        defer gpa.free(ids);
        const vals = try gpa.alloc(f32, n);
        defer gpa.free(vals);
        const sorted_ids = try gpa.alloc(u32, n);
        defer gpa.free(sorted_ids);
        const sorted_vals = try gpa.alloc(f32, n);
        defer gpa.free(sorted_vals);
        for (0..n) |i| {
            const id: u32 = @intCast(i * 3 + 7);
            const v: f32 = 10.0 - @as(f32, @floatFromInt(i % 19)) * 0.125;
            sorted_ids[i] = id;
            sorted_vals[i] = v;
            ids[n - 1 - i] = id;
            vals[n - 1 - i] = v;
        }
        for ([_]u32{ 0, 5, 42 }) |pos| {
            const want = try lanes.gpu_full.sample(gpa, sorted_vals, s, pos, sorted_ids);
            const got = try sampleFromCompacted(gpa, ids, vals, s, pos);
            try t.expectEqual(want, got);
        }
    }
    try t.expectError(error.EmptyScreenSurvivors, sampleFromCompacted(gpa, &.{}, &.{}, s, 0));
}

test "head_screen: pdlSupported enables sm_90+ and disables pre-Hopper" {
    const t = std.testing;
    try t.expect(!hs.pdlSupported(0));
    try t.expect(!hs.pdlSupported(80));
    try t.expect(!hs.pdlSupported(89));
    try t.expect(hs.pdlSupported(90));
    try t.expect(hs.pdlSupported(120));
    try t.expect(hs.pdlSupported(121));
}
