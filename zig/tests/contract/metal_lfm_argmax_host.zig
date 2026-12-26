//! Host exactness, source-pinned controls and 1024-threadgroup reduction oracle for LFM2 and LFM3 Metal argmax.
const std = @import("std");
const contract = @import("contract");
const sources = @import("kernel_sources");
const lanes = @import("lanes");
const greedy = @import("lfm3_greedy");
const controls = @import("metal_lfm2_controls.zig");
const cases = @import("metal_lfm2_argmax_cases.zig");

const c = contract.spec;

fn extractKernelBody(src: []const u8, signature: []const u8) ![]const u8 {
    const start = std.mem.indexOf(u8, src, signature) orelse return error.KernelNotFound;
    const open = std.mem.indexOfScalarPos(u8, src, start, '{') orelse return error.KernelBodyNotFound;
    var depth: usize = 0;
    var i = open;
    while (i < src.len) : (i += 1) {
        if (src[i] == '{') depth += 1 else if (src[i] == '}') {
            depth -= 1;
            if (depth == 0) return src[open .. i + 1];
        }
    }
    return error.UnbalancedBraces;
}

/// Simulate the 1024-thread, 32-simdgroup, 8-logit-load reduction in lfm2_argmax and lfm3_argmax.
fn simulateRow(row: []const u16, mode: controls.Mutation) cases.Pick {
    std.debug.assert(row.len % 8 == 0);
    var tv: [32]u32 = @splat(0);
    var ti: [32]u32 = @splat(0xffffffff);
    var tn: [32]u32 = @splat(0);
    for (0..32) |sg| {
        var bv: [32]u32 = @splat(0);
        var bi: [32]u32 = @splat(0xffffffff);
        var bad: [32]u32 = @splat(0);
        for (0..32) |lane| {
            const t = sg * 32 + lane;
            var v = 8 * t;
            while (v < row.len) : (v += 8 * 1024) {
                for (0..8) |j| {
                    const u: u32 = row[v + j];
                    const nonfinite = (u & 0x7f80) == 0x7f80;
                    if (nonfinite) {
                        if (mode != .argmax_no_flag) bad[lane] = 1;
                    } else {
                        const ord: u32 = if (mode == .argmax_flush_subnormal and (u & 0x7f80) == 0)
                            0x8000
                        else if ((u & 0x8000) != 0)
                            0x10000 - u
                        else
                            u ^ 0x8000;
                        if (ord > bv[lane]) {
                            bv[lane] = ord;
                            bi[lane] = @intCast(v + j);
                        }
                    }
                }
            }
        }
        reduceSimd(&bv, &bi, &bad, mode);
        tv[sg] = bv[0];
        ti[sg] = bi[0];
        tn[sg] = bad[0];
    }
    reduceSimd(&tv, &ti, &tn, mode);
    return .{ .token = ti[0], .nonfinite = tn[0] != 0 };
}

fn reduceSimd(bv: *[32]u32, bi: *[32]u32, bad: *[32]u32, mode: controls.Mutation) void {
    var off: usize = 16;
    while (off > 0) : (off >>= 1) {
        const cur_v = bv.*;
        const cur_i = bi.*;
        const cur_b = bad.*;
        for (0..32) |lane| {
            const ov = cur_v[lane ^ off];
            const oi = cur_i[lane ^ off];
            const tie_wins = if (mode == .argmax_last_tie) oi > cur_i[lane] else oi < cur_i[lane];
            if (ov > cur_v[lane] or (ov == cur_v[lane] and tie_wins)) {
                bv[lane] = ov;
                bi[lane] = oi;
            }
            bad[lane] = @max(cur_b[lane], cur_b[lane ^ off]);
        }
    }
}

fn encodeSimulated(a: std.mem.Allocator, x: []const u16, rows: usize, mode: controls.Mutation) ![]u8 {
    const out = try a.alloc(u8, rows * 8);
    for (0..rows) |r| {
        const pick = simulateRow(x[r * cases.vocab ..][0..cases.vocab], mode);
        std.mem.writeInt(u32, out[8 * r ..][0..4], pick.token, .little);
        std.mem.writeInt(u32, out[8 * r + 4 ..][0..4], @intFromBool(pick.nonfinite), .little);
    }
    return out;
}

test "LFM Metal argmax: lfm2_argmax and lfm3_argmax share one integer-ordered BF16 body" {
    const body2 = try extractKernelBody(sources.lfm2, "void lfm2_argmax(");
    const body3 = try extractKernelBody(sources.lfm3, "void lfm3_argmax(");
    try std.testing.expectEqualStrings(body2, body3);
    // Neither kernel converts BF16 logits to float or uses float comparisons that flush subnormals.
    for ([_][]const u8{ "as_type<float>", "threadgroup float", "float bv", "isfinite(" }) |forbidden| {
        try std.testing.expect(std.mem.indexOf(u8, body2, forbidden) == null);
    }
    for ([_][]const u8{
        "threadgroup uint tv[32], ti[32], tn[32];",
        "if ((u & 0x7f80u) == 0x7f80u) bad = 1u;",
        "const uint ord = (u & 0x8000u) ? (0x10000u - u) : (u ^ 0x8000u);",
        "(ov == bv && oi < bi)",
    }) |required| {
        try std.testing.expect(std.mem.indexOf(u8, body2, required) != null);
    }
}

test "LFM Metal argmax: every LFM2 and LFM3 planted control edits the live Metal source cleanly" {
    const a = std.testing.allocator;
    for (std.enums.values(controls.Mutation)) |m| {
        if (m == .none) continue;
        const edited2 = try controls.edited(a, m, sources.lfm2);
        defer a.free(edited2);
        try std.testing.expect(!std.mem.eql(u8, sources.lfm2, edited2));
    }
    for ([_]controls.Mutation{ .argmax_last_tie, .argmax_no_flag, .argmax_flush_subnormal }) |m| {
        const edited3 = try controls.edited(a, m, sources.lfm3);
        defer a.free(edited3);
        try std.testing.expect(!std.mem.eql(u8, sources.lfm3, edited3));
        const want_gate: contract.gates.Gate = if (m == .argmax_no_flag) .nonfinite else .shapes;
        try std.testing.expectEqual(want_gate, m.gate().?);
    }
}

test "LFM Metal argmax: exhaustive 65,536-word BF16 order matches exact float and sampling_row.key" {
    var finite_count: usize = 0;
    var nonfinite_count: usize = 0;
    for (0..65536) |bits| {
        const w: u16 = @intCast(bits);
        const f = c.fromBf16(w);
        const nf = cases.isNonfinite(w);
        try std.testing.expectEqual(!std.math.isFinite(f), nf);
        if (nf) {
            nonfinite_count += 1;
            continue;
        }
        finite_count += 1;
        const k = cases.orderKey(w);
        try std.testing.expectEqual(lanes.sampling_row.key(w), k);
        try std.testing.expect(k >= 0x0081 and k <= 0xff7f);
    }
    try std.testing.expectEqual(@as(usize, 65280), finite_count);
    try std.testing.expectEqual(@as(usize, 256), nonfinite_count);
    // Exact strict monotonicity from -max through negative subnormals, +-0.0, positive subnormals, to +max.
    var prev_key: u16 = 0;
    var prev_val: f32 = -std.math.inf(f32);
    var neg: u16 = 0xff7f;
    while (neg >= 0x8001) : (neg -= 1) {
        const k = cases.orderKey(neg);
        const v = c.fromBf16(neg);
        try std.testing.expect(k > prev_key and v > prev_val);
        prev_key = k;
        prev_val = v;
    }
    try std.testing.expectEqual(@as(u16, 0x8000), cases.orderKey(0x8000));
    try std.testing.expectEqual(@as(u16, 0x8000), cases.orderKey(0x0000));
    try std.testing.expect(cases.orderKey(0x8000) > prev_key and c.fromBf16(0x8000) > prev_val);
    prev_key = cases.orderKey(0x0000);
    prev_val = 0.0;
    for (1..0x7f80) |pos_bits| {
        const pos: u16 = @intCast(pos_bits);
        const k = cases.orderKey(pos);
        const v = c.fromBf16(pos);
        try std.testing.expect(k > prev_key and v > prev_val);
        prev_key = k;
        prev_val = v;
    }
}

test "LFM Metal argmax: 1024-threadgroup integer reduction matches greedy.select and kills all 3 controls" {
    const a = std.testing.allocator;
    const rows: usize = 9;
    const x = try a.alloc(u16, rows * cases.vocab);
    defer a.free(x);
    cases.fillRows(x, rows, 42, .random);

    const exact_out = try encodeSimulated(a, x, rows, .none);
    defer a.free(exact_out);
    try std.testing.expect(cases.checkRows(x, rows, exact_out) == null);
    for (0..rows) |r| {
        const row = x[r * cases.vocab ..][0..cases.vocab];
        const token = std.mem.readInt(u32, exact_out[8 * r ..][0..4], .little);
        try std.testing.expectEqual(try greedy.select(row), token);
        const scanned = try lanes.sampling_row.scan(row, &.{});
        try std.testing.expectEqual(@as(u32, @intCast(scanned.best.?)), token);
    }
    // Check the exact planted fixture winners: tie=1234, +subnormal=100, -0.0=100, 0x007f=70001, -max=0.
    for ([_][2]u32{ .{ 0, 1234 }, .{ 1, 100 }, .{ 2, 100 }, .{ 3, 70001 }, .{ 4, 0 } }) |want| {
        try std.testing.expectEqual(want[1], std.mem.readInt(u32, exact_out[8 * want[0] ..][0..4], .little));
    }

    // Control 1: tie to highest id fails on Row 0 (70001 instead of 1234).
    const tie_out = try encodeSimulated(a, x, rows, .argmax_last_tie);
    defer a.free(tie_out);
    try std.testing.expect(cases.checkRows(x, rows, tie_out) != null);
    try std.testing.expectEqual(@as(u32, 70001), std.mem.readInt(u32, tie_out[0..4], .little));

    // Control 2: subnormal flush-to-zero reproduces issue #11478 (picks 50 instead of 100 on Row 1) and fails.
    const flush_out = try encodeSimulated(a, x, rows, .argmax_flush_subnormal);
    defer a.free(flush_out);
    try std.testing.expect(cases.checkRows(x, rows, flush_out) != null);
    try std.testing.expectEqual(@as(u32, 50), std.mem.readInt(u32, flush_out[8..12], .little));
    try std.testing.expectEqual(@as(u32, 50), std.mem.readInt(u32, flush_out[16..20], .little));
    try std.testing.expectEqual(@as(u32, 50), std.mem.readInt(u32, flush_out[24..28], .little));

    // Control 3: unflagged nonfinite fails on the nonfinite fill.
    cases.fillRows(x, rows, 42, .nonfinite);
    const nf_exact = try encodeSimulated(a, x, rows, .none);
    defer a.free(nf_exact);
    try std.testing.expect(cases.checkRows(x, rows, nf_exact) == null);
    const nf_bad = try encodeSimulated(a, x, rows, .argmax_no_flag);
    defer a.free(nf_bad);
    try std.testing.expect(cases.checkRows(x, rows, nf_bad) != null);
}
