//! SPIR-V structural and bit-exact equivalence tests for DFlash2 top-k16 span and merge subgroup reductions.
const std = @import("std");
const spv = @import("spv.zig");
const drafter_attn = @import("drafter_attn_kernels.zig");

const sentinel: u32 = 0xFFFF_FFFF;
const empty_score: f32 = -3.4028234e38;

const Entry = struct {
    tok: u32,
    val: f32,
};

fn countOp(words: []const u32, target_op: u16) usize {
    var count: usize = 0;
    var i: usize = 5;
    while (i < words.len) {
        const wc: usize = words[i] >> 16;
        const op: u16 = @truncate(words[i] & 0xffff);
        if (wc == 0 or i + wc > words.len) break;
        if (op == target_op) count += 1;
        i += wc;
    }
    return count;
}

fn countWorkgroupBarriers(a: std.mem.Allocator, words: []const u32) !usize {
    var consts = std.AutoHashMap(u32, u32).init(a);
    defer consts.deinit();
    var wg: usize = 0;
    var pos: usize = 5;
    while (pos < words.len) {
        const wc: usize = words[pos] >> 16;
        const op: u16 = @truncate(words[pos] & 0xffff);
        if (wc == 0 or pos + wc > words.len) break;
        if (op == spv.Op.constant and wc == 4) {
            try consts.put(words[pos + 2], words[pos + 3]);
        } else if (op == spv.Op.control_barrier and wc == 4) {
            if (consts.get(words[pos + 1])) |scope| {
                if (scope == spv.Scope.workgroup) wg += 1;
            }
        }
        pos += wc;
    }
    return wg;
}

fn isFiniteF32(v: f32) bool {
    const bits: u32 = @bitCast(v);
    return (bits & 0x7F80_0000) != 0x7F80_0000;
}

/// Scalar reference for one span's top-16 extraction: finite only, value desc, index asc, exact value bits.
fn refTopk16Span(logits: []const f32) [16]Entry {
    var out: [16]Entry = undefined;
    var picked: [16]u32 = @splat(sentinel);
    for (0..16) |k| {
        var best_v: f32 = empty_score;
        var best_i: u32 = sentinel;
        for (logits, 0..) |v, idx| {
            const i: u32 = @intCast(idx);
            var skip = false;
            for (0..k) |j| if (picked[j] == i) {
                skip = true;
                break;
            };
            if (skip or !isFiniteF32(v)) continue;
            if (best_i == sentinel or v > best_v or (v == best_v and i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
        picked[k] = best_i;
        out[k] = .{ .tok = best_i, .val = best_v };
    }
    return out;
}

const Fault = enum { none, drop_last_subgroup, wrong_tie_order };

/// Host model of subgroupFMax + subgroupUMin top-16 span reduction under arbitrary lane permutation `perm`.
fn subgroupTopk16Span(logits: []const f32, sg_size: usize, perm: *const [256]u8, fault: Fault) [16]Entry {
    var out: [16]Entry = undefined;
    var picked: [16]u32 = @splat(sentinel);
    const num_sg = (256 + sg_size - 1) / sg_size;

    for (0..16) |k| {
        var lv: [256]f32 = @splat(empty_score);
        var li: [256]u32 = @splat(sentinel);
        for (0..256) |lid| {
            var idx = lid;
            while (idx < logits.len) : (idx += 256) {
                const i: u32 = @intCast(idx);
                var skip = false;
                for (0..k) |j| if (picked[j] == i) {
                    skip = true;
                    break;
                };
                if (skip) continue;
                const v = logits[idx];
                if (!isFiniteF32(v)) continue;
                if (li[lid] == sentinel or v > lv[lid] or (v == lv[lid] and i < li[lid])) {
                    lv[lid] = v;
                    li[lid] = i;
                }
            }
        }
        var sg_v: [256]f32 = @splat(empty_score);
        var sg_i: [256]u32 = @splat(sentinel);
        for (0..num_sg) |sg| {
            var max_v: f32 = -std.math.inf(f32);
            for (0..256) |lid| {
                if (perm[lid] / sg_size != sg) continue;
                const in_v = if (li[lid] != sentinel) lv[lid] else -std.math.inf(f32);
                if (in_v > max_v) max_v = in_v;
            }
            var win_i: u32 = sentinel;
            var win_v: f32 = empty_score;
            for (0..256) |lid| {
                if (perm[lid] / sg_size != sg) continue;
                if (li[lid] != sentinel and lv[lid] == max_v) {
                    const take = if (fault == .wrong_tie_order) (win_i == sentinel or li[lid] > win_i) else (li[lid] < win_i);
                    if (take) {
                        win_i = li[lid];
                        win_v = lv[lid];
                    }
                }
            }
            sg_v[sg] = win_v;
            sg_i[sg] = win_i;
        }
        const limit = if (fault == .drop_last_subgroup and num_sg > 1) num_sg - 1 else num_sg;
        var win_i: u32 = sentinel;
        var win_v: f32 = empty_score;
        for (0..limit) |sg| {
            if (sg_i[sg] == sentinel) continue;
            const better = win_i == sentinel or sg_v[sg] > win_v or
                (sg_v[sg] == win_v and (if (fault == .wrong_tie_order) sg_i[sg] > win_i else sg_i[sg] < win_i));
            if (better) {
                win_i = sg_i[sg];
                win_v = sg_v[sg];
            }
        }
        picked[k] = win_i;
        out[k] = .{ .tok = win_i, .val = win_v };
    }
    return out;
}

/// Scalar reference for 256-entry top-16 merge matching the original left-to-right tree.
fn refTopk16Merge(in_entries: *const [256]Entry) [16]Entry {
    var e = in_entries.*;
    var out: [16]Entry = undefined;
    for (0..16) |k| {
        var best_s: usize = 0;
        var best_v: f32 = e[0].val;
        var best_t: u32 = e[0].tok;
        for (1..256) |s| {
            if (e[s].tok == sentinel) continue;
            if (best_t == sentinel or e[s].val > best_v or (e[s].val == best_v and e[s].tok < best_t)) {
                best_s = s;
                best_v = e[s].val;
                best_t = e[s].tok;
            }
        }
        out[k] = .{ .tok = if (best_t == sentinel) 0 else best_t, .val = best_v };
        e[best_s] = .{ .tok = sentinel, .val = empty_score };
    }
    return out;
}

/// Host model of subgroupFMax + subgroupUMin(tok) + subgroupUMin(slot) top-16 merge under `perm`.
fn subgroupTopk16Merge(in_entries: *const [256]Entry, sg_size: usize, perm: *const [256]u8, fault: Fault) [16]Entry {
    var e = in_entries.*;
    var out: [16]Entry = undefined;
    const num_sg = (256 + sg_size - 1) / sg_size;
    for (0..16) |k| {
        var sg_v: [256]f32 = @splat(empty_score);
        var sg_s: [256]u32 = @splat(sentinel);
        for (0..num_sg) |sg| {
            var max_v: f32 = -std.math.inf(f32);
            for (0..256) |lid| {
                if (perm[lid] / sg_size != sg) continue;
                const in_v = if (e[lid].tok != sentinel) e[lid].val else -std.math.inf(f32);
                if (in_v > max_v) max_v = in_v;
            }
            var min_t: u32 = sentinel;
            for (0..256) |lid| {
                if (perm[lid] / sg_size != sg) continue;
                if (e[lid].tok != sentinel and e[lid].val == max_v) {
                    const take = if (fault == .wrong_tie_order) (min_t == sentinel or e[lid].tok > min_t) else (e[lid].tok < min_t);
                    if (take) min_t = e[lid].tok;
                }
            }
            var min_s: u32 = sentinel;
            var win_v: f32 = empty_score;
            for (0..256) |lid| {
                if (perm[lid] / sg_size != sg) continue;
                if (e[lid].tok != sentinel and e[lid].val == max_v and e[lid].tok == min_t) {
                    const s32: u32 = @intCast(lid);
                    if (s32 < min_s) {
                        min_s = s32;
                        win_v = e[lid].val;
                    }
                }
            }
            sg_v[sg] = win_v;
            sg_s[sg] = min_s;
        }
        const limit = if (fault == .drop_last_subgroup and num_sg > 1) num_sg - 1 else num_sg;
        var best_s: u32 = sentinel;
        var best_v: f32 = empty_score;
        var best_t: u32 = sentinel;
        for (0..limit) |sg| {
            if (sg_s[sg] == sentinel) continue;
            const st = e[sg_s[sg]].tok;
            const better = best_t == sentinel or sg_v[sg] > best_v or
                (sg_v[sg] == best_v and (if (fault == .wrong_tie_order) st > best_t else st < best_t)) or
                (sg_v[sg] == best_v and st == best_t and sg_s[sg] < best_s);
            if (better) {
                best_s = sg_s[sg];
                best_v = sg_v[sg];
                best_t = st;
            }
        }
        const slot: usize = if (best_s == sentinel) 0 else best_s;
        out[k] = .{ .tok = if (best_t == sentinel) 0 else best_t, .val = best_v };
        e[slot] = .{ .tok = sentinel, .val = empty_score };
    }
    return out;
}

test "buildDflashTopk16Span and buildDflashTopk16Merge collapse 9-barrier trees to 1-barrier subgroup reductions" {
    const a = std.testing.allocator;

    const span_words = try drafter_attn.buildDflashTopk16Span(a);
    defer a.free(span_words);
    try spv.validateModule(span_words);
    // 1 reduction barrier + 1 picked[k] broadcast barrier inside lp_k = 2 workgroup barriers (down from 10).
    try std.testing.expectEqual(@as(usize, 2), try countWorkgroupBarriers(a, span_words));
    try std.testing.expectEqual(@as(usize, 2), countOp(span_words, spv.Op.group_non_uniform_f_max));
    try std.testing.expectEqual(@as(usize, 2), countOp(span_words, spv.Op.group_non_uniform_u_min));

    const merge_words = try drafter_attn.buildDflashTopk16Merge(a);
    defer a.free(merge_words);
    try spv.validateModule(merge_words);
    // 1 initial load barrier + 1 reduction barrier + 1 clear barrier inside lp_k = 3 workgroup barriers (down from 11).
    try std.testing.expectEqual(@as(usize, 3), try countWorkgroupBarriers(a, merge_words));
    try std.testing.expectEqual(@as(usize, 2), countOp(merge_words, spv.Op.group_non_uniform_f_max));
    try std.testing.expectEqual(@as(usize, 4), countOp(merge_words, spv.Op.group_non_uniform_u_min));
}

test "DFlash2 top-k16 span and merge subgroup reductions match reference bit-for-bit and catch planted faults" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xd71a5430);
    const rnd = prng.random();

    var perms: [3][256]u8 = undefined;
    for (0..256) |i| {
        perms[0][i] = @intCast(i);
        perms[1][i] = @intCast(255 - i);
        perms[2][i] = @intCast(i);
    }
    rnd.shuffle(u8, &perms[2]);

    const widths = [_]usize{ 1, 4, 8, 16, 32, 64, 128, 256 };
    for ([_]usize{ 0, 5, 64, 256, 300 }) |n| {
        const logits = try a.alloc(f32, n);
        defer a.free(logits);
        for (logits, 0..) |*v, idx| {
            v.* = switch (idx % 13) {
                0 => std.math.nan(f32),
                1 => std.math.inf(f32),
                2 => -std.math.inf(f32),
                3 => -0.0,
                4 => 0.0,
                5 => @bitCast(@as(u32, 0xFF7F_FFFF)),
                else => @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -6, 6))) * 0.5,
            };
        }
        const want = refTopk16Span(logits);
        for (widths) |sg| for (&perms) |*p| {
            const got = subgroupTopk16Span(logits, sg, p, .none);
            for (want, got) |w, g| {
                try std.testing.expectEqual(w.tok, g.tok);
                try std.testing.expectEqual(@as(u32, @bitCast(w.val)), @as(u32, @bitCast(g.val)));
            }
        };
    }

    // Merge parity across mixed values, signed zeros, duplicate tokens, and empty sentinels.
    var partials: [256]Entry = undefined;
    for (&partials, 0..) |*e, idx| {
        e.* = switch (idx % 11) {
            0 => .{ .tok = sentinel, .val = empty_score },
            1 => .{ .tok = @intCast(idx), .val = -0.0 },
            2 => .{ .tok = @intCast(idx), .val = 0.0 },
            3 => .{ .tok = 77, .val = 2.5 },
            else => .{ .tok = @intCast(idx * 3 + 1), .val = @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -4, 4))) },
        };
    }
    const want_m = refTopk16Merge(&partials);
    for (widths) |sg| for (&perms) |*p| {
        const got_m = subgroupTopk16Merge(&partials, sg, p, .none);
        for (want_m, got_m) |w, g| {
            try std.testing.expectEqual(w.tok, g.tok);
            try std.testing.expectEqual(@as(u32, @bitCast(w.val)), @as(u32, @bitCast(g.val)));
        }
    };

    // Planted negative controls: upper-subgroup drop and inverted tie-break both fail parity.
    var peak: [256]f32 = @splat(-5.0);
    peak[255] = 99.0;
    try std.testing.expectEqual(@as(u32, 255), subgroupTopk16Span(&peak, 32, &perms[0], .none)[0].tok);
    try std.testing.expect(subgroupTopk16Span(&peak, 32, &perms[0], .drop_last_subgroup)[0].tok != 255);

    var tied: [256]Entry = @splat(.{ .tok = sentinel, .val = empty_score });
    tied[10] = .{ .tok = 10, .val = 5.0 };
    tied[240] = .{ .tok = 240, .val = 5.0 };
    try std.testing.expectEqual(@as(u32, 10), subgroupTopk16Merge(&tied, 32, &perms[0], .none)[0].tok);
    try std.testing.expectEqual(@as(u32, 240), subgroupTopk16Merge(&tied, 32, &perms[0], .wrong_tie_order)[0].tok);
    try std.testing.expect(subgroupTopk16Merge(&tied, 32, &perms[0], .drop_last_subgroup)[1].tok != 240);
}
