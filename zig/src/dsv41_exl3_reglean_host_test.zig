//! Metal-free bit oracle for DeepSeek-V4.1's register-lean routed EXL3 slots (experts_exl3_lean.metal).
const std = @import("std");
const fmt = @import("core").exl3_format;
const decode = @import("exl3_proj").exl3_projection_decode;
const row = @import("exl3_proj").exl3_projection_row_ref;
const ref = @import("families/deepseek_v41/metal/experts_exl3_ref.zig");

test {
    _ = @import("families/deepseek_v41/metal/exl3_reglean.zig");
}

/// tf_x3_map: one tile row's word, bit offset and next word, made when used.
fn mapOne(col: u32, r: u32, halves: u32) u32 {
    const ring = 128 * halves;
    const p = 8 * (4 * (col % 8) + (r % 8) / 2) + 4 * (col / 8) + 2 * (r / 8) + r % 2;
    const end = ((p + 1) * halves - (if (halves & 1 != 0) (p + 1) & 1 else @as(u32, 0))) / 2;
    const start = (end + ring - 16) % ring;
    const wi = start / 32;
    const next = if (wi + 1 == 4 * halves) 0 else wi + 1;
    return wi | ((start % 32) << 6) | (next << 11);
}

fn word(tile: []const i16, i: usize) u32 {
    return @as(u32, @as(u16, @bitCast(tile[2 * i]))) | (@as(u32, @as(u16, @bitCast(tile[2 * i + 1]))) << 16);
}

/// tf_exl3_mapped_state: the two-word extraction at a map.
fn mappedState(tile: []const i16, map: u32) u16 {
    const wi = map & 63;
    const off = (map >> 6) & 31;
    const lo = word(tile, wi);
    const hi = word(tile, map >> 11);
    const carry: u32 = (hi >> @intCast((32 - off) & 31)) & (0 -% @as(u32, @intFromBool(off != 0)));
    return @truncate(((lo << @intCast(off)) | carry) >> 16);
}

/// A planted control's wrong step: the map of the next tile row, or one row's chain folded into the next.
const Fault = enum { none, next_map, shared_chain };

/// Host model of tf_x3_lean_pass: NW matrices, RP rows, a map made per step, each output's own TwoSum chain.
fn leanPass(comptime nw: usize, comptime rp: usize, fault: Fault, m: [nw]ref.Matrix, x: []const f16, pairs: usize, rows: [rp]u32, col: u32, nb: usize, out: []f32, k: usize, n: usize) void {
    var high: [nw][rp]f32 = @splat(@splat(0));
    var low: [nw][rp]f32 = @splat(@splat(0));
    for (0..k / 16) |kb| for (0..16) |t| for (0..nw) |v| {
        const words = m[v].width.tileWords();
        const tile = m[v].trellis[(kb * (n / 16) + nb / 16) * words ..][0..words];
        const r_map: u32 = if (fault == .next_map) @intCast((t + 1) % 16) else @intCast(t);
        const w: f32 = decode.value(m[v].book, mappedState(tile, mapOne(col, r_map, m[v].width.halves)));
        for (0..rp) |r| {
            const product = @as(f32, x[(v * pairs + rows[r]) * k + kb * 16 + t]) * w;
            const at = if (fault == .shared_chain) 0 else r;
            const next = high[v][at] + product;
            const part = next - high[v][at];
            low[v][at] += (high[v][at] - (next - part)) + (product - part);
            high[v][at] = next;
        }
    };
    for (0..nw) |v| for (0..rp) |r| {
        out[(v * pairs + rows[r]) * n + nb + col] = high[v][r] + low[v][r];
    };
}

/// tf_x3_lean_slots' schedule for one column: the slot's rows two at a time, then one.
fn leanSlot(comptime nw: usize, fault: Fault, m: [nw]ref.Matrix, x: []const f16, pairs: usize, rows: []const u32, col: u32, nb: usize, out: []f32, k: usize, n: usize) void {
    var r0: usize = 0;
    while (r0 < rows.len) {
        if (rows.len - r0 >= 2) {
            leanPass(nw, 2, fault, m, x, pairs, rows[r0..][0..2].*, col, nb, out, k, n);
            r0 += 2;
        } else {
            leanPass(nw, 1, fault, m, x, pairs, .{rows[r0]}, col, nb, out, k, n);
            r0 += 1;
        }
    }
}

/// Whether the lean slot's sums equal the serial dot's bits for every selected row, matrix and column.
fn agrees(comptime nw: usize, fault: Fault, book: fmt.Codebook, halves: u16, k: usize, n: usize, count: usize, seed: u64) !bool {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const pairs = 9;
    const order = [9]u32{ 8, 0, 6, 2, 7, 1, 4, 3, 5 };
    const rows = order[0..count];
    var m: [nw]ref.Matrix = undefined;
    var words: [nw][]i16 = undefined;
    var made: usize = 0;
    defer for (words[0..made]) |w| a.free(w);
    for (0..nw) |v| {
        const vbook: fmt.Codebook = if (v == 0) book else if (book == .mul1) .inst3 else .mul1;
        const vhalves: u16 = if (v == 0) halves else if (vbook == .mul1) 5 else 6;
        words[v] = try a.alloc(i16, k / 16 * (n / 16) * @as(usize, vhalves) * 8);
        made += 1;
        for (words[v]) |*w| w.* = rng.int(i16);
        m[v] = .{ .width = .{ .halves = vhalves }, .book = vbook, .trellis = words[v], .su = &.{}, .sv = &.{} };
    }
    const x = try a.alloc(f16, nw * pairs * k);
    defer a.free(x);
    for (x) |*v| {
        var bits = rng.int(u16);
        if (bits & 0x7c00 == 0x7c00) bits = 0x3c00;
        v.* = @bitCast(bits);
    }
    for (0..nw * pairs) |r| for ([_]u16{ 0x0000, 0x8000, 0x0001, 0x8001, 0x7bff, 0x3555 }, 0..) |bits, i| {
        x[r * k + (i * 23) % k] = @bitCast(bits);
    };
    const got = try a.alloc(f32, nw * pairs * n);
    defer a.free(got);
    const want = try a.alloc(f32, got.len);
    defer a.free(want);
    @memset(got, @bitCast(@as(u32, 0x7fc12345)));
    @memcpy(want, got);
    for (0..n / 16) |tn| for (0..16) |col| leanSlot(nw, fault, m, x, pairs, rows, @intCast(col), tn * 16, got, k, n);
    for (0..nw) |v| for (rows) |r| {
        const at = (v * pairs + r) * n;
        row.dot(m[v].width, m[v].book, m[v].trellis, n / 16, x[(v * pairs + r) * k ..][0..k], 0, want[at..][0..n]);
    };
    return std.mem.eql(u8, std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(want));
}

test "dsv41 exl3 reglean: a map made when used equals the scalar decoder's state at every row, column and width" {
    var prng = std.Random.DefaultPrng.init(0x4c45414e);
    var tile: [128]i16 = undefined;
    for (&tile) |*v| v.* = prng.random().int(i16);
    for (2..17) |halves| {
        const words = @as(usize, halves) * 8;
        for (0..16) |col| for (0..16) |r| {
            const p = 8 * (4 * (col % 8) + (r % 8) / 2) + 4 * (col / 8) + 2 * (r / 8) + r % 2;
            const want = decode.state(.{ .halves = @intCast(halves) }, tile[0..words], @intCast(p));
            try std.testing.expectEqual(want, mappedState(tile[0..words], mapOne(@intCast(col), @intCast(r), @intCast(halves))));
        };
    }
}

test "dsv41 exl3 reglean: lean slots (2 then 1 rows, no map table) give the serial dot's bits" {
    const forms = [_]struct { fmt.Codebook, u16 }{ .{ .inst3, 4 }, .{ .mcg, 4 }, .{ .mul1, 5 }, .{ .mul1, 8 } };
    for (forms, 0..) |form, fi| for ([_]usize{ 128, 256 }) |k| for ([_]usize{ 1, 2, 5, 9 }) |count| {
        const seed = 0x5245474c + fi * 131 + k + count * 7;
        try std.testing.expect(try agrees(1, .none, form[0], form[1], k, 128, count, seed));
        try std.testing.expect(try agrees(2, .none, form[0], form[1], k, 128, count, seed + 1));
    };
}

test "dsv41 exl3 reglean planted controls: the next row's map or a shared chain disagree with the serial dot" {
    try std.testing.expect(!try agrees(2, .next_map, .mul1, 5, 128, 128, 5, 0x4e455854));
    try std.testing.expect(!try agrees(1, .shared_chain, .inst3, 4, 128, 128, 5, 0x53484152));
}
