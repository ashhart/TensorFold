//! Lane packs: words tiled, scale pairs group-major, and one run per bit width when a fused stack mixes widths.
const std = @import("std");
const st = @import("../../core/safetensors.zig");
const affine = @import("affine.zig");
const pio = @import("pack_io.zig");
const widen = @import("pack_widen.zig");

/// Which of a quantized linear's three tensors.
pub const Part = enum { weight, scales, biases };

/// A checkpoint quantized linear's three tensors with its verified affine spec.
pub const Q = struct {
    w: st.Tensor,
    s: st.Tensor,
    b: st.Tensor,
    rows: usize,
    k: usize,
    kw: usize,
    spec: affine.Spec,

    pub fn part(r: Q, comptime which: Part) []const u8 {
        return switch (which) {
            .weight => r.w.bytes,
            .scales => r.s.bytes,
            .biases => r.b.bytes,
        };
    }
};

fn tileWeightFixed(comptime w: usize, out_words: []align(1) u32, words: []align(1) const u32, rows: usize, kw: usize, nt: usize) void {
    const groups = kw / w;
    // Process 8 groups per strip so write streams fit within 8-way L1d associativity without aliasing.
    const g_blk: usize = 8;
    for (0..rows / nt) |t| {
        var g0: usize = 0;
        while (g0 < groups) : (g0 += g_blk) {
            const g1 = @min(g0 + g_blk, groups);
            for (0..nt) |j| {
                const src_row = (t * nt + j) * kw;
                for (g0..g1) |g| {
                    const dst_off = ((t * groups + g) * nt + j) * w;
                    out_words[dst_off..][0..w].* = words[src_row + g * w ..][0..w].*;
                }
            }
        }
    }
}

fn tileWeightInto(out_words: []align(1) u32, words: []align(1) const u32, rows: usize, kw: usize, nt: usize, w: usize) void {
    switch (w) {
        inline 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32 => |cw| {
            tileWeightFixed(cw, out_words, words, rows, kw, nt);
            return;
        },
        else => {},
    }
    const groups = kw / w;
    const g_blk: usize = 8;
    for (0..rows / nt) |t| {
        var g0: usize = 0;
        while (g0 < groups) : (g0 += g_blk) {
            const g1 = @min(g0 + g_blk, groups);
            for (0..nt) |j| {
                const src_row = (t * nt + j) * kw;
                for (g0..g1) |g| {
                    const dst_off = ((t * groups + g) * nt + j) * w;
                    @memcpy(out_words[dst_off..][0..w], words[src_row + g * w ..][0..w]);
                }
            }
        }
    }
}

/// The lane pipeline's word permutation: rows tiled nt at a time, a group's words innermost (lane_qmm.tile_weight).
pub fn tileWeight(gpa: std.mem.Allocator, flat: []const u8, rows: usize, kw: usize, nt: usize, w: usize) ![]u8 {
    const words = std.mem.bytesAsSlice(u32, flat);
    const out = try gpa.alloc(u8, flat.len);
    errdefer gpa.free(out);
    const out_words = std.mem.bytesAsSlice(u32, out);
    tileWeightInto(out_words, words, rows, kw, nt, w);
    return out;
}

const V4U16 = @Vector(4, u16);
const V4U32 = @Vector(4, u32);

inline fn interleavePair4(sv: V4U16, bv: V4U16) V4U32 {
    return @bitCast(@shuffle(u16, sv, bv, [8]i32{ 0, -1, 1, -2, 2, -3, 3, -4 }));
}

inline fn transpose4x4U32(r0: V4U32, r1: V4U32, r2: V4U32, r3: V4U32) [4]V4U32 {
    const t0 = @shuffle(u32, r0, r1, [4]i32{ 0, -1, 1, -2 });
    const t1 = @shuffle(u32, r0, r1, [4]i32{ 2, -3, 3, -4 });
    const t2 = @shuffle(u32, r2, r3, [4]i32{ 0, -1, 1, -2 });
    const t3 = @shuffle(u32, r2, r3, [4]i32{ 2, -3, 3, -4 });
    return .{
        @shuffle(u32, t0, t2, [4]i32{ 0, 1, -1, -2 }),
        @shuffle(u32, t0, t2, [4]i32{ 2, 3, -3, -4 }),
        @shuffle(u32, t1, t3, [4]i32{ 0, 1, -1, -2 }),
        @shuffle(u32, t1, t3, [4]i32{ 2, 3, -3, -4 }),
    };
}

/// (K/GS, N, 2) bf16 (scale, bias) pairs, group-major, over a row-concatenated stack (lane_qmm.pack_scales).
pub fn packScales(gpa: std.mem.Allocator, members: []const Q) ![]u8 {
    var rows: usize = 0;
    for (members) |m| rows += m.rows;
    const kg = members[0].s.dim(1);
    const out = try gpa.alloc(u8, kg * rows * 4);
    errdefer gpa.free(out);
    const out32 = std.mem.bytesAsSlice(u32, out);
    const out16 = std.mem.bytesAsSlice(u16, out);
    var at: usize = 0;
    for (members) |m| {
        const s16 = std.mem.bytesAsSlice(u16, m.part(.scales));
        const b16 = std.mem.bytesAsSlice(u16, m.part(.biases));
        // Keep g0 outer so each 4-group strip writes sequentially along rows without dTLB thrashing.
        var g0: usize = 0;
        while (g0 + 4 <= kg) : (g0 += 4) {
            var j0: usize = 0;
            while (j0 + 4 <= m.rows) : (j0 += 4) {
                const p0 = interleavePair4(s16[(j0 + 0) * kg + g0 ..][0..4].*, b16[(j0 + 0) * kg + g0 ..][0..4].*);
                const p1 = interleavePair4(s16[(j0 + 1) * kg + g0 ..][0..4].*, b16[(j0 + 1) * kg + g0 ..][0..4].*);
                const p2 = interleavePair4(s16[(j0 + 2) * kg + g0 ..][0..4].*, b16[(j0 + 2) * kg + g0 ..][0..4].*);
                const p3 = interleavePair4(s16[(j0 + 3) * kg + g0 ..][0..4].*, b16[(j0 + 3) * kg + g0 ..][0..4].*);
                const tr = transpose4x4U32(p0, p1, p2, p3);
                inline for (0..4) |k| out32[(g0 + k) * rows + at + j0 ..][0..4].* = tr[k];
            }
            for (j0..m.rows) |j| {
                inline for (0..4) |k| {
                    const dst_off = ((g0 + k) * rows + at + j) * 2;
                    out16[dst_off] = s16[j * kg + g0 + k];
                    out16[dst_off + 1] = b16[j * kg + g0 + k];
                }
            }
        }
        for (g0..kg) |g| {
            for (0..m.rows) |j| {
                const dst_off = (g * rows + at + j) * 2;
                out16[dst_off] = s16[j * kg + g];
                out16[dst_off + 1] = b16[j * kg + g];
            }
        }
        at += m.rows;
    }
    return out;
}

/// Row-concatenated members in the checkpoint's own MLX layout: a pure byte move per member.
pub fn concatPart(gpa: std.mem.Allocator, members: []const Q, comptime part: Part) ![]u8 {
    var n: usize = 0;
    for (members) |m| n += m.part(part).len;
    const out = try gpa.alloc(u8, n);
    errdefer gpa.free(out);
    var at: usize = 0;
    for (members) |m| {
        @memcpy(out[at..][0..m.part(part).len], m.part(part));
        at += m.part(part).len;
    }
    return out;
}

/// One bit width's members, in member order, at their smallest group: one product, as decode.py's `_stacked`.
pub const Run = struct { bits: u8, group: usize, members: u16, rows: usize };

/// Runs by bit width in first-seen order, adjacent or not, so split_k(N, K) sees 0.6.6's N; group 128 reads as 64.
pub fn runsOf(specs: []const affine.Spec, rows: []const usize, out: []Run) ![]Run {
    if (specs.len == 0 or specs.len != rows.len) return error.EmptyLaneStack;
    if (specs.len > 16) return error.TooManyLaneMembers;
    var n: usize = 0;
    for (specs, rows, 0..) |s, r, i| {
        const bit = @as(u16, 1) << @intCast(i);
        for (out[0..n]) |*run| {
            if (run.bits != s.bits) continue;
            run.members |= bit;
            run.rows += r;
            run.group = @min(run.group, s.group);
            break;
        } else {
            if (n == out.len) return error.TooManyLaneRuns;
            out[n] = .{ .bits = s.bits, .group = s.group, .members = bit, .rows = r };
            n += 1;
        }
    }
    for (out[0..n]) |*run| run.group = @min(run.group, 64);
    return out[0..n];
}

/// Whether a run of `rows` columns is tiled: 32 at a time when they divide, else MLX's layout (decode.py's `nt`).
pub fn tiled(rows: usize) bool {
    return rows % 32 == 0;
}

fn tileMembersDirect(gpa: std.mem.Allocator, members: []const Q, total_rows: usize, kw: usize, w: usize) ![]u8 {
    const out = try gpa.alloc(u8, total_rows * kw * 4);
    errdefer gpa.free(out);
    const out_words = std.mem.bytesAsSlice(u32, out);
    var row_off: usize = 0;
    for (members) |m| {
        const m_words = std.mem.bytesAsSlice(u32, m.part(.weight));
        tileWeightInto(out_words[row_off * kw ..][0 .. m.rows * kw], m_words, m.rows, kw, 32, w);
        row_off += m.rows;
    }
    return out;
}

/// One width's `.wq` (tiled, or MLX's layout when ragged) and `.sbt` group-major pairs (decode.py's lane pipeline).
fn putRun(out: *pio.Out, gpa: std.mem.Allocator, name: []const u8, members: []const Q) !void {
    var rows: usize = 0;
    var all_tiled = true;
    for (members) |m| {
        rows += m.rows;
        if (!tiled(m.rows)) all_tiled = false;
    }
    const spec = members[0].spec;
    if (rows % 4 != 0) return error.LaneRowsNotFours; // lane_matmul's column pairs and scale pairs
    const w = spec.group * spec.bits / 32;
    const a = out.arena.allocator();
    const wq_name = try std.fmt.allocPrint(a, "{s}.wq", .{name});
    const sbt_name = try std.fmt.allocPrint(a, "{s}.sbt", .{name});
    const wq_blob = if (!tiled(rows))
        try concatPart(gpa, members, .weight)
    else if (all_tiled)
        try tileMembersDirect(gpa, members, rows, members[0].kw, w)
    else blk: {
        const flat = try concatPart(gpa, members, .weight);
        defer gpa.free(flat);
        break :blk try tileWeight(gpa, flat, rows, members[0].kw, 32, w);
    };
    // put owns each blob from the call on, failing or not
    try out.put(wq_name, "U32", &.{ rows, members[0].kw }, wq_blob);
    try out.put(sbt_name, "BF16", &.{ members[0].s.dim(1), rows, 2 }, try packScales(gpa, members));
}

/// A lane projection; any width but 6/32 adds a `.runs` table, and several widths `.rN` per run and `.members`.
pub fn putLane(out: *pio.Out, gpa: std.mem.Allocator, name: []const u8, given: []const Q) !void {
    putStack(out, gpa, name, given) catch |e| {
        std.log.warn("lane {s}: {s}", .{ name, @errorName(e) }); // the pack refusal names its lane
        return e;
    };
}

fn putStack(out: *pio.Out, gpa: std.mem.Allocator, name: []const u8, given: []const Q) !void {
    var specs: [16]affine.Spec = undefined;
    var rows: [16]usize = undefined;
    if (given.len > specs.len) return error.TooManyLaneRuns;
    for (given, 0..) |m, i| {
        specs[i] = m.spec;
        rows[i] = m.rows;
    }
    var buf: [8]Run = undefined;
    const runs = try runsOf(specs[0..given.len], rows[0..given.len], &buf);
    const a = out.arena.allocator();
    var scratch = std.heap.ArenaAllocator.init(gpa);
    defer scratch.deinit();
    const work = scratch.allocator();
    var place: [16][3]u32 = undefined; // run, row within the run, row within the fused output
    var fused: u32 = 0;
    for (runs, 0..) |r, ri| {
        var storage: [16]Q = undefined;
        var count: usize = 0;
        var at: u32 = 0;
        for (given, 0..) |m, i| {
            if ((r.members >> @intCast(i)) & 1 == 0) continue;
            storage[count] = try widen.regroup(work, m, r.group);
            count += 1;
            place[i] = .{ @intCast(ri), at, 0 };
            at += @intCast(m.rows);
        }
        const run_name = if (runs.len == 1) name else try std.fmt.allocPrint(a, "{s}.r{d}", .{ name, ri });
        try putRun(out, gpa, run_name, storage[0..count]);
    }
    // the uniform packs keep their bytes
    if (runs.len == 1 and runs[0].bits == 6 and runs[0].group == 32 and tiled(runs[0].rows)) return;
    const runs_name = try std.fmt.allocPrint(a, "{s}.runs", .{name});
    const table = try gpa.alloc(u32, runs.len * 3);
    for (runs, 0..) |r, i| table[i * 3 ..][0..3].* = .{ r.bits, @intCast(r.group), @intCast(r.rows) };
    try out.put(runs_name, "U32", &.{ runs.len, 3 }, table);
    if (runs.len == 1) return;
    for (given, 0..) |m, i| {
        place[i][2] = fused;
        fused += @intCast(m.rows);
    }
    const members_name = try std.fmt.allocPrint(a, "{s}.members", .{name});
    const members = try gpa.alloc(u32, given.len * 3);
    for (place[0..given.len], 0..) |p, i| members[i * 3 ..][0..3].* = p;
    try out.put(members_name, "U32", &.{ given.len, 3 }, members);
}

test "tileWeight and packScales match scalar reference across aligned, ragged, and multi-member shapes" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xF1A5_1A4E);
    const rng = prng.random();
    for ([_]usize{ 2, 6, 7, 12 }) |w| {
        const rows: usize = 64;
        const groups: usize = 21;
        const kw = groups * w;
        const flat = try gpa.alloc(u8, rows * kw * 4);
        defer gpa.free(flat);
        rng.bytes(flat);
        const got = try tileWeight(gpa, flat, rows, kw, 32, w);
        defer gpa.free(got);
        const src_w = std.mem.bytesAsSlice(u32, flat);
        const got_w = std.mem.bytesAsSlice(u32, got);
        for (0..rows / 32) |t| for (0..groups) |g| for (0..32) |j| for (0..w) |c| {
            try std.testing.expectEqual(src_w[(t * 32 + j) * kw + g * w + c], got_w[((t * groups + g) * 32 + j) * w + c]);
        };
    }
    for ([_]struct { r0: usize, r1: usize, kg: usize }{
        .{ .r0 = 16, .r1 = 16, .kg = 16 },
        .{ .r0 = 13, .r1 = 11, .kg = 19 },
        .{ .r0 = 5, .r1 = 7, .kg = 5 },
    }) |cfg| {
        const s0 = try gpa.alloc(u8, cfg.r0 * cfg.kg * 2);
        defer gpa.free(s0);
        const b0 = try gpa.alloc(u8, cfg.r0 * cfg.kg * 2);
        defer gpa.free(b0);
        const s1 = try gpa.alloc(u8, cfg.r1 * cfg.kg * 2);
        defer gpa.free(s1);
        const b1 = try gpa.alloc(u8, cfg.r1 * cfg.kg * 2);
        defer gpa.free(b1);
        rng.bytes(s0);
        rng.bytes(b0);
        rng.bytes(s1);
        rng.bytes(b1);
        const sp = try affine.Spec.init(4, 32);
        const members = [_]Q{
            .{ .w = .{ .dtype = .u32, .rank = 2, .shape = .{ cfg.r0, 4, 0, 0, 0 }, .bytes = &.{} }, .s = .{ .dtype = .bf16, .rank = 2, .shape = .{ cfg.r0, cfg.kg, 0, 0, 0 }, .bytes = s0 }, .b = .{ .dtype = .bf16, .rank = 2, .shape = .{ cfg.r0, cfg.kg, 0, 0, 0 }, .bytes = b0 }, .rows = cfg.r0, .k = cfg.kg * 32, .kw = 4, .spec = sp },
            .{ .w = .{ .dtype = .u32, .rank = 2, .shape = .{ cfg.r1, 4, 0, 0, 0 }, .bytes = &.{} }, .s = .{ .dtype = .bf16, .rank = 2, .shape = .{ cfg.r1, cfg.kg, 0, 0, 0 }, .bytes = s1 }, .b = .{ .dtype = .bf16, .rank = 2, .shape = .{ cfg.r1, cfg.kg, 0, 0, 0 }, .bytes = b1 }, .rows = cfg.r1, .k = cfg.kg * 32, .kw = 4, .spec = sp },
        };
        const got = try packScales(gpa, &members);
        defer gpa.free(got);
        const got16 = std.mem.bytesAsSlice(u16, got);
        const total = cfg.r0 + cfg.r1;
        var at: usize = 0;
        for (members) |m| {
            const ms = std.mem.bytesAsSlice(u16, m.s.bytes);
            const mb = std.mem.bytesAsSlice(u16, m.b.bytes);
            for (0..cfg.kg) |g| for (0..m.rows) |j| {
                try std.testing.expectEqual(ms[j * cfg.kg + g], got16[(g * total + at + j) * 2]);
                try std.testing.expectEqual(mb[j * cfg.kg + g], got16[(g * total + at + j) * 2 + 1]);
            };
            at += m.rows;
        }
    }
}

test {
    _ = @import("pack_lane_test.zig");
}
