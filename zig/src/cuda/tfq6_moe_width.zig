//! CUDA TFQ v6 experts cut by width for tensor-parallel ranks, exact on TFQ's standalone 128 x 128 tiles.
const std = @import("std");
const tfq6 = @import("tfq3_format.zig").tfq6;
const moe = @import("tfq6_moe.zig");
const flags = @import("tfq6_flags.zig");
const Driver = @import("driver.zig").Driver;
const DeviceBuffer = @import("memory.zig").DeviceBuffer;

const Lists = struct {
    words: std.ArrayList(u32) = .empty,
    scales: std.ArrayList(u16) = .empty,
    susv: std.ArrayList(u16) = .empty,

    fn deinit(l: *Lists, gpa: std.mem.Allocator) void {
        l.words.deinit(gpa);
        l.scales.deinit(gpa);
        l.susv.deinit(gpa);
    }

    fn put(comptime T: type, gpa: std.mem.Allocator, to: *std.ArrayList(T), v: []align(1) const T) !void {
        @memcpy(try to.addManyAsSlice(gpa, v.len), v);
    }

    fn at32(len: usize) !u32 {
        return std.math.cast(u32, len) orelse error.Tfq6Overflow;
    }

    /// Row blocks [r0, r0 + nr) of a matrix `nbc` column blocks wide; returns (word, scale) offsets.
    fn rows(l: *Lists, gpa: std.mem.Allocator, p: tfq6.Tfp6Shard, word_off: u64, sc_off: u32, rate_x2: u32, nbc: usize, r0: usize, nr: usize) !struct { u64, u32 } {
        const bw: usize = (try tfq6.rateSpec(rate_x2)).block128Words();
        const at: struct { u64, u32 } = .{ l.words.items.len, try at32(l.scales.items.len) };
        try put(u32, gpa, &l.words, p.weights[@as(usize, @intCast(word_off)) + r0 * nbc * bw ..][0 .. nr * nbc * bw]);
        try put(u16, gpa, &l.scales, p.scales[sc_off + r0 * nbc ..][0 .. nr * nbc]);
        return at;
    }

    /// Column blocks [c0, c0 + nc) of every one of `nbr` row blocks of a matrix `nbc` column blocks wide.
    fn cols(l: *Lists, gpa: std.mem.Allocator, p: tfq6.Tfp6Shard, word_off: u64, sc_off: u32, rate_x2: u32, nbr: usize, nbc: usize, c0: usize, nc: usize) !struct { u64, u32 } {
        const bw: usize = (try tfq6.rateSpec(rate_x2)).block128Words();
        const at: struct { u64, u32 } = .{ l.words.items.len, try at32(l.scales.items.len) };
        for (0..nbr) |br| {
            try put(u32, gpa, &l.words, p.weights[@as(usize, @intCast(word_off)) + (br * nbc + c0) * bw ..][0 .. nc * bw]);
            try put(u16, gpa, &l.scales, p.scales[sc_off + br * nbc + c0 ..][0..nc]);
        }
        return at;
    }

    fn halves(l: *Lists, gpa: std.mem.Allocator, v: []align(1) const u16) !u32 {
        const at = try at32(l.susv.items.len);
        try put(u16, gpa, &l.susv, v);
        return at;
    }
};

/// Every expert of a validated MoE shard, each cut to width [lo, lo + len) of `inter` (128-column blocks).
pub fn compact(gpa: std.mem.Allocator, p: tfq6.Tfp6Shard, experts: u32, dims: u32, inter: u32, lo: u32, len: u32) !moe.CompactedMoeSlice {
    if (len == 0 or lo % 128 != 0 or len % 128 != 0 or @as(u64, lo) + len > inter) return error.InvalidTfq6Geometry;
    const full = try moe.buildMoeMetas(gpa, p, experts, dims, inter, 0, experts);
    defer gpa.free(full);
    const a8 = try flags.uniformMoe("MoE metadata", p.metas);
    var l: Lists = .{};
    defer l.deinit(gpa);
    const metas = try gpa.alloc(tfq6.ExpertMeta, experts);
    errdefer gpa.free(metas);
    const r0: usize = lo / 128;
    const nr: usize = len / 128;
    const in_blocks: usize = dims / 128; // gate and up columns, down rows
    const out_blocks: usize = inter / 128; // gate and up rows, down columns
    for (full, metas) |em, *nm| {
        nm.* = em;
        if (em.hasGate()) {
            nm.gate_word_off, nm.gate_sc_off = try l.rows(gpa, p, em.gate_word_off, em.gate_sc_off, em.gate_rate_x2, in_blocks, r0, nr);
            if (em.flags & 1 != 0) nm.gate_su_off = try l.halves(gpa, p.su_sv[em.gate_su_off..][0..dims]);
            if (em.flags & 2 != 0) nm.gate_sv_off = try l.halves(gpa, p.su_sv[em.gate_sv_off + lo ..][0..len]);
        }
        nm.up_word_off, nm.up_sc_off = try l.rows(gpa, p, em.up_word_off, em.up_sc_off, em.up_rate_x2, in_blocks, r0, nr);
        // gate and up may share one S_u (shared groups); keep the alias
        const shared_su = em.hasGate() and em.flags & 1 != 0 and em.flags & 4 != 0 and em.gate_su_off == em.up_su_off;
        if (em.flags & 4 != 0) nm.up_su_off = if (shared_su) nm.gate_su_off else try l.halves(gpa, p.su_sv[em.up_su_off..][0..dims]);
        if (em.flags & 8 != 0) nm.up_sv_off = try l.halves(gpa, p.su_sv[em.up_sv_off + lo ..][0..len]);
        nm.down_word_off, nm.down_sc_off = try l.cols(gpa, p, em.down_word_off, em.down_sc_off, em.down_rate_x2, in_blocks, out_blocks, r0, nr);
        if (em.flags & 16 != 0) nm.down_su_off = try l.halves(gpa, p.su_sv[em.down_su_off + lo ..][0..len]);
        if (em.flags & 32 != 0) nm.down_sv_off = try l.halves(gpa, p.su_sv[em.down_sv_off..][0..dims]);
    }
    const words = try gpa.dupe(u8, std.mem.sliceAsBytes(l.words.items));
    errdefer gpa.free(words);
    const scales = try gpa.dupe(u8, std.mem.sliceAsBytes(l.scales.items));
    errdefer gpa.free(scales);
    const su_sv = try gpa.dupe(u8, std.mem.sliceAsBytes(l.susv.items));
    return .{ .words = words, .scales = scales, .su_sv = su_sv, .metas = metas, .has_gate = full[0].hasGate(), .prefers_a8 = a8 };
}

/// Upload one layer's shard bytes cut to width [lo, lo + len): the rank holds every expert, `len` wide.
pub fn upload(gpa: std.mem.Allocator, d: *const Driver, path: []const u8, bytes: []const u8, experts: u32, dims: u32, inter: u32, lo: u32, len: u32) !moe.OwnedMoeLayer {
    const p = try tfq6.validateTfp6Shard(bytes);
    const has_gate = try moe.shardHasGate(p, experts);
    try flags.validateMoeBackend(path, p.metas, try flags.uniformMoe(path, p.metas), has_gate, experts);
    var c = try compact(gpa, p, experts, dims, inter, lo, len);
    defer c.deinit(gpa);
    var w = try DeviceBuffer.fromHost(d, c.words);
    errdefer w.free();
    var sc = try DeviceBuffer.fromHost(d, c.scales);
    errdefer sc.free();
    var susv: ?DeviceBuffer = if (c.su_sv.len > 0) try DeviceBuffer.fromHost(d, c.su_sv) else null;
    errdefer if (susv) |*b| b.free();
    var m = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(c.metas));
    errdefer m.free();
    return .{
        .layer = .{
            .words = w.ptr,
            .scales = sc.ptr,
            .su_sv = if (susv) |b| b.ptr else 0,
            .metas = m.ptr,
            .dims = dims,
            .inter = len,
            .experts = experts,
            .total_experts = experts,
            .has_gate = c.has_gate,
            .prefers_a8 = c.prefers_a8,
        },
        .words = w,
        .scales = sc,
        .su_sv = susv,
        .metas = m,
        .bytes = w.len + sc.len + (if (susv) |b| b.len else 0) + m.len,
    };
}
