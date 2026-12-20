//! DeepSeek V4.1 CSA2 sparse attention on pure Metal 3.2 simdgroup_matrix (M1-M5, zero Metal 4 dependency).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const head_dim: u32 = 512;
pub const window: u32 = 128;
pub const max_selected: u32 = 512;
pub const heads_per_group: u32 = 8;
pub const threads: u32 = 128;
pub const merge_threads: u32 = 32;
pub const part_stride: u32 = 514;
pub const max_splits: u32 = 8;
pub const max_row_splits: u32 = 64;
pub const tg_memory: u32 = 10192;

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Call = struct { rows: u32, heads: u32, out: Out = .bf16 };
pub const Bind = struct { q: Ref, w: Ref, c: Ref, i: Ref, m: Ref, sk: Ref, cs: Ref, o: Ref };

const Args = extern struct { rows: u32, heads: u32, scale: f32, splits: u32 = 1 };

const single_names = [_][:0]const u8{ "tf_dsv41_attn_sgmm_f32", "tf_dsv41_attn_sgmm_bf16" };
const merge_names = [_][:0]const u8{ "tf_dsv41_attn_sgmm_merge_f32", "tf_dsv41_attn_sgmm_merge_bf16" };

pub const Pipelines = struct {
    single: [2]mtl.Pipeline,
    segs: mtl.Pipeline,
    part: mtl.Pipeline,
    part_segs: mtl.Pipeline,
    merge: [2]mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.csa2_sgmm);
    }

    /// Compile the SGMM attention pipelines from `text` (used by contract controls).
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        for (single_names, 0..) |name, i| p.single[i] = try mtl.Pipeline.init(device, lib, name, false);
        p.segs = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_sgmm_segs_bf16", false);
        p.part = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_sgmm_part", false);
        p.part_segs = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_sgmm_part_segs", false);
        for (merge_names, 0..) |name, i| p.merge[i] = try mtl.Pipeline.init(device, lib, name, false);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.single) |x| x.deinit();
        p.segs.deinit();
        p.part.deinit();
        p.part_segs.deinit();
        for (p.merge) |x| x.deinit();
    }
};

pub fn check(c: Call) !void {
    if (c.rows == 0 or c.heads == 0) return error.BadAttnShape;
}

/// The softmax scale, head_dim^-0.5 in fp32.
pub fn scale() f32 {
    return 1.0 / @sqrt(@as(f32, head_dim));
}

/// Launch form for a decode: `max_splits` groups a row at few rows, else 1; a row's bytes are the same in both.
pub fn splitsOf(rows: u32, max_keys: u32) u32 {
    if (max_keys <= window or rows * max_splits > max_row_splits) return 1;
    return max_splits;
}

/// Bytes needed in the Split-K partials buffer for `rows` rows of `heads` heads.
pub fn partBytesFor(rows: u32, heads: u32) usize {
    return @as(usize, rows) * max_splits * heads * part_stride * 4;
}

/// Bytes reserved in decode scratch for Split-K partials (`rows * max_splits <= max_row_splits`).
pub fn scratchBytes(heads: u32) usize {
    return @as(usize, max_row_splits) * heads * part_stride * 4;
}

fn headGroups(heads: u32) u32 {
    return (heads + heads_per_group - 1) / heads_per_group;
}

fn bindSingle(e: mtl.ComputeEncoder, b: Bind, c: Call) void {
    const refs = [_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, b.o };
    for (refs, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = 1 }, 8);
}

/// Single-pass SGMM attention (decode or prompt, ring or linear window, zero scratch buffer), any row count.
pub fn encodeSingle(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    try check(c);
    e.setPipeline(p.single[@backingInt(c.out)]);
    bindSingle(e, b, c);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups(c.heads), 1), mtl.Size.of(threads, 1, 1));
}

/// Single-pass multi-slot SGMM decode (bf16 out, zero scratch buffer).
pub fn encodeSingleSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    e.setPipeline(p.segs);
    bindSingle(e, b, c);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups(c.heads), 1), mtl.Size.of(threads, 1, 1));
}

/// Two-stage Split-K SGMM attention, byte-equal to `encodeSingle` (`parts` sized for `partBytesFor`).
pub fn encodeSplit(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, c: Call) !void {
    try check(c);
    const args = Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = max_splits };
    e.setPipeline(p.part);
    for ([_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, parts }, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(args, 8);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups(c.heads), max_splits), mtl.Size.of(threads, 1, 1));
    e.barrier();
    encodeMerge(p, e, parts, b.m, b.sk, b.cs, b.o, c, args);
}

/// Two-stage Split-K multi-slot SGMM decode (bf16 out), byte-equal to `encodeSingleSegs`.
pub fn encodeSplitSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, segs: Ref, slots: Ref, c: Call) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    const args = Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = max_splits };
    e.setPipeline(p.part_segs);
    for ([_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, parts }, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(args, 8);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups(c.heads), max_splits), mtl.Size.of(threads, 1, 1));
    e.barrier();
    encodeMerge(p, e, parts, b.m, b.sk, b.cs, b.o, c, args);
}

fn encodeMerge(p: *const Pipelines, e: mtl.ComputeEncoder, parts: Ref, m: Ref, sk: Ref, cs: Ref, o: Ref, c: Call, args: Args) void {
    e.setPipeline(p.merge[@backingInt(c.out)]);
    for ([_]Ref{ parts, m, sk, cs, o }, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(args, 5);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads, 4), mtl.Size.of(merge_threads, 1, 1));
}

/// Auto-dispatched decode: Split-K when `splitsOf` says so, else single-pass, with the same bytes.
pub fn encodeDecode(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, c: Call, max_keys: u32) !void {
    if (splitsOf(c.rows, max_keys) > 1) return encodeSplit(p, e, b, parts, c);
    return encodeSingle(p, e, b, c);
}

/// Auto-dispatched multi-slot decode: Split-K when `splitsOf` says so, else single-pass, with the same bytes.
pub fn encodeDecodeSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, segs: Ref, slots: Ref, c: Call, max_keys: u32) !void {
    if (splitsOf(c.rows, max_keys) > 1) return encodeSplitSegs(p, e, b, parts, segs, slots, c);
    return encodeSingleSegs(p, e, b, segs, slots, c);
}

test "csa2 sgmm launch form stays inside the decode partials budget" {
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 16 }) |rows| {
        const sp = splitsOf(rows, 512);
        try std.testing.expect(sp == 1 or sp == max_splits);
        try std.testing.expect(sp == 1 or rows * sp <= max_row_splits);
        try std.testing.expectEqual(sp > 1, rows <= 8);
        try std.testing.expectEqual(@as(u32, 1), splitsOf(rows, 0));
        try std.testing.expectEqual(@as(u32, 1), splitsOf(rows, window));
    }
}
