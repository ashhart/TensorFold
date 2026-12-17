//! DeepSeek V4.1 CSA2 sparse attention on pure Metal 3.2 simdgroup_matrix (M1-M5, zero Metal 4 dependency).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const head_dim: u32 = 512;
pub const window: u32 = 128;
pub const max_selected: u32 = 512;
pub const heads_per_group: u32 = 8;
pub const nax_heads_per_group: u32 = 16;
pub const threads: u32 = 128;
pub const merge_threads: u32 = 32;
pub const part_stride: u32 = 514;
pub const max_splits: u32 = 8;
pub const max_row_splits: u32 = 128;
pub const tg_memory: u32 = 10192;

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Call = struct { rows: u32, heads: u32, out: Out = .bf16 };
pub const Bind = struct { q: Ref, w: Ref, c: Ref, i: Ref, m: Ref, sk: Ref, cs: Ref, o: Ref };

const Args = extern struct { rows: u32, heads: u32, scale: f32, splits: u32 = 1 };

const single_names = [_][:0]const u8{ "tf_dsv41_attn_sgmm_f32", "tf_dsv41_attn_sgmm_bf16" };
const nax_single_names = [_][:0]const u8{ "tf_dsv41_attn_nax_f32", "tf_dsv41_attn_nax_bf16" };
const merge_names = [_][:0]const u8{ "tf_dsv41_attn_sgmm_merge_f32", "tf_dsv41_attn_sgmm_merge_bf16" };

pub const NaxPipes = struct {
    single: [2]mtl.Pipeline,
    actq: mtl.Pipeline,
    segs: mtl.Pipeline,
    part: mtl.Pipeline,
    part_segs: mtl.Pipeline,

    pub fn load(device: mtl.Device) !NaxPipes {
        const lib = try mtl.Library.fromSource(device, sources.dsv41.csa2_sgmm_nax, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var n: NaxPipes = undefined;
        for (nax_single_names, 0..) |name, i| n.single[i] = try mtl.Pipeline.init(device, lib, name, false);
        n.actq = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nax_actq_bf16", false);
        n.segs = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nax_segs_bf16", false);
        n.part = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nax_part", false);
        n.part_segs = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nax_part_segs", false);
        return n;
    }

    pub fn deinit(n: *NaxPipes) void {
        for (n.single) |x| x.deinit();
        n.actq.deinit();
        n.segs.deinit();
        n.part.deinit();
        n.part_segs.deinit();
    }
};

pub const Pipelines = struct {
    single: [2]mtl.Pipeline,
    segs: mtl.Pipeline,
    part: mtl.Pipeline,
    part_segs: mtl.Pipeline,
    merge: [2]mtl.Pipeline,
    nax: ?NaxPipes = null,

    pub fn load(device: mtl.Device) !Pipelines {
        var p = try loadSource(device, sources.dsv41.csa2_sgmm);
        errdefer p.deinit();
        if (device.hasMetal4()) p.nax = NaxPipes.load(device) catch null;
        return p;
    }

    /// Compile the SGMM attention pipelines from `text` (used by contract controls).
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        p.nax = null;
        for (single_names, 0..) |name, i| p.single[i] = try mtl.Pipeline.init(device, lib, name, false);
        p.segs = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_sgmm_segs_bf16", false);
        p.part = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_sgmm_part", false);
        p.part_segs = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_sgmm_part_segs", false);
        for (merge_names, 0..) |name, i| p.merge[i] = try mtl.Pipeline.init(device, lib, name, false);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        if (p.nax) |*n| n.deinit();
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

/// Split-K count for decode launches: uniform across compressed layers (`max_keys > 0`) for 1..16 row parity.
pub fn splitsOf(rows: u32, max_keys: u32) u32 {
    if (max_keys == 0 or rows == 0 or rows > max_row_splits) return 1;
    if (rows <= 16) return 8;
    if (rows <= 32) return 4;
    if (rows <= 64) return 2;
    return 1;
}

/// Bytes needed in the Split-K partials buffer for `(rows, heads, splits)`.
pub fn partBytesFor(rows: u32, heads: u32, splits: u32) usize {
    return @as(usize, rows) * splits * heads * part_stride * 4;
}

/// Bytes reserved in decode scratch for Split-K partials (`rows * splits <= max_row_splits`).
pub fn scratchBytes(heads: u32) usize {
    return @as(usize, max_row_splits) * heads * part_stride * 4;
}

fn headGroups(heads: u32, use_nax: bool) u32 {
    const grp: u32 = if (use_nax) nax_heads_per_group else heads_per_group;
    return (heads + grp - 1) / grp;
}

fn bindSingle(e: mtl.ComputeEncoder, b: Bind, c: Call) void {
    const refs = [_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, b.o };
    for (refs, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = 1 }, 8);
}

/// Single-pass SGMM/NAX attention (decode or prompt, ring or linear window, zero scratch buffer).
pub fn encodeSingle(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    try check(c);
    const use_nax = p.nax != null;
    e.setPipeline(if (p.nax) |*n| n.single[@backingInt(c.out)] else p.single[@backingInt(c.out)]);
    bindSingle(e, b, c);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups(c.heads, use_nax), 1), mtl.Size.of(threads, 1, 1));
}

/// Single-pass NAX attention with fused 32-value act_quant and `[groups, rows, heads/groups, 512]` transpose.
pub fn encodeSingleActq(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call, groups: u32) !void {
    try check(c);
    if (c.out != .bf16 or groups == 0 or c.heads % groups != 0) return error.BadAttnShape;
    const n = &(p.nax orelse return error.BadAttnShape);
    e.setPipeline(n.actq);
    const refs = [_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, b.o };
    for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = groups }, 8);
    e.dispatchGroups(mtl.Size.of(headGroups(c.heads, true), c.rows, 1), mtl.Size.of(threads, 1, 1));
}

/// Single-pass multi-slot SGMM/NAX decode (bf16 out, zero scratch buffer).
pub fn encodeSingleSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    const use_nax = p.nax != null;
    e.setPipeline(if (p.nax) |*n| n.segs else p.segs);
    bindSingle(e, b, c);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups(c.heads, use_nax), 1), mtl.Size.of(threads, 1, 1));
}

/// Two-stage Split-K SGMM/NAX attention (`splits >= 2`, caller provides `parts` sized for `partBytesFor`).
pub fn encodeSplit(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, c: Call, splits: u32) !void {
    try check(c);
    if (splits < 2 or splits > max_splits) return error.BadAttnShape;
    const args = Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = splits };
    const use_nax = p.nax != null;
    e.setPipeline(if (p.nax) |*n| n.part else p.part);
    for ([_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, parts }, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(args, 8);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups(c.heads, use_nax), splits), mtl.Size.of(threads, 1, 1));
    e.barrier();
    encodeMerge(p, e, parts, b.m, b.sk, b.cs, b.o, c, args);
}

/// Two-stage Split-K multi-slot SGMM/NAX decode (`splits >= 2`, bf16 out).
pub fn encodeSplitSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, segs: Ref, slots: Ref, c: Call, splits: u32) !void {
    try check(c);
    if (c.out != .bf16 or splits < 2 or splits > max_splits) return error.BadAttnShape;
    const args = Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = splits };
    const use_nax = p.nax != null;
    e.setPipeline(if (p.nax) |*n| n.part_segs else p.part_segs);
    for ([_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, parts }, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(args, 8);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.rows, headGroups(c.heads, use_nax), splits), mtl.Size.of(threads, 1, 1));
    e.barrier();
    encodeMerge(p, e, parts, b.m, b.sk, b.cs, b.o, c, args);
}

fn encodeMerge(p: *const Pipelines, e: mtl.ComputeEncoder, parts: Ref, m: Ref, sk: Ref, cs: Ref, o: Ref, c: Call, args: Args) void {
    e.setPipeline(p.merge[@backingInt(c.out)]);
    for ([_]Ref{ parts, m, sk, cs, o }, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(args, 5);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads, 4), mtl.Size.of(merge_threads, 1, 1));
}

/// Auto-dispatched decode: Split-K via `splitsOf` (8 splits for rows 1..16 on compressed layers), else single-pass.
pub fn encodeDecode(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, c: Call, max_keys: u32) !void {
    const sp = splitsOf(c.rows, max_keys);
    if (sp > 1) return encodeSplit(p, e, b, parts, c, sp);
    return encodeSingle(p, e, b, c);
}

/// Auto-dispatched multi-slot decode: Split-K via `splitsOf` (8 splits for rows 1..16 on compressed), else single-pass.
pub fn encodeDecodeSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, parts: Ref, segs: Ref, slots: Ref, c: Call, max_keys: u32) !void {
    const sp = splitsOf(c.rows, max_keys);
    if (sp > 1) return encodeSplitSegs(p, e, b, parts, segs, slots, c, sp);
    return encodeSingleSegs(p, e, b, segs, slots, c);
}

test "csa2 sgmm split selection stays inside the decode partials budget" {
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 32, 33, 64, 65, 128, 129 }) |rows| {
        const sp = splitsOf(rows, 512);
        try std.testing.expect(sp >= 1 and sp <= max_splits);
        try std.testing.expect(rows * sp <= max_row_splits or sp == 1);
        try std.testing.expectEqual(@as(u32, 1), splitsOf(rows, 0));
        try std.testing.expectEqual(sp, splitsOf(rows, 1));
        try std.testing.expectEqual(sp, splitsOf(rows, window));
    }
    for ([_]u32{ 2, 4, 5, 8, 9, 12, 16 }) |rows| {
        try std.testing.expectEqual(splitsOf(1, 1), splitsOf(rows, 512));
    }
}
