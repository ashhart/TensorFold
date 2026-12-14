//! Flash Next DeltaNet window step on fz_gdn: q4_gdn arithmetic, per-row conv/norms/gates, barrier-free recurrence.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const shape_mod = @import("flashnext_memory").shape;
const shape_sources = @import("shape_sources.zig");
const replay = @import("replay.zig");
const Run = replay.Run;
const Buf = replay.Buf;

/// Bytes of one window's replay record for one layer: k and v of every row and head (bf16), then four floats each.
pub const RECORD = 2 * replay.MAXR * 48 * 128 * 2 + replay.MAXR * 48 * 4 * 4;

pub fn recordBytes(s: shape_mod.Shape) usize {
    return 2 * replay.MAXR * s.valueWidth() * 2 + replay.MAXR * s.value_heads * 4 * 4;
}

/// fz_gdn after recorded helpers: all row states stored, or (`kept`) one state/layer in place, prior rows replayed.
pub fn compile(r: *Run, kept: bool) !mtl.Pipeline {
    const body = try shape_sources.gdn(r.arena, r.shape, ks.flashnext_gdn);
    const text = try std.mem.concat(r.arena, u8, &.{ r.xnew_header, if (kept) "#define FZ_GDN_REPLAY 1\n" else "#define FZ_GDN_REPLAY 0\n", body });
    const lib = try r.ownResource(try mtl.Library.fromSource(r.device, text, mtl.CompileOptions.mlx()));
    return r.ownResource(try mtl.Pipeline.init(r.device, lib, "fz_gdn", false));
}

/// fz_gdn for tree windows: every row's state stored, rows following a tree table (tree.zig) instead of the chain.
pub fn compileTree(r: *Run) !mtl.Pipeline {
    const body = try shape_sources.gdn(r.arena, r.shape, ks.flashnext_gdn);
    const text = try std.mem.concat(r.arena, u8, &.{ r.xnew_header, "#define FZ_GDN_REPLAY 0\n#define FZ_GDN_TREE 1\n", body });
    const lib = try r.ownResource(try mtl.Library.fromSource(r.device, text, mtl.CompileOptions.mlx()));
    return r.ownResource(try mtl.Pipeline.init(r.device, lib, "fz_gdn", false));
}

/// step for a tree window: the tree table after the head offset.
pub fn stepTree(r: *Run, pipe: mtl.Pipeline, ins: []const Buf, outs: []const Buf, table: Buf, h0: u32, heads: usize) void {
    if (r.skip & Run.class("gdn") != 0) return;
    r.enc.setPipeline(pipe);
    for (ins, 0..) |b, j| r.enc.setBuffer(b.b, b.off, j);
    for (outs, 0..) |b, j| r.enc.setBuffer(b.b, b.off, ins.len + j);
    r.enc.setBytes(std.mem.asBytes(&h0), ins.len + outs.len);
    r.enc.setBuffer(table.b, table.off, ins.len + outs.len + 1);
    r.enc.dispatchThreads(mtl.Size.of(heads * 1024, 1, 1), mtl.Size.of(1024, 1, 1));
    if (!r.serial) r.enc.barrier();
}

/// The step over value heads [h0, h0 + heads) for the rows `ins`' rows buffer holds; inputs and outputs as q4_gdn's.
pub fn step(r: *Run, pipe: mtl.Pipeline, ins: []const Buf, outs: []const Buf, h0: u32, heads: usize) void {
    if (r.skip & Run.class("gdn") != 0) return;
    r.enc.setPipeline(pipe);
    for (ins, 0..) |b, j| r.enc.setBuffer(b.b, b.off, j);
    for (outs, 0..) |b, j| r.enc.setBuffer(b.b, b.off, ins.len + j);
    r.enc.setBytes(std.mem.asBytes(&h0), ins.len + outs.len);
    r.enc.dispatchThreads(mtl.Size.of(heads * 1024, 1, 1), mtl.Size.of(1024, 1, 1));
    if (!r.serial) r.enc.barrier();
}

/// Kept-state step: `ins` state in place, outputs/conv in `outs`, `prev` (first ar[0] rows replayed), `cur` now.
pub fn stepKept(r: *Run, pipe: mtl.Pipeline, ins: []const Buf, outs: []const Buf, prev: Buf, cur: Buf, ar: Buf, h0: u32, heads: usize) void {
    if (r.skip & Run.class("gdn") != 0) return;
    r.enc.setPipeline(pipe);
    for (ins, 0..) |b, j| r.enc.setBuffer(b.b, b.off, j);
    for (outs, 0..) |b, j| r.enc.setBuffer(b.b, b.off, 9 + j);
    r.enc.setBuffer(prev.b, prev.off, 11);
    r.enc.setBytes(std.mem.asBytes(&h0), 12);
    r.enc.setBuffer(cur.b, cur.off, 13);
    r.enc.setBuffer(ar.b, ar.off, 14);
    r.enc.dispatchThreads(mtl.Size.of(heads * 1024, 1, 1), mtl.Size.of(1024, 1, 1));
    if (!r.serial) r.enc.barrier();
}
