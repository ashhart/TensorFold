//! Sublayer capture helper extracted from forward.zig (preserves bf16 dump ABI and supports full-width f32 planes).
const mtl = @import("metal");
const Ref = @import("weights.zig").Ref;

/// Append `plane` (or one row when `dump_row` is set) of `src` to `x.dump` via a u32 copy.
pub fn snap(x: anytype, e: mtl.ComputeEncoder, src: Ref, plane: usize) void {
    const d = x.dump orelse return;
    const row_bytes = @as(usize, x.c.hidden) * x.c.actBytes();
    const from = if (x.dump_row) |r| src.at(r * row_bytes) else src;
    const bytes = if (x.dump_row != null) row_bytes else plane;
    const n: u32 = @intCast(bytes / 4);
    e.setPipeline(x.k.copy_u32);
    e.setBuffer(from.buf, from.off, 0);
    e.setBuffer(d.buf, d.off + x.dump_at, 1);
    e.setValue(n, 2);
    e.dispatchThreads(mtl.Size.of(n, 1, 1), mtl.Size.of(256, 1, 1));
    x.dump_at += bytes;
}
