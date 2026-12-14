//! Copy drafter tap columns without changing the target row arithmetic.
const cuda = @import("cuda");
pub fn capture(m: anytype, s: cuda.Stream, j: usize, n: usize) !void {
    const row = m.c.hidden * 2;
    const p: cuda.abi.Memcpy2D = .{ .src = m.s.x, .src_pitch = row, .dst = m.tap_rows + j * row, .dst_pitch = m.taps.len * row, .width = row, .height = n };
    try m.d.check(m.d.api.cuMemcpy2DAsync_v2(&p, s.handle), "cuMemcpy2DAsync");
}
