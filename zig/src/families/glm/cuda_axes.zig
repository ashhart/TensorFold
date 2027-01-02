//! GLM-5.4's three-axis positions: how far each row of a pass sits from its row number in time, height and width.
const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");
const fw = @import("cuda_forward.zig");
const Span = @import("cuda_images.zig").Span;
const RopeRows = cuda.mla.RopeRows;

/// A pass's shifts on the device, i32 [rows][3], and the module of the kernel that ropes at them.
pub const Axes = struct {
    at: u64,
    ops: cuda.Module,

    /// The shifts from row `r0` on.
    pub fn from(x: Axes, r0: usize) Axes {
        return .{ .at = x.at + r0 * 3 * 4, .ops = x.ops };
    }

    /// latent.rope at pos + r + the row's shift on each pair's axis; `fused`: the indexer's fma pairs, else the MLA's.
    pub fn rope(x: Axes, stream: cuda.Stream, v: RopeRows, rows: usize, heads: usize, pos: u64, inv: u64, fused: bool) !void {
        if (inv == 0) return error.NoRopeFreqs;
        var a: cuda.Args = .{};
        inline for (.{ v.x, @as(i64, @intCast(v.x_row)), @as(i64, @intCast(v.x_head)), v.out, @as(i64, @intCast(v.o_row)), @as(i64, @intCast(v.o_head)), pos, inv, x.at, @as(c_int, @intFromBool(fused)) }) |y| a.add(y);
        try cuda_pdl.launch(try x.ops.function("tf_glm_rope_axes"), .{ .grid = .{ .x = @intCast(rows), .y = @intCast(heads) }, .block = .{ .x = 32 } }, stream, &a);
    }
};

/// The shifts of rows lo.. as transformers' get_rope_index places them; `spans`: the images, in prompt order.
pub fn shifts(out: [][3]i32, spans: []const Span, lo: usize) void {
    var base: i64 = 0; // position minus row, past the spans so far
    var row: usize = lo;
    const end = lo + out.len;
    for (spans) |s| {
        while (row < @min(end, s.at)) : (row += 1) out[row - lo] = @splat(@intCast(base));
        while (row < end and row < s.at + s.n) : (row += 1) {
            const k = row - s.at;
            const first = base - @as(i64, @intCast(k));
            out[row - lo] = .{ @intCast(first), @intCast(first + @as(i64, @intCast(k / s.w))), @intCast(first + @as(i64, @intCast(k % s.w))) };
        }
        base += @as(i64, @max(s.w, s.n / s.w)) - s.n;
    }
    while (row < end) : (row += 1) out[row - lo] = @splat(@intCast(base));
}

/// The pass's shifts into every rank's scratch before its layers, `mtp`: at the MTP layer's rows; none for text alone.
pub fn place(f: *const fw.Forward, rows: usize, mtp: bool) !void {
    for (f.ranks) |r| r.b.dsa.axes = null;
    const im = f.images orelse return;
    const v = im.v;
    const x = if (v.axes) |*x| x else return;
    if (rows > x.host.len) return error.BadWindow;
    const host = x.host[0..rows];
    const r = f.ranks[0];
    var any = false;
    for (r.segs) |g| {
        if (v.shifted(g.image_slot, host[g.row0..][0..g.rows], if (mtp) g.st.mtp_len else g.st.pos)) any = true;
    }
    if (r.segs.len == 0) any = v.shifted(im.slot, host, if (mtp) r.st.mtp_len else r.st.pos);
    if (!any) return;
    try x.buf.uploadAsync(0, std.mem.sliceAsBytes(host), f.stream.handle); // after the pass before it, on one stream
    for (f.ranks) |q| q.b.dsa.axes = .{ .at = x.buf.ptr, .ops = f.m.ops() };
}

test "GLM-5.4 config: an image's rows sit on its grid, and text goes on past its longer side" {
    // two words, a 2 x 3 image, a word, a 4 x 1 image, two words: transformers' get_rope_index, less the row number
    const spans = [_]Span{ .{ .at = 2, .n = 6, .row = 0, .w = 3 }, .{ .at = 9, .n = 4, .row = 6, .w = 1 } };
    const want = [_][3]i32{
        .{ 0, 0, 0 }, .{ 1, 1, 1 }, .{ 2, 2, 2 }, .{ 2, 2, 3 }, .{ 2, 2, 4 }, .{ 2, 3, 2 },    .{ 2, 3, 3 },    .{ 2, 3, 4 },
        .{ 5, 5, 5 }, .{ 6, 6, 6 }, .{ 6, 7, 6 }, .{ 6, 8, 6 }, .{ 6, 9, 6 }, .{ 10, 10, 10 }, .{ 11, 11, 11 },
    };
    for (0..want.len) |lo| for (lo + 1..want.len + 1) |hi| { // any chunk of the prompt, a cut inside an image too
        var got: [want.len][3]i32 = undefined;
        shifts(got[0 .. hi - lo], &spans, lo);
        for (got[0 .. hi - lo], want[lo..hi], lo..) |g, w, row| for (g, w) |a, b| try std.testing.expectEqual(b, a + @as(i32, @intCast(row)));
    };
}
