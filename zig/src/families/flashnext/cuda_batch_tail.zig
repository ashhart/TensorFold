//! A block-FP8 projection with BF16 tail rows, run through the batch pass's lane.
const std = @import("std");

/// One unsplit lane call writes all rows, the tail's matmul lands in a plane, and its columns replace the zeros.
pub fn lane(self: anytype, x: u64, xs: u64, w: anytype, out: u64, part: u64, m: usize, sk: usize) anyerror!usize {
    const t = w.tail.?;
    if (sk != 1 or out == 0) {
        std.log.err("block-FP8 projection with a {d}-row BF16 tail takes the unsplit plan into an output, got sk={d} out={x}", .{ t.rows, sk, out });
        return error.UnexpectedTensor;
    }
    if (self.s.tail == 0 or t.rows > self.s.tail_rows or m > self.s.cap) {
        std.log.err("block-FP8 tail of {d} rows needs a scratch plane of {d} rows x {d}, held {d} rows", .{ t.rows, m, t.rows, self.s.tail_rows });
        return error.UnexpectedTensor;
    }
    var body = w;
    body.tail = null;
    _ = try self.lane(x, xs, body, out, part, m, 1);
    _ = try self.lane(x, xs, w.tailView().?, self.s.tail, part, m, 1);
    try self.copyCols(self.s.tail, t.rows, out + t.from * 2, w.n, t.rows, m);
    return 1;
}
