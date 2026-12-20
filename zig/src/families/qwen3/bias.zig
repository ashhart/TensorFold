//! Optional attention projection bias, added to FP32 accumulators before the activation's single rounding.
const core = @import("core");

pub fn check(t: core.safetensors.Tensor, n: usize) !void {
    if (t.dtype != .bf16 or t.rank != 1 or t.shape[0] != n or t.bytes.len != n * 2)
        return error.UnexpectedTensor;
}

pub fn project(o: anytype, x: anytype, w: anytype, bias: ?u64, rows: usize, width: usize) !@TypeOf(x) {
    const address = bias orelse return o.project(x, w, rows, false);
    const acc = try o.project(x, w, rows, true);
    const T = @TypeOf(x);
    const out: T = .{ .ptr = try o.arena.take(rows * width * x.kind.size()), .kind = x.kind };
    for (0..rows) |r| {
        const row: T = .{ .ptr = acc.ptr + r * width * 4, .kind = .f32 };
        try o.add(row, .{ .ptr = address, .kind = .f32 }, row, width);
    }
    try o.cast(acc, out, rows * width);
    return out;
}

test {
    _ = @import("bias_test.zig");
}
