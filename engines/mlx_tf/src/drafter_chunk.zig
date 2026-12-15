// Chunked contiguous tap-row absorption helper preventing >128 stack array overflow.
pub const max_chunk_rows: usize = 128;

pub fn absorbContiguous(
    ctx: anytype,
    comptime absorbFn: fn (@TypeOf(ctx), []const u32) void,
    count: usize,
) void {
    var rows: [max_chunk_rows]u32 = undefined;
    var off: usize = 0;
    while (off < count) {
        const n = @min(count - off, rows.len);
        for (0..n) |i| rows[i] = @intCast(off + i);
        absorbFn(ctx, rows[0..n]);
        off += n;
    }
}
