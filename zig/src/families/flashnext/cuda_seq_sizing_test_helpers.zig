//! Independent buffer-view accounting helpers for the fake CUDA driver tests.
const cuda = @import("cuda");
const t = @import("std").testing;

pub fn fixedBytes(seq: anytype) usize {
    var total = seq.tail.len;
    for (seq.conv) |b| total += b.len;
    for (seq.state) |b| total += b.len;
    return total;
}

pub fn attentionBytes(seq: anytype) usize {
    var total: usize = 0;
    for (seq.kc) |b| total += b.len;
    for (seq.vc) |b| total += b.len;
    for (seq.ikc) |b| total += b.len;
    for (seq.pooled) |b| total += b.len;
    return total;
}

pub fn expectFixedLengths(comptime S: @import("cuda_shape.zig").Shape, seq: anytype, heads: anytype) !void {
    const sizing = @import("cuda_seq_bytes.zig").NS(S);
    const linear_n = @import("cuda_prompt_wt.zig").NS(S).linear_n;
    try t.expectEqual(linear_n, seq.conv.len);
    try t.expectEqual(linear_n, seq.state.len);
    for (seq.conv) |b| try t.expectEqual(sizing.convBytes(heads), b.len);
    for (seq.state) |b| try t.expectEqual(sizing.stateBytes(heads), b.len);
    try t.expectEqual(sizing.pleTailBytes(), seq.tail.len);
    try t.expectEqual(sizing.fixedTargetStateBytes(heads, 0), fixedBytes(seq));
    try t.expect(sizing.fixedTargetStatePageRunBytes(heads) >= fixedBytes(seq));
}

pub fn expectBorrowedFixedViews(seq: anytype, block: cuda.DeviceBuffer) !void {
    for (seq.conv) |b| try expectInBlock(b, block);
    for (seq.state) |b| try expectInBlock(b, block);
    try expectInBlock(seq.tail, block);
}

fn expectInBlock(view: cuda.DeviceBuffer, block: cuda.DeviceBuffer) !void {
    try t.expect(view.borrowed);
    try t.expectEqual(block.d, view.d);
    try t.expect(view.ptr >= block.ptr);
    try t.expect(view.ptr + view.len <= block.ptr + block.len);
    try t.expectEqual(@as(u64, 0), view.ptr % 256);
}
