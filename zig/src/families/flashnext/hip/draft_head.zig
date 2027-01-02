//! The EXL3 MTP head's draft rows: low BPE ids and the control tokens, read out of the trellis head at load as fp16.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const model = @import("model.zig");
const load = @import("load.zig");

/// The draft rows: BPE ids below `rows - controls` (the tokenizer ranks them by merge order), then the control tokens.
pub const rows = 32768;
const control_base = 248044;
const controls = 32;
/// Identity rows a head product takes at once.
const chunk = 16;

/// Two 128-aligned row spans of `lm_head` covering every draft row (used when `lm_head` is sharded across TP ranks).
pub const compact_spans = [_]core.quant.Span{
    .{ .from = 0, .to = rows },
    .{
        .from = control_base & ~@as(usize, 127),
        .to = std.mem.alignForward(usize, control_base + controls, 128),
    },
};
pub const compact_rows = (compact_spans[0].to - compact_spans[0].from) + (compact_spans[1].to - compact_spans[1].from);

/// Row index in `head` for draft token `id`: direct when `head` is full vocab, remapped when `head` is `compact_spans`.
fn sourceRow(id: u32, n: usize) usize {
    if (n == compact_rows) return if (id < rows) id else rows + (id - compact_spans[1].from);
    return id;
}

/// The draft rows' token ids, in row order.
pub fn ids(a: std.mem.Allocator) ![]u32 {
    const out = try a.alloc(u32, rows);
    for (out, 0..) |*id, i| id.* = @intCast(if (i < rows - controls) i else control_base + (i - (rows - controls)));
    return out;
}

/// A draft head's token ids: the EXL3 draft rows, the whole vocabulary in order, else the legacy draft vocabulary.
pub fn headIds(a: std.mem.Allocator, count: usize, vocab: usize) ![]u32 {
    if (count == rows) return ids(a);
    if (count != vocab) return load.draftIds(a);
    const out = try a.alloc(u32, vocab);
    for (out, 0..) |*id, i| id.* = @intCast(i);
    return out;
}

/// The trellis `head`'s rows at `ids` as an fp16 (rows, k) projection: identity rows through the head give its columns.
pub fn build(
    gpa: std.mem.Allocator,
    d: *const hip.Runtime,
    ops: hip.ops.Ops,
    stream: hip.Stream,
    head: model.Projection,
    act: model.Kind,
    buffers: *std.ArrayList(hip.DeviceBuffer),
) !model.Projection {
    const k: usize = head.k;
    const n: usize = head.n;
    if (k % chunk != 0 or (n != compact_rows and n < control_base + controls)) return error.UnexpectedExl3Tensor;
    const want = try ids(gpa);
    defer gpa.free(want);
    const w = try gpa.alloc(f16, rows * k);
    defer gpa.free(w);
    const one: u16 = if (act == .f16) 0x3c00 else 0x3f80;
    const eye = try gpa.alloc(u16, chunk * k);
    defer gpa.free(eye);
    var x = try hip.DeviceBuffer.alloc(d, eye.len * 2);
    defer x.free();
    var host: []u8 = &.{};
    defer gpa.free(host);
    var c0: usize = 0;
    while (c0 < k) : (c0 += chunk) {
        @memset(eye, 0);
        for (0..chunk) |r| eye[r * k + c0 + r] = one;
        try x.upload(0, std.mem.sliceAsBytes(eye));
        ops.arena.reset();
        const y = try ops.project(.{ .ptr = x.base(), .kind = act }, head, chunk, false);
        try stream.synchronize();
        const bytes = chunk * n * y.kind.size();
        if (host.len != bytes) {
            gpa.free(host);
            host = try gpa.alloc(u8, bytes);
        }
        try hip.runtime.check(d.api.hipMemcpyDtoH(host.ptr, @ptrFromInt(y.ptr), bytes));
        for (0..chunk) |r| {
            const row = host[r * n * y.kind.size() ..];
            for (want, 0..) |id, j| w[j * k + c0 + r] = value(row, sourceRow(id, n), y.kind);
        }
    }
    ops.arena.reset();
    var buf = try hip.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(w));
    errdefer buf.free();
    try buffers.append(gpa, buf);
    return .{ .n = rows, .k = @intCast(k), .handle = .{ .dense = .{ .weight = buf.base(), .dtype = .f16 } } };
}

fn value(row: []const u8, i: usize, kind: model.Kind) f16 {
    const v: f32 = switch (kind) {
        .f32 => @bitCast(std.mem.readInt(u32, row[i * 4 ..][0..4], .little)),
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, row[i * 2 ..][0..2], .little)) << 16),
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, row[i * 2 ..][0..2], .little)))),
    };
    return @floatCast(v);
}

test "the draft rows are the low BPE ids then the 32 control tokens" {
    const a = std.testing.allocator;
    const got = try ids(a);
    defer a.free(got);
    try std.testing.expectEqual(@as(usize, rows), got.len);
    try std.testing.expectEqual(@as(u32, rows - controls - 1), got[rows - controls - 1]);
    try std.testing.expectEqual(@as(u32, control_base), got[rows - controls]);
    try std.testing.expectEqual(@as(u32, control_base + controls - 1), got[rows - 1]);
    const exl3_ids = try headIds(a, rows, 248320);
    defer a.free(exl3_ids);
    try std.testing.expectEqualSlices(u32, got, exl3_ids);
    const full_ids = try headIds(a, 64, 64);
    defer a.free(full_ids);
    try std.testing.expectEqual(@as(u32, 63), full_ids[63]);
    const legacy_ids = try headIds(a, 79591, 248320);
    defer a.free(legacy_ids);
    try std.testing.expectEqual(@as(usize, 79591), legacy_ids.len);
    try std.testing.expectEqual(@as(usize, 33024), compact_rows);
    try std.testing.expectEqual(@as(usize, 0), sourceRow(0, compact_rows));
    try std.testing.expectEqual(@as(usize, 32735), sourceRow(32735, compact_rows));
    try std.testing.expectEqual(@as(usize, 32768 + (control_base - compact_spans[1].from)), sourceRow(control_base, compact_rows));
    try std.testing.expectEqual(@as(usize, control_base), sourceRow(control_base, 248320));
}
