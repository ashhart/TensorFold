//! The prompt staging's reservation: a chunk's stage holds the MTP head's uploads after it, or falls back below.
const std = @import("std");
const hip = @import("hip");
const forward = @import("forward.zig");

const t = std.testing;

/// A staging over test memory, the upper half's window as `Engine.promptMarked` opens it.
fn upper(bytes: []u8, head_rows: usize) forward.Host {
    return .{ .gpa = t.allocator, .d = undefined, .staging = .{ .r = undefined, .bytes = bytes }, .tables = undefined, .used = bytes.len / 2, .limit = bytes.len, .head_rows = head_rows };
}

test "Flash Next staging: every stage it accepts takes the MTP head's ids and positions after it, the witness refused" {
    const len = 64 << 20;
    const bytes = try t.allocator.alloc(u8, len);
    defer t.allocator.free(bytes);
    const rows = 1603; // 6412 bytes an upload
    const ids = try t.allocator.alloc(i32, rows);
    defer t.allocator.free(ids);
    @memset(ids, 7);
    var arena = hip.Arena.counting();
    const o: hip.ops.Ops = .{ .l = undefined, .bf16 = true, .stream = hip.counting, .arena = &arena };
    // a stage ending at each aligned offset of the top 20000 bytes: accepted, the head's two `put`s then land inside
    var refused: usize = 0;
    var end: usize = len - 20000;
    while (end <= len) : (end += 16) {
        var h = upper(bytes, rows);
        if (!h.stageFits(end)) {
            refused += 1;
            continue;
        }
        h.used = end;
        _ = try h.put(o, std.mem.sliceAsBytes(ids));
        _ = try h.put(o, std.mem.sliceAsBytes(ids));
    }
    try t.expect(refused > 0);
    // the review's witness: a stage 6416 bytes below the top, whose second head upload would end 6412 bytes past it
    const witness = len - 6416;
    try t.expectEqual(@as(usize, len + 6412), forward.headUploadsEnd(witness, rows));
    try t.expect(!upper(bytes, rows).stageFits(witness));
    try t.expect(upper(bytes, 0).stageFits(witness)); // with no head after it the same stage fits, as before
    // its fallback: the lower region from 0, synchronized, where stage and uploads fit
    var low = upper(bytes, rows);
    low.used = 0;
    try t.expect(low.stageFits(len / 2));
}
