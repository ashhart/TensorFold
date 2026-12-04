//! Host unit tests for GQA3 V2 decode ABI contracts, shader symbols, and pair planning.
const std = @import("std");
const src = @import("inkling2_exl3_metal");
const gqa3_v2 = @import("metal_exl3/attention_gqa3_v2.zig");
const t = std.testing;

test "inkling2 gqa3 v2: row guards stay pinned to <= 64 and shader symbols exist" {
    try t.expectEqual(@as(u32, 64), gqa3_v2.max_rows);
    inline for (.{
        "tf_ink2_rel_table_from_raw_v2",
        "tf_ink2_attn_gqa3_v2",
        "tf_ink2_attn_gqa3_v2_batched",
        "tf_ink2_merge_w7_dec",
    }) |sym| {
        try t.expect(std.mem.indexOf(u8, src.attention_gqa3_v2, sym) != null);
    }
}

test "inkling2 gqa3 v2: GQA3 V2 buildRowPairs never crosses segment boundaries" {
    const dummy: gqa3_v2.Ref = .{ .buf = undefined, .off = 0 };
    const seg_rows = [_]u32{ 1, 7, 4, 3, 2, 5, 1, 6 };
    var caches: [seg_rows.len]gqa3_v2.BatchedCache = undefined;
    var row0: u32 = 0;
    for (seg_rows, 0..) |nr, i| {
        caches[i] = .{ .k = dummy, .v = dummy, .row0 = @intCast(row0), .n = @intCast(nr), .p0 = 100, .ring = 5120 };
        row0 += nr;
    }
    var buf: [gqa3_v2.max_row_pairs]gqa3_v2.RowPair = undefined;
    const pairs = try gqa3_v2.buildRowPairs(&caches, &buf);
    var covered: u32 = 0;
    for (pairs) |rp| {
        const seg = caches[rp.seg_idx];
        const sr0: u32 = @intCast(seg.row0);
        const sn: u32 = @intCast(seg.n);
        try t.expect(rp.r0 >= sr0 and rp.r0 < sr0 + sn);
        if (rp.has_r1 != 0) {
            try t.expect(rp.r0 + 1 < sr0 + sn);
            covered += 2;
        } else {
            covered += 1;
        }
    }
    try t.expectEqual(row0, covered);
}
