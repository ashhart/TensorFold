//! A training pass's kept read-out (Pass.readoutKeep) against hc_part: hc_sk slices of each of its rows, at every cap.
const std = @import("std");
const sizes = @import("cuda_scratch_sizes.zig");
const wt = @import("cuda_prompt_wt.zig");
const pack_rows = @import("cuda_train_buf.zig").pack_rows;

/// Pass.readoutKeep's refusal (UnexpectedTensor): hc_sk slices of n rows, (low + 4) floats a row, past hc_part's bytes.
fn keptRefused(hc_part_bytes: usize, n: usize) bool {
    return wt.hc_sk * n * (wt.low + 4) * 4 > hc_part_bytes;
}

/// hc_part's rows as main sized them for serving (since the scratch was sized by use).
fn servedRows(cap: usize) usize {
    return @max(cap, @max(wt.hc_sk * @min(cap, 63), @as(usize, 8) * @min(cap, 255)));
}

test "Flash Next kept read-out: a trainer's scratch takes a full pack of rows at every cap it reserves" {
    // the trainer reserves pack_rows; a served prompt may have grown the scratch first (3,072 or 8,192 rows)
    for ([_]usize{ pack_rows, 3072, 8192 }) |cap| {
        const have = sizes.hcPartBytes(cap, pack_rows);
        for ([_]usize{ 1, 63, 64, 256, 257, pack_rows }) |n| try std.testing.expect(!keptRefused(have, n));
    }
}

test "Flash Next kept read-out: without a trainer, hc_part keeps its served size at every cap" {
    var cap: usize = 1;
    while (cap <= 9000) : (cap += 1) try std.testing.expectEqual(servedRows(cap) * (wt.low + 4) * 4, sizes.hcPartBytes(cap, 0));
}

test "Flash Next kept read-out control: sized for serving only, a 64-row training pass at the trainer's cap is refused" {
    // main's trainer scratch: 2,040 rows of hc_part at pack_rows, so a target pass past 63 rows stopped
    try std.testing.expect(keptRefused(sizes.hcPartBytes(pack_rows, 0), 64));
    try std.testing.expect(!keptRefused(sizes.hcPartBytes(pack_rows, 0), 63));
}
