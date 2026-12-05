const std = @import("std");
const state = @import("loop_state.zig");
const bytes = @import("cuda_seq_bytes.zig");
const snap = @import("cuda_snap.zig");
const config = @import("looped_config.zig");
const t = std.testing;

fn attentionBytes(at: usize, h: @import("cuda_heads.zig").Heads) usize {
    return 2 * bytes.kvBytes(at, h) + bytes.indexBytes(at) + bytes.pooledBytes(at);
}

test "looped Flash Next state: T=1 preserves stock sequence, snapshot and layout bytes exactly" {
    for ([_]@import("cuda_heads.zig").Heads{ .full, .half }) |h| {
        for ([_]usize{ 1, 64, 4096, 65536, 262144 }) |cap| {
            try t.expectEqual(bytes.seqBytes(cap, h), try state.seqBytes(cap, 1, h));
            try t.expectEqual(snap.bytes(cap, false, h), try state.snapBytes(cap, 1, false, h));
            try t.expectEqual(snap.bytes(cap, true, h), try state.snapBytes(cap, 1, true, h));
            try t.expectEqual(snap.layout.tail(cap), try state.tailOffset(cap, 1));
        }
        for ([_]usize{ 0, 5, 17, 35 }) |li| {
            try t.expectEqual(snap.layout.conv(li), state.convOffset(li));
            try t.expectEqual(snap.layout.state(li), try state.stateOffset(li, 1));
        }
    }
    const s = try state.shape(1, .full);
    try t.expectEqual(snap.shape.linear, s.linear);
    try t.expectEqual(snap.shape.attn, s.attention);
    try t.expectEqual(snap.shape.conv, s.conv);
    try t.expectEqual(snap.shape.state, s.state);
    try t.expectEqual(snap.shape.kv_row, s.kv_row);
    try t.expectEqual(snap.shape.index_row, s.index_row);
    try t.expectEqual(snap.shape.ratio, s.ratio);
    try t.expectEqual(snap.shape.tail, s.tail);
}

test "looped Flash Next state: extra passes add only core state and do not change the tail or MTP head" {
    for ([_]@import("cuda_heads.zig").Heads{ .full, .half }) |h| {
        for ([_]usize{ 64, 4096, 262144 }) |cap| {
            const extra = 12 * (bytes.convBytes(h) + bytes.stateBytes(h)) + 4 * attentionBytes(cap, h);
            try t.expectEqual(extra, try state.seqBytes(cap, 2, h) - try state.seqBytes(cap, 1, h));
            try t.expectEqual(extra, try state.snapBytes(cap, 2, false, h) - try state.snapBytes(cap, 1, false, h));
            try t.expectEqual(extra, try state.snapBytes(cap, 2, true, h) - try state.snapBytes(cap, 1, true, h));
            try t.expectEqual(attentionBytes(cap, .full), try state.snapBytes(cap, 2, true, h) - try state.snapBytes(cap, 2, false, h));
            try t.expectEqual(try state.seqBytes(cap, 2, .full) - @import("cuda_prompt_wt.zig").ple_tail_n * @import("cuda_prompt_wt.zig").wide * 2, try state.tailOffset(cap, 2));
        }
    }
    const s = try state.shape(2, .full);
    try t.expectEqual(@as(usize, 48), s.linear);
    try t.expectEqual(@as(usize, 16), s.attention);
}

test "looped Flash Next state: the maximum layout and invalid depths" {
    const s = try state.shape(8, .full);
    try t.expectEqual(@as(usize, 120), s.linear);
    try t.expectEqual(@as(usize, 40), s.attention);
    try t.expect((try state.seqBytes(4096, 8, .full)) > (try state.seqBytes(4096, 7, .full)));
    try t.expectError(error.BadLoopCount, state.seqBytes(64, 0, .full));
    try t.expectError(error.BadLoopCount, state.seqBytes(64, 9, .full));
    try t.expectError(error.BadLoopCount, state.snapBytes(64, 9, true, .full));
    try t.expectError(error.BadLoopCount, state.tailOffset(64, 0));
    try t.expectError(error.BadLoopCount, state.shape(9, .full));
}
