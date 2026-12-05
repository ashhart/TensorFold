//! Execution-count-aware Flash Next sequence and snapshot byte geometry, without allocating device memory.
const std = @import("std");
const config = @import("looped_config.zig");
const wt = @import("cuda_prompt_wt.zig");
const bytes = @import("cuda_seq_bytes.zig");
const Heads = @import("cuda_heads.zig").Heads;

pub const Shape = struct {
    linear: usize,
    attention: usize,
    conv: usize,
    state: usize,
    kv_row: usize,
    index_row: usize,
    ratio: usize,
    tail: usize,
};

fn check(loops: usize) !void {
    if (loops < 1 or loops > 8) return error.BadLoopCount;
}

fn attentionBytes(at: usize, h: Heads) usize {
    return 2 * bytes.kvBytes(at, h) + bytes.indexBytes(at) + bytes.pooledBytes(at);
}

/// Snapshots retain only complete pooled blocks, unlike the sequence capacity's rounded-up allocation.
fn snapshotAttentionBytes(at: usize, h: Heads) usize {
    return 2 * bytes.kvBytes(at, h) + bytes.indexBytes(at) + at / wt.index_ratio * wt.index_dim * 2;
}

/// One stream's complete sequence storage at `loops`; only the core's state is repeated.
pub fn seqBytes(cap: usize, loops: usize, h: Heads) !usize {
    try check(loops);
    const linear = config.linear_layers + (loops - 1) * 12;
    const attention = config.attention_layers + (loops - 1) * 4;
    return linear * (bytes.convBytes(h) + bytes.stateBytes(h)) + attention * attentionBytes(cap, h) + wt.ple_tail_n * wt.wide * 2;
}

/// One prompt snapshot, including the MTP head's attention cache when `head` is set.
pub fn snapBytes(at: usize, loops: usize, head: bool, h: Heads) !usize {
    const linear = config.linear_layers + (loops - 1) * 12;
    const attention = config.attention_layers + (loops - 1) * 4;
    try check(loops);
    return linear * (bytes.convBytes(h) + bytes.stateBytes(h)) + attention * snapshotAttentionBytes(at, h) + wt.ple_tail_n * wt.wide * 2 + if (head) snapshotAttentionBytes(at, .full) else 0;
}

pub fn shape(loops: usize, h: Heads) !Shape {
    try check(loops);
    return .{
        .linear = config.linear_layers + (loops - 1) * 12,
        .attention = config.attention_layers + (loops - 1) * 4,
        .conv = bytes.convBytes(h),
        .state = bytes.stateBytes(h),
        .kv_row = h.kvRow(),
        .index_row = wt.index_dim * 2,
        .ratio = wt.index_ratio,
        .tail = wt.ple_tail_n * wt.wide * 2,
    };
}

/// Whole-head snapshot offsets: conv, recurrent states, then attention and tail (never rank-half geometry).
pub fn convOffset(li: usize) usize {
    return li * bytes.convBytes(.full);
}

pub fn stateOffset(li: usize, loops: usize) !usize {
    try check(loops);
    const linear = config.linear_layers + (loops - 1) * 12;
    return linear * bytes.convBytes(.full) + li * bytes.stateBytes(.full);
}

pub fn tailOffset(at: usize, loops: usize) !usize {
    try check(loops);
    const linear = config.linear_layers + (loops - 1) * 12;
    const attention = config.attention_layers + (loops - 1) * 4;
    return linear * (bytes.convBytes(.full) + bytes.stateBytes(.full)) + attention * snapshotAttentionBytes(at, .full);
}
