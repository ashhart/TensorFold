//! Prompt-prefix states kept in host memory, to restore on a later turn without re-running the prefix.
const std = @import("std");
const mtl = @import("metal");
const c = @import("config.zig");
const st = @import("state.zig");

/// One state: conv states by conv layer, then keys and values [kv head][at][head dim] by attention layer.
pub const Snap = struct { at: u32, bytes: []u8 };

const row_bytes = c.kv_heads * c.head_dim * 2;

const Impl = mtl.lfm.Snapshot(.{
    .c = c,
    .st = st,
    .Snap = Snap,
    .Kind = c.LayerType,
    .isAttention = struct {
        fn f(kind: c.LayerType) bool {
            return kind != .conv;
        }
    }.f,
});

pub const bytes = Impl.bytes;
pub const save = Impl.save;
pub const restore = Impl.restore;
pub const drop = Impl.drop;

test "snapshots store full-addressed KV for full and sliding layers and seven-tap convolution history" {
    try std.testing.expectEqual(@as(u64, 13 * st.conv_bytes), bytes(&c.schedule, 0));
    try std.testing.expectEqual(@as(u64, 11 * 2 * row_bytes), bytes(&c.schedule, 1) - bytes(&c.schedule, 0));
}
