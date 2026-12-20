//! Prompt-prefix states kept in host memory, to restore on a later turn without re-running the prefix.
const std = @import("std");
const mtl = @import("metal");
const c = @import("config.zig");
const st = @import("state.zig");

/// One state: conv states by conv layer, then keys and values [kv head][at][head dim] by attention layer.
pub const Snap = struct { at: u32, bytes: []u8, draft: ?[]u8 = null };

const Impl = mtl.lfm.Snapshot(.{
    .c = c,
    .st = st,
    .Snap = Snap,
    .Kind = bool,
    .isAttention = struct {
        fn f(a: bool) bool {
            return a;
        }
    }.f,
});

pub const bytes = Impl.bytes;
pub const save = Impl.save;
pub const restore = Impl.restore;
pub const drop = Impl.drop;

test "a state's bytes: fixed conv states, then a key and value row per kv head and attention layer a token" {
    var attention: [c.layers]bool = @splat(false);
    attention[2] = true;
    attention[6] = true;
    const fixed = (c.layers - 2) * st.conv_bytes;
    try std.testing.expectEqual(@as(u64, fixed), bytes(&attention, 0));
    try std.testing.expectEqual(
        @as(u64, 2 * 2 * c.kv_heads * c.head_dim * 2),
        bytes(&attention, 1) - bytes(&attention, 0),
    );
}
