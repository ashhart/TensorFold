//! Nanbeige4.3-3B's caches and kept prompt states on the Llama Metal engine (the admission tests are looped.zig's).
const std = @import("std");
const looped = @import("looped.zig");
const st = @import("state.zig");
const snapshot = @import("snapshot.zig");
const nb = @import("../../core/nanbeige43.zig");
const fixture = @embedFile("../nanbeige43/config_fixture.json");

test "looped: a stream holds 44 caches, one per pass and layer: 176 KiB a token, as kept prompt states count them" {
    const c = try looped.parse(std.testing.allocator, fixture);
    try std.testing.expectEqual(@as(usize, 176 << 10), c.slots() * st.kvBytes(&c));
    try std.testing.expectEqual(@as(usize, nb.vocab * 2 + 44 * 4096 * 4096), st.cacheBytes(&c, 4096));
    try std.testing.expectEqual(@as(u64, 44 * 4096 * 1000), snapshot.bytes(&c, 1000));
    try std.testing.expectEqual(st.window_rows, st.promptRows(&c));
}
