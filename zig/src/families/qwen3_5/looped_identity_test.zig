const std = @import("std");
const looped = @import("looped_config.zig");
const identity = @import("looped_identity.zig");
const t = std.testing;

const adapter: looped.Adapter = .{ .core_start = 24, .core_end = 40, .mixer_rank = 128, .entry_rank = 128, .lora_rank = 16, .lora_alpha = 32, .coda_lora_rank = 16, .coda_lora_layers = 12, .t_max = 4 };

fn key(d: identity.Descriptor) u64 {
    var h = std.hash.Wyhash.init(7);
    identity.bind(&h, d);
    return h.final();
}

test "looped identity: every field of the descriptor changes the key" {
    const digest: [32]u8 = @splat(0xab);
    const base = identity.describe(adapter, 2, digest);
    try t.expectEqual(key(base), key(identity.describe(adapter, 2, digest)));
    try t.expect(key(base) != key(identity.describe(adapter, 3, digest)));
    var other = digest;
    other[31] ^= 1;
    try t.expect(key(base) != key(identity.describe(adapter, 2, other)));
    var moved = adapter;
    moved.core_start = 20;
    try t.expect(key(base) != key(identity.describe(moved, 2, digest)));
    moved = adapter;
    moved.core_end = 36;
    try t.expect(key(base) != key(identity.describe(moved, 2, digest)));
    inline for (.{ "mixer_rank", "entry_rank", "lora_rank", "coda_lora_rank", "coda_lora_layers", "t_max" }) |field| {
        var a = adapter;
        @field(a, field) += 1;
        try t.expect(key(base) != key(identity.describe(a, 2, digest)));
    }
    var scaled = adapter;
    scaled.lora_alpha = 16;
    try t.expect(key(base) != key(identity.describe(scaled, 2, digest)));
    var newer = base;
    newer.version += 1;
    try t.expect(key(base) != key(newer));
    newer = base;
    newer.arithmetic += 1;
    try t.expect(key(base) != key(newer));
}

test "looped identity: the bytes are fixed: version, arithmetic, depth, core range, config, then the digest" {
    const digest: [32]u8 = @splat(0x11);
    const d = identity.describe(adapter, 3, digest);
    const b = identity.bytes(d);
    try t.expectEqual(@as(u32, identity.version), std.mem.readInt(u32, b[0..4], .little));
    try t.expectEqual(@as(u32, identity.arithmetic), std.mem.readInt(u32, b[4..8], .little));
    try t.expectEqual(@as(u32, 3), std.mem.readInt(u32, b[8..12], .little));
    try t.expectEqual(@as(u32, 24), std.mem.readInt(u32, b[12..16], .little));
    try t.expectEqual(@as(u32, 40), std.mem.readInt(u32, b[16..20], .little));
    try t.expectEqual(identity.configTag(adapter), std.mem.readInt(u32, b[20..24], .little));
    try t.expectEqualSlices(u8, &digest, b[24..56]);
}
