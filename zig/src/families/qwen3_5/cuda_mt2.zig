//! The FP8 MT2 row-tile attention entry points and whether this device selects them.
const std = @import("std");
const cuda = @import("cuda");
const geometry = @import("cuda_geometry.zig");
const through = @import("cuda_shapes.zig").mt2_rows_through;

pub const Mt2 = struct {
    enabled: bool = false,
    /// The most cached tokens at which a 2-16-row window over a whole cache takes the tile (`rowsThrough`).
    many: usize = through,
    paged: cuda.Function,
    whole: cuda.Function,
    /// TF_QWEN_DECODE_W2=1 (default off): tf_q35_attn_rows8_w2_whole where cuda_shapes.zig's useW2 selects it.
    w2: bool = false,
    w2whole: cuda.Function,

    /// From the loaded qwen35_kv8 module; `TF_CUDA_TEST_ATTN_MT2` may force the tile on or off.
    pub fn resolve(mod: cuda.Module, sm: u32, sms: usize, dense27: bool) !Mt2 {
        const on = try cuda.sm120_test_override.select("TF_CUDA_TEST_ATTN_MT2", &cuda.sm120_test_override.mt2, sm, sms);
        const w2 = try @import("sys").environment.read(bool, "TF_QWEN_DECODE_W2", false);
        const w2_on = w2 and dense27 and sm >= 120;
        return .{ .enabled = on and dense27, .many = rowsThrough(sms, w2_on), .paged = try mod.function("tf_q35_attn_rows8_mt2"), .whole = try mod.function("tf_q35_attn_rows8_mt2_whole"), .w2 = w2_on, .w2whole = try mod.function("tf_q35_attn_rows8_w2_whole") };
    }
};

/// The 170-SM class takes 2-16 rows through the whole window, unless w2 is on: beside w2 the tile keeps 131,071.
pub fn rowsThrough(sms: usize, w2: bool) usize {
    return if (sms == 170 and !w2) 262144 else through;
}

/// The whole model's shape decides, so a pipeline stage takes the tile one engine takes.
pub fn qualifies(g: geometry.Geometry) bool {
    return geometry.dense27(g.model());
}

test "MT2 dispatch: the 2-16-row bound moves on the 170-SM class only, and not beside w2" {
    try std.testing.expectEqual(@as(usize, 262144), rowsThrough(170, false));
    try std.testing.expectEqual(through, rowsThrough(170, true));
    for ([_]usize{ 48, 82, 84, 188 }) |sms| for ([_]bool{ false, true }) |w2| try std.testing.expectEqual(through, rowsThrough(sms, w2));
}

test "Qwen stage: MT2 qualifies a stage exactly when it qualifies the whole model" {
    const Geometry = geometry.Geometry;
    const dense: Geometry = .{
        .hidden = 5120,
        .intermediate = 17408,
        .layers = 64,
        .vocab = 248320,
        .k_heads = 16,
        .v_heads = 48,
        .q_heads = 24,
        .kv_heads = 4,
        .eps = 1e-6,
        .tied = false,
        .context = 4096,
        .linear = @splat(false),
    };
    var small = dense; // the 2B's hidden and depth
    small.hidden = 2048;
    small.layers = 24;
    var deep = dense; // 128 layers: a 64-layer stage of it is not the 27B
    deep.layers = 128;
    for ([_]Geometry{ dense, small, deep }, [_]bool{ true, false, false }) |whole, want| {
        try std.testing.expectEqual(want, qualifies(whole));
        for (0..whole.layers) |first| for (first + 1..whole.layers + 1) |end| {
            try std.testing.expectEqual(want, qualifies(try whole.stage(first, end, first == 0)));
        };
    }
}
