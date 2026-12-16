//! Valid values for registered native settings.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}
fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_DFLASH2_PRUNED_VOCAB", .raw = "0", .n = 0 },
            .{ .name = "TF_DFLASH2_PRUNED_VOCAB", .raw = "1", .n = 1 },
            .{ .name = "TF_DFLASH2_PRUNED_VOCAB", .raw = "65536", .n = 65536 },
            .{ .name = "TF_DFLASH2_PRUNED_VOCAB", .raw = "98304", .n = 98304 },
            .{ .name = "TF_DFLASH2_PRUNED_VOCAB", .raw = "131072", .n = 131072 },
            .{ .name = "TF_DFLASH2_PRUNED_VOCAB", .raw = "4294967295", .n = 4294967295 },
            .{ .name = "TF_METAL_ASYNC_PLE_STAGE", .raw = "0", .n = 0 },
            .{ .name = "TF_METAL_ASYNC_PLE_STAGE", .raw = "1", .n = 1 },
        };
    };
}
