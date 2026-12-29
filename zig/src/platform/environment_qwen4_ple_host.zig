//! Qwen4 CUDA PLE environment rules and valid-value rows.
pub fn rules(comptime Rule: type) @TypeOf(Rules(Rule).all) {
    return Rules(Rule).all;
}

fn Rules(comptime Rule: type) type {
    return struct {
        const all = [_]Rule{
            .{ .name = "TF_QWEN4_PLE_HOST_MIB", .scope = .cuda, .kind = .u64, .max = 1 << 20, .forms = "a whole MiB count from 0 to 1048576 (default 0, off; caps the mapped Qwen4 PLE table pages CUDA row reads keep resident)" },
            .{ .name = "TF_QWEN4_PLE_POPULATE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0, 1 prefaults the mapped Qwen4 FP8 PLE table at Linux CUDA load)" },
            .{ .name = "TF_QWEN4_PLE_STAGING_BYTES", .scope = .cuda, .kind = .u64, .min = 4096, .max = 64 << 20, .forms = "a whole byte count from 4096 to 67108864 (default 8388608; bounds pinned PLE upload buffers per CUDA engine)" },
        };
    };
}

pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_QWEN4_PLE_HOST_MIB", .raw = "0", .n = 0 },
            .{ .name = "TF_QWEN4_PLE_HOST_MIB", .raw = "2048", .n = 2048 },
            .{ .name = "TF_QWEN4_PLE_HOST_MIB", .raw = "1048576", .n = 1048576 },
            .{ .name = "TF_QWEN4_PLE_POPULATE", .raw = "0", .n = 0 },
            .{ .name = "TF_QWEN4_PLE_POPULATE", .raw = "1", .n = 1 },
            .{ .name = "TF_QWEN4_PLE_STAGING_BYTES", .raw = "4096", .n = 4096 },
            .{ .name = "TF_QWEN4_PLE_STAGING_BYTES", .raw = "8388608", .n = 8388608 },
            .{ .name = "TF_QWEN4_PLE_STAGING_BYTES", .raw = "67108864", .n = 67108864 },
        };
    };
}
