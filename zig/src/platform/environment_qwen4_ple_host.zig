//! The TF_QWEN4_PLE_HOST_MIB and TF_QWEN4_PLE_POPULATE rules and rows, chained by environment_qwen4_lazy.zig.
pub fn rules(comptime Rule: type) @TypeOf(Rules(Rule).all) {
    return Rules(Rule).all;
}

fn Rules(comptime Rule: type) type {
    return struct {
        const all = [_]Rule{
            .{ .name = "TF_QWEN4_PLE_HOST_MIB", .scope = .cuda, .kind = .u64, .max = 1 << 20, .forms = "a whole MiB count from 0 to 1048576 (default 0, off; caps the mapped Qwen4 PLE table pages CUDA row reads keep resident)" },
            .{ .name = "TF_QWEN4_PLE_POPULATE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0, 1 prefaults the mapped Qwen4 FP8 PLE table at Linux CUDA load)" },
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
        };
    };
}
