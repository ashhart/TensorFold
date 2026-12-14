//! Valid parse cases for the unmerged runtime LoRA switch: both parse; every engine start still refuses 1 by name.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_RUNTIME_LORA_UNMERGED", .raw = "0", .n = 0 },
            .{ .name = "TF_RUNTIME_LORA_UNMERGED", .raw = "1", .n = 1 },
        };
    };
}

test {
    _ = @import("environment_runtime_lora.zig");
}
