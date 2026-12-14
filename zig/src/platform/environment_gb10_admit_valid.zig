//! Valid parse cases for strict unified-memory admission: both parse; every engine start still refuses 1 by name.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_GB10_STRICT_MEM_ADMIT", .raw = "0", .n = 0 },
            .{ .name = "TF_GB10_STRICT_MEM_ADMIT", .raw = "1", .n = 1 },
        };
    };
}

test {
    _ = @import("environment_gb10_admit.zig");
}
