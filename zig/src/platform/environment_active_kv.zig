//! Strict cache persistence switches shared by serving backends.
const Rule = @import("environment.zig").Rule;
pub const rules = [_]Rule{
    .{ .name = "TF_ACTIVE_KV_SSD_SPILL", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; worker-owned lossless eviction spill)" },
    .{ .name = "TENSORFOLD_ROWS_SYNC", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; synchronous legacy row writes, incompatible with the worker-owned eviction tier)" },
};

pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_ACTIVE_KV_SSD_SPILL", .raw = "0", .n = 0 },
            .{ .name = "TF_ACTIVE_KV_SSD_SPILL", .raw = "1", .n = 1 },
            .{ .name = "TENSORFOLD_ROWS_SYNC", .raw = "0", .n = 0 },
            .{ .name = "TENSORFOLD_ROWS_SYNC", .raw = "1", .n = 1 },
        };
    };
}
