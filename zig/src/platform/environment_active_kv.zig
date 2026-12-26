//! Strict cache persistence switches shared by serving backends.
const Rule = @import("environment.zig").Rule;
pub const rules = [_]Rule{
    .{ .name = "TF_ACTIVE_KV_SSD_SPILL", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; worker-owned lossless eviction spill)" },
    .{ .name = "TENSORFOLD_ROWS_SYNC", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; synchronous legacy row writes, incompatible with the worker-owned eviction tier)" },
    .{ .name = "TF_SESSION_AUTO_PARK_MS", .scope = .common, .kind = .u32, .first_digit = true, .forms = "whole milliseconds from 0 to 4294967295 (default 0: off; idle agent sessions park at a turn boundary)" },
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
            .{ .name = "TF_SESSION_AUTO_PARK_MS", .raw = "0", .n = 0 },
            .{ .name = "TF_SESSION_AUTO_PARK_MS", .raw = "30000", .n = 30000 },
            .{ .name = "TF_SESSION_AUTO_PARK_MS", .raw = "4294967295", .n = 4294967295 },
        };
    };
}
