//! SiOQ v0.9.8 HIP kernel group appended after upstream `zig/build/hip.zig`'s groups.
const Source = @import("hip_groups.zig").Source;

pub const groups = [_]Source{
    .{ .path = "quant/sioq_v098.hip", .strict = true },
};
