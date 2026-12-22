//! Standalone EXL3 core shim for zig/build/exl3.zig and host tests without the full engine module.
pub const exl3_format = @import("exl3_format.zig");
pub const exl3_load = @import("exl3_load.zig");
pub const exl3_fast_dispatch = @import("exl3_fast_dispatch.zig");

test {
    _ = @import("exl3_rect_test.zig");
}
