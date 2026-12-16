//! Dormant Day-0 image contracts (FLUX.3 [klein], Qwen-Image-2.1): config parsing, validation and detection only.
pub const fields = @import("fields.zig");
pub const dtype = @import("dtype.zig");
pub const geometry = @import("geometry.zig");
pub const flux3_klein = @import("flux3_klein.zig");
pub const qwen_image_2_1 = @import("qwen_image_2_1.zig");
pub const scheduler = @import("scheduler.zig");
pub const detect = @import("detect.zig");

test {
    _ = fields;
    _ = dtype;
    _ = geometry;
    _ = flux3_klein;
    _ = qwen_image_2_1;
    _ = scheduler;
    _ = detect;
    _ = @import("config_test.zig");
    _ = @import("schedule_test.zig");
    _ = @import("detect_test.zig");
}
