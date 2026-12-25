//! Compiled model images. One `.tfimage` file holds a checkpoint and what each chip needs to run it.
pub const layout = @import("layout.zig");
pub const merkle = @import("merkle.zig");
const builder = @import("builder.zig");
const reader = @import("reader.zig");
pub const signature = @import("signature.zig");
pub const golden = @import("golden.zig");
pub const manifest = @import("manifest.zig");
pub const target = @import("target.zig");

pub const Kind = layout.Kind;
pub const ChipTarget = target.ChipTarget;
pub const Trust = signature.Trust;

pub const Source = builder.Source;
pub const Part = builder.Part;
pub const Input = builder.Input;
pub const build = builder.build;

pub const Section = reader.Section;
pub const Image = reader.Image;
pub const Mapped = reader.Mapped;

test {
    _ = @import("target.zig");
    _ = @import("merkle.zig");
    _ = @import("layout.zig");
    _ = @import("signature.zig");
    _ = @import("manifest.zig");
    _ = @import("golden.zig");
    _ = @import("builder.zig");
    _ = @import("reader.zig");
    _ = @import("image_test.zig");
    _ = @import("tamper_test.zig");
}
