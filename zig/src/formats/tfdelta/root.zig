//! Model delta packs: one `.tfdelta` file with the bytes that turn one checkpoint folder into another (README.md).
const format = @import("format.zig");
const manifest = @import("manifest.zig");

pub const Pack = format.Pack;
pub const Op = format.Op;
pub const Kind = format.Kind;
pub const Role = format.Role;
pub const Digest = manifest.Digest;
pub const Manifest = manifest.Manifest;
pub const digestOf = manifest.digestOf;
pub const diff = @import("diff.zig").diff;
pub const apply = @import("apply.zig").apply;

test {
    _ = @import("codec_test.zig");
    _ = @import("format_test.zig");
    _ = @import("tfdelta_test.zig");
    _ = @import("refusal_test.zig");
}
