//! Unified Trellis Quantization (`utq.v1`) format, pinned codebooks, shard and manifest validators.

const std = @import("std");

pub const luts = @import("luts.zig");
pub const format = @import("format.zig");
pub const row_decode = @import("row_decode.zig");
pub const encoder_tags = @import("encoder_tags.zig");
pub const feature_checks = @import("feature_checks.zig");
pub const shard = @import("shard.zig");
pub const shard_meta = @import("shard_meta.zig");
pub const paths = @import("paths.zig");
pub const auxiliary = @import("auxiliary.zig");
pub const manifest = @import("manifest.zig");
pub const manifest_checks = @import("manifest_checks.zig");
pub const manifest_info = @import("manifest_info.zig");
pub const plan = @import("plan.zig");
pub const oracle = @import("oracle.zig");

pub const CodebookId = luts.CodebookId;
pub const Kind = format.Kind;

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(luts);
    std.testing.refAllDecls(format);
    std.testing.refAllDecls(row_decode);
    std.testing.refAllDecls(encoder_tags);
    std.testing.refAllDecls(feature_checks);
    std.testing.refAllDecls(shard);
    std.testing.refAllDecls(paths);
    std.testing.refAllDecls(manifest);
    std.testing.refAllDecls(manifest_checks);
    std.testing.refAllDecls(manifest_info);
    std.testing.refAllDecls(plan);
    std.testing.refAllDecls(oracle);
}
