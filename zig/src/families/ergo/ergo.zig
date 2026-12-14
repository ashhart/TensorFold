//! Native Amazon Ergo (1.1T MXFP4) family base, synthetic-only: config, MXFP4 layout/reference and pair plan (#5951).
const std = @import("std");
pub const config = @import("config.zig");
pub const mxfp4 = @import("mxfp4.zig");
pub const parallel = @import("parallel.zig");
pub const serving_config = @import("serving_config.zig");
pub const DSparkConfig = serving_config.DSparkConfig;
pub const model_type = serving_config.model_type;
pub const architecture = serving_config.architecture;
pub const formats: []const []const u8 = &.{ "tfq5", "bf16" };

/// Synthetic-only: `Config{}` and `checkAdmission` are checked against `config.synthetic_sample`, not a checkpoint.
pub const synthetic_only = true;
/// The label a report or a caller must carry for this family's config and admission; nothing here is served.
pub const status = "synthetic-only";

test "ergo is synthetic-only: the config and the pair admission come from the sample, not a served checkpoint" {
    try std.testing.expect(synthetic_only);
    try std.testing.expectEqualStrings("synthetic-only", status);
    const c = try config.Config.parseJson(std.testing.allocator, config.synthetic_sample);
    try std.testing.expectEqualDeep(config.Config{}, c);
    // The refusal comes from the sample's geometry alone: one 512 GiB host refuses, the 512 + 256 GiB pair fits.
    const gib: u64 = 1 << 30;
    try std.testing.expectError(error.ErgoRequiresPair, parallel.checkAdmission(c, &.{512 * gib}));
    try parallel.checkAdmission(c, &.{ 512 * gib, 256 * gib });
}

test {
    _ = config;
    _ = mxfp4;
    _ = parallel;
    _ = serving_config;
}
