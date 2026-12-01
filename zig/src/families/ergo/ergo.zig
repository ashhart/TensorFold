//! Amazon-FMR/Ergo (`ErgoForCausalLM`) family metadata & configuration root.
pub const config = @import("config.zig");
pub const Config = config.Config;
pub const DSparkConfig = config.DSparkConfig;

pub const model_type = config.model_type;
pub const architecture = config.architecture;
pub const formats: []const []const u8 = &.{ "tfq5", "bf16" };

test {
    _ = config;
}
