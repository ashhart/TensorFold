//! Optional model-card defaults and a bit-exact sampling contract; serving adapters opt in explicitly.
pub const defaults = @import("defaults.zig");
pub const Mode = defaults.Mode;
pub const SamplingDefaults = defaults.SamplingDefaults;
pub const CardDefaults = defaults.CardDefaults;
pub const parseGenerationConfig = defaults.parseGenerationConfig;
pub const parseMetadata = defaults.parseMetadata;
pub const resolution = @import("resolve.zig");
pub const RequestOverrides = resolution.RequestOverrides;
pub const BiasEntry = resolution.BiasEntry;
pub const ResolvedSampling = resolution.ResolvedSampling;
pub const SamplingDigest = resolution.SamplingDigest;
pub const resolve = resolution.resolve;
pub const canonicalizeBias = resolution.canonicalizeBias;
pub const applyLogitBias = resolution.applyLogitBias;

test {
    _ = @import("mode_sampling_test.zig");
}
