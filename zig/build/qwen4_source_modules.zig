//! Shared Flash Next inputs for build-time Qwen4 source generators.
pub const geometry = @import("../src/families/flashnext/geometry_source.zig");
pub const hybrid = @import("../src/families/flashnext/hybrid_sources.zig");
pub const hybrid_hc = @import("../src/families/flashnext/hybrid_hc_sources.zig");
pub const hybrid_ple = @import("../src/families/flashnext/hybrid_ple_source.zig");
pub const replay_glue = @import("../src/families/flashnext/replay_glue_source.zig").text;
pub const weight_only_metal_adapter = @import("../src/core/weight_only_metal_impl.zig").Adapter;
pub const weight_only_wide = @import("../src/core/weight_only_wide_metal_impl.zig");
pub const hc_activation_metal_adapter = @import("../src/core/hc_activation_metal_impl.zig").Adapter;
pub const hc_pointwise_metal_adapter = @import("../src/core/hc_pointwise_metal_impl.zig").Adapter;
