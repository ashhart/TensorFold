//! Shared GLM owners for recording-only contract tests.
pub const moe_route = @import("src/core/moe_route.zig");
pub const glm = struct {
    pub const kernels = @import("src/families/glm/kernels.zig");
    pub const wide = @import("src/families/glm/wide.zig");
    pub const affine = @import("src/families/glm/affine.zig");
};
