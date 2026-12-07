//! Native Amazon Ergo (1.1T MXFP4) family base: config, MXFP4 layout/reference, and split-invariant pair plan (#5951).
pub const config = @import("config.zig");
pub const mxfp4 = @import("mxfp4.zig");
pub const parallel = @import("parallel.zig");

test {
    _ = config;
    _ = mxfp4;
    _ = parallel;
}
