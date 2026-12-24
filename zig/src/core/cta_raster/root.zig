//! Weight-stationary CTA rasterization and SM-count-aware M/N tile planning; K reduction order never changes.
pub const raster = @import("raster.zig");
pub const tiles = @import("tiles.zig");
pub const Raster = raster.Raster;
pub const Tile = raster.Tile;
pub const Plan = tiles.Plan;
pub const plan = tiles.plan;

test {
    _ = @import("raster_test.zig");
    _ = @import("tiles_test.zig");
    _ = @import("exact_test.zig");
}
