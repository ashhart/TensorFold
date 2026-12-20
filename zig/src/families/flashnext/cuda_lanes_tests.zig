//! Test registration for Flash Next's native CUDA lanes backend.
const flashnext_geom = @import("cuda_shape.zig");

pub fn Cases(
    comptime S: flashnext_geom.Shape,
    comptime Family: type,
    comptime Cuda: type,
    comptime open: anytype,
    comptime restore: anytype,
    comptime dropLane: anytype,
) type {
    return struct {
        test {
            _ = @import("cuda_images_test.zig").NS(S).Cases(Cuda, open, dropLane);
            _ = @import("cuda_lanes_restore_test.zig").NS(S).Cases(Cuda, open, restore, dropLane);
            _ = @import("cuda_lanes_admission_test.zig").NS(S).Cases(Cuda, open, dropLane);
            _ = @import("cuda_score.zig").NS(S).CapabilityCases(Cuda);
            _ = @import("cuda_lanes_vision_test.zig").NS(S).Cases(Family);
            _ = @import("cuda_lanes_load.zig").NS(S).EnvRefusalCases(Family);
            _ = @import("cuda_lane_costs.zig").NS(S);
        }
    };
}
