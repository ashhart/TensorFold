//! Calibrated Metal 4 verify latency and speculative cost tables for NemoChonk Nano, Flash BF16, and Flash EXL3.
const lanes = @import("lanes");

pub const mtp_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 9.28 },
    .{ .width = 2, .ms = 10.45 },
    .{ .width = 3, .ms = 11.13 },
    .{ .width = 4, .ms = 11.80 },
    .{ .width = 5, .ms = 12.25 },
    .{ .width = 6, .ms = 12.71 },
    .{ .width = 8, .ms = 13.61 },
    .{ .width = 12, .ms = 16.34 },
    .{ .width = 16, .ms = 18.69 },
};

pub const flash_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 29.70 },
    .{ .width = 2, .ms = 33.55 },
    .{ .width = 3, .ms = 36.40 },
    .{ .width = 4, .ms = 39.00 },
    .{ .width = 5, .ms = 41.20 },
    .{ .width = 6, .ms = 43.30 },
};

pub const flash_lane_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 29.70 },
    .{ .width = 2, .ms = 33.55 },
    .{ .width = 3, .ms = 36.40 },
    .{ .width = 4, .ms = 39.00 },
    .{ .width = 5, .ms = 41.20 },
    .{ .width = 6, .ms = 43.30 },
    .{ .width = 8, .ms = 47.20 },
    .{ .width = 12, .ms = 58.00 },
    .{ .width = 16, .ms = 70.80 },
};

pub const flash_exl3_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 18.44 },
    .{ .width = 2, .ms = 21.67 },
    .{ .width = 3, .ms = 23.75 },
    .{ .width = 4, .ms = 25.82 },
    .{ .width = 5, .ms = 26.70 },
    .{ .width = 6, .ms = 27.60 },
};

pub const flash_exl3_lane_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 18.44 },
    .{ .width = 2, .ms = 21.67 },
    .{ .width = 3, .ms = 23.75 },
    .{ .width = 4, .ms = 25.82 },
    .{ .width = 5, .ms = 26.70 },
    .{ .width = 6, .ms = 27.60 },
    .{ .width = 8, .ms = 29.37 },
    .{ .width = 12, .ms = 32.41 },
    .{ .width = 16, .ms = 35.92 },
};

pub const mtp_lane_costs = mtp_window_costs;
pub const mtp_prior = [_]f64{ 0.72, 0.56, 0.42, 0.30, 0.22, 0.16 };

// Calibrated exact LBF11+MXFP4 FullTarget verify latency (ms) by rows = 1 + M_draft.
pub const verify_ms_table = [17]f32{
    9.28,  9.28,  10.45, 11.13, 11.80, 12.25, 12.71, 13.16, 13.61,
    14.29, 14.98, 15.66, 16.34, 16.93, 17.52, 18.10, 18.69,
};

pub const flash_verify_ms_table = [17]f32{
    30.41, 30.41, 34.51, 37.10, 39.61, 41.80, 44.00, 46.20, 48.35,
    51.80, 55.25, 58.70, 62.14, 67.95, 73.75, 79.55, 85.36,
};

// Calibrated exact 4bpw EXL3 dead-neuron-pruned Flash-422B FullTarget verify latency (ms) by rows = 1 + M_draft.
pub const flash_exl3_verify_ms_table = [17]f32{
    18.44, 18.44, 21.67, 23.75, 25.82, 26.70, 27.60, 28.48, 29.37,
    30.13, 30.89, 31.65, 32.41, 33.29, 34.17, 35.04, 35.92,
};
