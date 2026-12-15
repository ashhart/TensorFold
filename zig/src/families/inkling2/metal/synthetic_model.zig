//! Non-device defaults shared by the synthetic GPU constructor and its raw-memory host regression.
const std = @import("std");
const cfg = @import("../config.zig");
const model_ = @import("model.zig");

pub fn init(m: *model_.Model, config: cfg.Config) void {
    initFor(m, config, std.testing.allocator);
}

pub fn initFor(m: *model_.Model, config: cfg.Config, allocator: std.mem.Allocator) void {
    m.gpa = allocator;
    m.config = config;
    m.batch_reset = false;
    m.relbias_min = @import("relbias_plan.zig").default_min_context; // the production default; a test may lower it
    m.commit_visits = @import("commit.zig").default_visits;
    m.fewer_launches = false; // main's separate launches: the fused visit pipelines load only with a device model
    m.serial_chains = false;
    m.tfq3_tables = null;
    m.tfq3_maps = .empty;
    m.tfq3_bufs = .empty;
    m.tfq3_pipes = null;
    m.tfq3_bytes = 0;
    m.tfq5_tables = null;
    m.tfq5_layers = .empty;
    m.tfq5_pipes = null;
    m.tfq5_bytes = 0;
    m.tfq6 = null;
}
