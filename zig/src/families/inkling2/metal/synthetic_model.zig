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
    m.tfq3_tables = null;
    m.tfq3_maps = .empty;
    m.tfq3_bufs = .empty;
    m.tfq3_pipes = null;
    m.tfq3_bytes = 0;
    m.tfq5_tables = null;
    m.tfq5_layers = .empty;
    m.tfq5_pipes = null;
    m.tfq5_bytes = 0;
}
