//! The CUDA host's backend carries the family's planned-proposal service (here so native/cuda.zig stays at 600 lines).
const std = @import("std");
const lanes = @import("lanes");
const Host = @import("cuda.zig").Host;

test "draft sources: CUDA host preserves the calibrated proposal service identity" {
    var target: lanes.fake.Fake = .{ .gpa = std.testing.allocator };
    defer target.deinit();
    var service: lanes.proposal_head.Service = undefined;
    var h: Host = undefined;
    h.inner = target.backend();
    h.inner.proposal_head = &service;
    try std.testing.expect(h.backend().proposal_head.? == &service and h.backend().vtable.proposal_draft == null); // legacy stays legacy until planned callbacks exist
}
