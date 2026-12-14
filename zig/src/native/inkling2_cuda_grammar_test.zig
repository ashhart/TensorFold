//! Actual Mini capability through the CUDA host's offer and the server-facing engine info callback.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const native = @import("cuda.zig");
const F = @import("inkling2").native;
const t = std.testing;

test "Inkling grammar capability: Mini advertises structures through native CUDA and LaneHost info" {
    var mini: @FieldType(F.Owned, "backend") = undefined;
    const backend = mini.backend();
    const offered: api.Info = .{ .structures = native.offersStructures(F, .{ .backend = backend }, .{ .backend = backend }) };
    try t.expect(offered.structures);
    var core: lanes.Engine = undefined;
    core.backend = backend;
    var host: api.LaneHost = undefined;
    host.core = &core;
    host.info_ = offered;
    host.cache = null;
    host.share_store = null;
    const engine = host.engine();
    try t.expect(engine.vtable.info(engine.ctx).structures);
}

test "Inkling grammar capability: absent served callback refuses; Ricursive retains its loaded-backend rule" {
    var mini: @FieldType(F.Owned, "backend") = undefined;
    const backend = mini.backend();
    var refused = backend.vtable.*;
    refused.first_masked = null;
    var no_masks = backend;
    no_masks.vtable = &refused;
    try t.expect(!native.offersStructures(F, .{ .backend = backend }, .{ .backend = no_masks }));
    try t.expect(native.offersStructures(F, .{ .backend = no_masks }, .{ .backend = backend }));
    const Ricursive = struct {
        pub const model_type = "ricursive";
    };
    try t.expect(native.offersStructures(Ricursive, .{ .backend = backend }, .{ .backend = no_masks }));
    try t.expect(!native.offersStructures(Ricursive, .{ .backend = no_masks }, .{ .backend = backend }));
}
