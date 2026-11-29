//! The switch's pure pieces (#4816): one owned generation, its readings and the production defaults.
const std = @import("std");
const model_switch = @import("model_switch.zig");
const Generation = @import("model_switch_generation.zig").Generation;
const t = std.testing;
test "switch: the object, the listing and the health gate describe one owned generation" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const gen = try Generation.create(t.allocator);
    defer gen.destroy();
    try gen.adopt(.{ .name = "m", .dir = "/models/m", .model_type = "stub" });
    var sw: model_switch.Switch = .{
        .re = .{ .ctx = undefined, .open = undefined, .close_held = undefined, .replace = undefined },
        .gen = gen,
        .readings = .{ .baseline_bytes = 100, .released_bytes = 60 },
    };
    const obj = try model_switch.object(a, &sw);
    try t.expectEqualStrings("model_switch", obj.strField("object").?);
    try t.expectEqualStrings("ready", obj.strField("state").?);
    try t.expectEqualStrings("m", obj.strField("model").?);
    try t.expect(obj.get("problem") == null);
    sw.problem = "why";
    try t.expectEqualStrings("why", (try model_switch.object(a, &sw)).strField("problem").?);
    // a switch between models lists nothing until it is READY again
    sw.state.store(.unloading, .release);
    try t.expectEqual(@as(usize, 0), model_switch.modelIds(&sw).len);
    sw.state.store(.ready, .release);
    try t.expectEqual(@as(usize, 1), model_switch.modelIds(&sw).len);
    try t.expectEqualStrings("m", model_switch.modelIds(&sw)[0]);
    try t.expect(@import("model_switch_install.zig").healthy(&sw));
    sw.state.store(.switch_failed, .release);
    try t.expect(!@import("model_switch_install.zig").healthy(&sw));
}

test "switch: a generation owns its own bytes, so a staged candidate can never restage the served model" {
    var stage = std.heap.ArenaAllocator.init(t.allocator);
    defer stage.deinit();
    const a = stage.allocator();
    const served = try Generation.create(t.allocator);
    defer served.destroy();
    try served.adopt(.{ .name = "model-b", .dir = a.dupe(u8, "/models/model-b") catch unreachable, .model_type = "stub" });
    const staged = try Generation.create(t.allocator);
    defer staged.destroy();
    var path: [256]u8 = undefined;
    @memcpy(path[0..10], "/models/ca");
    try staged.adopt(.{ .name = "model-c", .dir = path[0..10], .model_type = "stub" });
    // the served generation keeps its own length and bytes while the staged one is discarded
    try t.expectEqualStrings("model-b", served.name);
    try t.expectEqualStrings("/models/model-b", served.dir);
    try t.expect(served.idsOf().len == 1 and std.mem.eql(u8, served.idsOf()[0], "model-b"));
}

test "switch: a switch is claimed once, names its state and starts from the production defaults" {
    var sw: model_switch.Switch = .{ .re = .{ .ctx = undefined, .open = undefined, .close_held = undefined, .replace = undefined } };
    try t.expect(!model_switch.switching(&sw));
    try t.expect(sw.busy.swap(true, .acq_rel) == false);
    try t.expect(sw.busy.swap(true, .acq_rel) == true);
    // `gpa.create` hands back undefined bytes: every field a switch reads before its first write keeps this default
    try t.expect(sw.gen == null and sw.gens.items.len == 0);
    try t.expectEqual(@as(u64, 0), sw.readings.baseline_bytes);
    try t.expectEqual(@as(u64, 0), sw.readings.released_bytes);
    try t.expect(!sw.readings.started and !sw.readings.engine_closed and !sw.readings.release_ok);
    try t.expect(sw.history_len == 0 and sw.problem.len == 0 and sw.owned_baseline == null);
    sw.state.store(.draining, .release);
    try t.expect(model_switch.switching(&sw));
    try t.expectEqual(model_switch.State.draining, sw.state.load(.acquire));
}
