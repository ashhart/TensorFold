test {
    _ = @import("src/families/flashnext/gx.zig");
    _ = @import("src/families/flashnext/backend.zig");
    _ = @import("src/families/flashnext/session_binding.zig");
    _ = @import("src/families/flashnext/single_session_test.zig");
}

test {
    _ = @import("src/families/flashnext/grammar_host_test.zig");
    _ = @import("src/families/flashnext/penalties.zig");
}

test {
    _ = @import("src/families/flashnext/vision_contract.zig");
}

test {
    _ = @import("src/families/flashnext/window_config_test.zig");
}

test {
    _ = @import("flashnext_rotary_bounds_tests.zig");
    _ = @import("contract_bounds_host_test.zig");
}

test {
    _ = @import("flashnext_precise_rotary_test.zig");
    _ = @import("rotary_sweep_tests.zig");
    _ = @import("rotary_receipt_host_test.zig");
    _ = @import("src/families/flashnext/rotary_cache_test.zig");
}

test "Flash Next memory: construction and preflight consume the same prompt sizes" {
    const std = @import("std");
    const mtl = @import("metal");
    const fz = @import("src/families/flashnext/replay.zig");
    const memory = @import("flashnext_memory");
    const Counter = struct {
        shape: memory.shape.Shape = memory.shape.flashnext_125b,
        total: u64 = 0,
        pub fn buffer(c: *@This(), n: usize) error{}!mtl.Buffer {
            c.total += @max(n, 64);
            return undefined;
        }
    };
    var counter: Counter = .{};
    _ = try fz.Prompt.buffers(&counter);
    try std.testing.expectEqual(memory.prompt.bytes(), counter.total);
    try std.testing.expectEqual(@as(u64, 4_400_765_252), counter.total);
    try std.testing.expectEqual(@as(usize, (fz.PLE_TAIL + fz.PMAX) * fz.WIDE * 2), memory.prompt.sizes.cin);

    var counter35: Counter = .{ .shape = memory.shape.qwen4_35b };
    _ = try fz.Prompt.buffers(&counter35);
    try std.testing.expectEqual(memory.prompt.bytesFor(memory.shape.qwen4_35b), counter35.total);
    try std.testing.expectEqual(@as(u64, 3_186_527_556), counter35.total);
    try std.testing.expectEqual(@as(usize, (fz.PLE_TAIL + fz.PMAX) * memory.shape.qwen4_35b.wide() * 2), memory.prompt.sizesFor(memory.shape.qwen4_35b).cin);
}

test "Flash Next memory: 35B text-only session allocations stay within Session.bytesFor" {
    const std = @import("std");
    const mtl = @import("metal");
    const fz = @import("src/families/flashnext/replay.zig");
    const Engine = @import("src/families/flashnext/engine.zig").Engine;
    const Session = @import("src/families/flashnext/session.zig").Session;
    const shape = @import("flashnext_memory").shape;
    const s35 = shape.qwen4_35b;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    mtl.allocator = arena.allocator();
    var run: fz.Run = undefined;
    run.shape = s35;
    run.has_mtp = false;
    run.arena = arena.allocator();
    run.device = .{};
    run.load_limit = 0;
    run.held = .empty;
    run.follow = null;
    run.window = .{ .capacity = 8192 };
    run.sel = .{
        .pool = undefined,
        .scores = undefined,
        .select = undefined,
        .start = .{ .b = try run.device.buffer(64, fz.opts) },
        .starts = .{ .b = try run.device.buffer(64, fz.opts) },
        .sc = .{ .b = try run.device.buffer(64, fz.opts) },
        .keys = .{ .b = try run.device.buffer(64, fz.opts) },
        .complete = .{ .b = try run.device.buffer(64, fz.opts) },
        .ends = .{ .b = try run.device.buffer(64, fz.opts) },
        .counts = .{ .b = try run.device.buffer(64, fz.opts) },
        .sparse = .{ .b = try run.device.buffer(64, fz.opts) },
        .pooled_shape = try run.device.buffer(64, fz.opts),
        .q_shape = try run.device.buffer(64, fz.opts),
        .sc_shape = try run.device.buffer(64, fz.opts),
        .ids_shape = try run.device.buffer(64, fz.opts),
    };
    var model: fz.Model = undefined;
    model.r = &run;
    model.has_mtp = false;
    for (0..s35.layers) |i| model.layers[i].linear = s35.isLinearLayer(i);
    var eng: Engine = undefined;
    eng.r = &run;
    eng.m = &model;
    var sess = try Session.init(std.testing.allocator, &eng, 8192, false);
    defer sess.deinit(std.testing.allocator);
    var actual: u64 = 0;
    for (sess.owned.items) |buf| actual += buf.length();
    const budgeted = Session.bytesFor(s35, false, 8192);
    try std.testing.expect(actual <= budgeted);
    try std.testing.expect(budgeted - actual < (4 << 20));
    try std.testing.expect(sess.select[9] != null and sess.select[10] == null);
}

test {
    _ = @import("flashnext_memory_checkpoint_test.zig");
}

test {
    _ = @import("src/families/flashnext/load_weights_test.zig");
}

test {
    _ = @import("src/families/flashnext/variants_test.zig");
}

test {
    _ = @import("src/families/flashnext/shape_sources_test.zig");
}

test {
    _ = @import("src/families/flashnext/vis_prompt.zig");
}

test {
    _ = @import("flashnext_fsr_tests.zig");
}
