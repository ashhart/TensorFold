//! Host invariants for Inkling 2 Mini's CUDA DFlash2 drafter across block_size <= 16 and layers <= 8.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const engine = @import("loop_engine.zig");
const cfg = @import("cuda_dflash2_config.zig");
const round_costs = @import("cuda_round_costs.zig");
const dflash2 = @import("cuda_dflash2.zig");

const Drafter = dflash2.Drafter;
const Lane = dflash2.Lane;

test "DFlash2 CUDA reserved lane initializes every retained K and V byte on its consuming stream" {
    const Probe = struct {
        const abi = cuda.abi;
        var next: u64 = 4096;
        var calls: usize = 0;
        var frees: usize = 0;
        var fail_at: usize = 0;
        var pending: bool = false;
        var pointers: [2 * cfg.max_layers]u64 = undefined;
        var sizes: [2 * cfg.max_layers]usize = undefined;
        var streams: [2 * cfg.max_layers]abi.Stream = undefined;
        var values: [2 * cfg.max_layers]u8 = undefined;
        fn alloc(ptr: *abi.DevicePtr, n: usize) callconv(.c) abi.Result {
            ptr.* = next;
            next += n;
            return 0;
        }
        fn free(_: abi.DevicePtr) callconv(.c) abi.Result {
            std.debug.assert(!pending);
            frees += 1;
            return 0;
        }
        fn fill(ptr: abi.DevicePtr, value: u8, n: usize, stream: abi.Stream) callconv(.c) abi.Result {
            pointers[calls] = ptr;
            sizes[calls] = n;
            streams[calls] = stream;
            values[calls] = value;
            calls += 1;
            if (calls == fail_at) return abi.error_not_ready;
            pending = true;
            return 0;
        }
        fn sync(_: abi.Stream) callconv(.c) abi.Result {
            pending = false;
            return 0;
        }
    };
    Probe.next = 4096;
    Probe.calls = 0;
    Probe.frees = 0;
    Probe.fail_at = 0;
    Probe.pending = false;
    var driver: cuda.Driver = undefined;
    driver.api.cuMemAlloc_v2 = Probe.alloc;
    driver.api.cuMemFree_v2 = Probe.free;
    driver.api.cuMemsetD8Async = Probe.fill;
    driver.api.cuStreamSynchronize = Probe.sync;
    var target: engine.Model = undefined;
    target.d = &driver;
    var d: Drafter = undefined;
    d.config = .{};
    d.target = &target;
    d.s = .{ .d = &driver, .handle = @ptrFromInt(16) };
    d.reserved = 0;
    d.lanes = @splat(null);
    try d.reserve(1);
    defer d.lanes[0].?.deinit();
    try std.testing.expectEqual(@as(usize, 2 * cfg.layers_n), Probe.calls);
    for (d.lanes[0].?.k[0..cfg.layers_n], d.lanes[0].?.v[0..cfg.layers_n], 0..) |key, value, i| {
        for ([_]cuda.DeviceBuffer{ key, value }, 0..) |buffer, j| {
            const at = 2 * i + j;
            try std.testing.expectEqual(buffer.ptr, Probe.pointers[at]);
            try std.testing.expectEqual(buffer.len, Probe.sizes[at]);
            try std.testing.expectEqual(d.s.handle, Probe.streams[at]);
            try std.testing.expectEqual(@as(u8, 0), Probe.values[at]);
        }
    }
    Probe.calls = 0;
    Probe.fail_at = 2;
    try std.testing.expectError(error.NotReady, Lane.init(&driver, d.s, cfg.layers_n));
    try std.testing.expectEqual(@as(usize, 2 * cfg.layers_n), Probe.frees);
    try std.testing.expect(!Probe.pending);

    // 8-layer config initializes 16 ring buffers.
    Probe.calls = 0;
    Probe.frees = 0;
    Probe.fail_at = 0;
    var l8 = try Lane.init(&driver, d.s, cfg.max_layers);
    defer {
        d.s.synchronize() catch {};
        l8.deinit();
    }
    try std.testing.expectEqual(@as(usize, 2 * cfg.max_layers), Probe.calls);
}

test "DFlash2 CUDA stream and scratch accounting cover every fixed ring across block=8 and block=16" {
    try std.testing.expectEqual(@as(usize, 2176), cfg.ring_size);
    try std.testing.expectEqual(@as(usize, 17), dflash2.max_chunks);
    try std.testing.expectEqual(@as(u64, cfg.layers_n * 2 * 2176 * cfg.kv_width * 2), dflash2.streamBytes());
    try std.testing.expectEqual(@as(u64, cfg.max_layers * 2 * 2176 * cfg.kv_width * 2), dflash2.streamBytesFor(cfg.max_layers));
    var expected: u64 = 0;
    for (dflash2.scratchSizes()) |size| expected += size;
    try std.testing.expectEqual(expected, dflash2.scratchBytes());
    var expected16: u64 = 0;
    for (dflash2.scratchSizesFor(cfg.max_block_size)) |size| expected16 += size;
    try std.testing.expectEqual(expected16, dflash2.scratchBytesFor(cfg.max_block_size));
    try std.testing.expect(expected16 > expected);
    try std.testing.expectEqual(@as(usize, cfg.window_size + cfg.max_block_size), cfg.ring_size - 112);
}

test "DFlash2 CUDA shared rounds are priced by the target's timed rows and a serial block a held stream" {
    const a = std.testing.allocator;
    var d: Drafter = undefined;
    d.config = .{};
    d.step_ms = 0.25;
    d.n_shared = 0;
    d.n_lone = 0;
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var wrapped = try lanes.drafted.Drafted.init(a, target.backend(), d.drafter());
    defer wrapped.deinit();
    const target_facts: lanes.Model = .{ .exact_width = 8 };
    const opened = wrapped.facts(target_facts); // at open: one stream reserved, nothing timed, shared rounds plain
    try std.testing.expect(!opened.shared_heads and opened.allocate_shared_drafts and opened.drafts == 7);
    for (&d.shared, round_costs.widths) |*c, w| c.* = .{ .width = w, .ms = 40 + @as(f64, @floatFromInt(w)) };
    d.n_shared = round_costs.widthsFor(4, cfg.block_size);
    d.hold = .{.{ .streams = 1, .depth = 7, .ms = 7.9 }};
    const m = wrapped.facts(target_facts); // the host's reserve wraps the target's own facts again
    try std.testing.expect(m.shared_heads and m.limit_shared_drafts and m.hold_costs.len == 1 and m.window_costs.len == 0);
    try std.testing.expectEqual(@as(f64, 4 * 7.9), lanes.hold_price.holdMs(m.hold_costs, 4, 3)); // serial: a block each
    var c = try lanes.Config.init(a, m, 8, 7);
    defer c.deinit(a);
    try std.testing.expectEqual(@as(?f64, 72), c.shared_costs.get(32)); // shared rounds priced
    try std.testing.expect(c.family_costs.empty()); // a lone round prices as before

    // block=16, layers=8 publishes depth=15, 15-entry prior, and 8-layer stream bytes.
    d.config = .{ .block = 16, .layers = 8 };
    const m16 = wrapped.facts(.{ .exact_width = 16 });
    try std.testing.expectEqual(@as(u32, 15), m16.drafts);
    try std.testing.expectEqual(@as(usize, 15), m16.draft_prior.len);
    try std.testing.expectEqual(@as(usize, @intCast(dflash2.streamBytesFor(8))), d.drafter().facts().stream_bytes);
}

test "Inkling 2 Mini CUDA wires copy_drafts and drafter copy_first consistently with Metal" {
    const a = std.testing.allocator;
    const be = @import("loop_backend.zig");
    var b: be.Backend = undefined;
    b.copy_drafts = true;
    const on = b.facts();
    try std.testing.expect(on.copy_drafts);
    var c_on = try lanes.Config.init(a, on, 16, 7);
    defer c_on.deinit(a);
    try std.testing.expectEqual(@as(u32, 15), c_on.max_copy);
    b.copy_drafts = false;
    const off = b.facts();
    try std.testing.expect(!off.copy_drafts);
    var c_off = try lanes.Config.init(a, off, 16, 7);
    defer c_off.deinit(a);
    try std.testing.expectEqual(@as(u32, 0), c_off.max_copy);
    var d: Drafter = undefined;
    d.config = .{};
    d.step_ms = 0.25;
    d.n_shared = 0;
    d.n_lone = 0;
    try std.testing.expect(d.drafter().facts().copy_first);
    var ds: @import("cuda_dspark.zig").Drafter = undefined;
    ds.context = 4096;
    ds.step_ms = 0;
    ds.n_lone = 0;
    ds.n_shared = 0;
    ds.n_hold = 0;
    const ds_facts = ds.drafter().facts();
    try std.testing.expect(ds_facts.copy_first);
    try std.testing.expect(!ds_facts.shared_heads);
    var shared = try lanes.Config.init(a, try lanes.shared_head_cost_check.attached(on, ds_facts), 16, 7);
    defer shared.deinit(a);
    try std.testing.expect(shared.family_mtp and shared.family_streams and shared.shared_costs.empty());
    try shared.checkSharedPrices();
    try std.testing.expectEqual(@as(i64, 12), ds_facts.copy_match);
}

/// The depth a fresh lone stream drafts under `m` (its prior, its lone window costs if any).
fn loneDepth(m: lanes.Model) !i64 {
    const a = std.testing.allocator;
    var c = try lanes.Config.init(a, m, 8, 7);
    defer c.deinit(a);
    var r: lanes.depth.Rule = .{ .gpa = a, .k = c.k, .prior = c.depth_prior, .most_drafts = c.most_drafts, .family_costs = &c.family_costs, .shared_costs = &c.shared_costs, .mtp_step_ms = c.mtp_step_ms, .plain_guard = c.plain_guard, .node_probabilities = c.node_probabilities, .batch_rows = c.batch_rows };
    defer r.deinit();
    var st: ?lanes.depth.State = null;
    defer if (st) |*x| x.deinit(a);
    return r.depth(.{ .state = &st, .draft_room = 1000, .finished = false, .forced = false, .sampled = true });
}

test "DFlash2 CUDA lone rounds price depths from one slot's timed verify; shared rounds keep their table" {
    const a = std.testing.allocator;
    var d: Drafter = undefined;
    d.config = .{};
    d.step_ms = 8.0 / 7.0;
    d.n_shared = 0;
    d.n_lone = 0;
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var wrapped = try lanes.drafted.Drafted.init(a, target.backend(), d.drafter());
    defer wrapped.deinit();
    var tb: @import("loop_backend.zig").Backend = undefined;
    tb.copy_drafts = true;
    const target_facts = tb.facts();
    try std.testing.expect(target_facts.window_costs_lone and target_facts.window_costs.len == 0);
    // control: without lone costs a lone stream takes the no-cost rule, one draft at a first-depth rate below 0.8
    try std.testing.expectEqual(@as(i64, 1), try loneDepth(wrapped.facts(target_facts)));
    for (&d.shared, round_costs.widths) |*c, w| c.* = .{ .width = w, .ms = 40 + @as(f64, @floatFromInt(w)) };
    d.n_shared = round_costs.widthsFor(4, cfg.block_size);
    d.hold = .{.{ .streams = 1, .depth = 7, .ms = 7.9 }};
    var before = try lanes.Config.init(a, wrapped.facts(target_facts), 8, 7);
    defer before.deinit(a);
    const timed = [_]lanes.config.Cost{ .{ .width = 1, .ms = 30 }, .{ .width = 2, .ms = 33 }, .{ .width = 3, .ms = 36 }, .{ .width = 4, .ms = 40 }, .{ .width = 6, .ms = 46 }, .{ .width = 8, .ms = 52 } };
    d.n_lone = round_costs.chainCosts(&timed, cfg.block_size, &d.lone);
    const m = wrapped.facts(target_facts);
    try std.testing.expectEqual(@as(usize, 8), m.window_costs.len);
    var c = try lanes.Config.init(a, m, 8, 7);
    defer c.deinit(a);
    for (1..9) |rows| try std.testing.expectEqual(d.lone[rows - 1].ms, c.family_costs.get(@intCast(rows)).?);
    try std.testing.expectEqualSlices(?f64, before.shared_costs.slots, c.shared_costs.slots); // shared prices unchanged
    // expected tokens a ms over the prior and verify(d + 1) + one block: depth 4 wins (3 a near second)
    try std.testing.expectEqual(@as(i64, 4), try loneDepth(m));
}
