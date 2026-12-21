//! Real checkpoint construction checks that the selected geometry reaches device allocations and CUDA stays unchanged.
const std = @import("std");
const t = std.testing;
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const fit = @import("mapped_admission.zig");
const B = @import("engine_test.zig").B;
fn Gpu(comptime backend: admission.Backend) type {
    return struct {
        pub const Storage = B;
        pub const kind = backend;
        pub fn deinitDrained(_: @This()) void {}
    };
}
fn Loader(comptime backend: admission.Backend) type {
    return struct {
        pub fn load(_: @This(), _: std.mem.Allocator, _: *B, _: *const cfg.Config, _: *cfg.Problem) !Gpu(backend) {
            return .{};
        }
    };
}
test "Qwen4 mapped engine: chosen capacities allocate real slots and CUDA bypasses mapped admission" {
    const a = t.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const text = @embedFile("fixtures/native-dense.json");
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, text, &p);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").write(tmp, mem, &c, false);
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var b: B = .{};
    const E = @import("engine.zig").Engine(Gpu(.metal));
    var o: admission.Options = .{ .capacity = 64, .streams = 2, .budget = 1 << 30 };
    const old = try E.open(a, t.io, path, &b, o, &p, Loader(.metal){});
    const baseline_plan = old.plan;
    const weight = old.plan.weights;
    const mapped = try @import("core").safetensors.mapped_tables.bytes(old.reader.header);
    try old.close();
    try t.expectEqual(@as(usize, 0), b.held);
    try t.expect(mapped > 0);
    const target = try admission.Plan.make(&c, .metal, weight, .{ .capacity = 32, .streams = 1, .budget = o.budget }, &p);
    const limit = target.device + try @import("metal_draw.zig").drawBytes(c.vocab, target.rows, 1);
    o.mapped = .{ .physical = .{ .ram = limit + fit.reserve(mapped), .margin = 0 }, .room = o.budget, .cache = 0 };
    {
        const e = try E.open(a, t.io, path, &b, o, &p, Loader(.metal){});
        defer e.close() catch unreachable;
        try t.expect(e.mapped_selection != null);
        try t.expectEqual(@as(usize, 1), e.o.streams);
        try t.expect(e.o.capacity >= 32 and e.o.capacity < o.capacity);
        try t.expectEqual(e.o.streams, e.slots.len);
        const admitted_layout = try @import("state_layout.zig").Layout.of(&e.c, e.o.capacity);
        try t.expectEqualDeep(admitted_layout, e.slots[0].state.layout);
        try t.expectEqual(try admitted_layout.deviceBytes(e.o.window), e.plan.state);
        var line: [512]u8 = undefined;
        const message = try e.mapped_selection.?.describe(&line);
        try t.expect(std.mem.indexOf(u8, message, "reserve") != null);
        try t.expect(std.mem.indexOf(u8, message, "parallel 2->1") != null);
    }
    try t.expectEqual(@as(usize, 0), b.held);
    o.mapped.?.physical.ram = fit.reserve(mapped);
    {
        const e = try E.open(a, t.io, path, &b, o, &p, Loader(.metal){});
        defer e.close() catch unreachable;
        try t.expectEqualDeep(baseline_plan, e.plan);
        try t.expectEqual(o.streams, e.slots.len);
        try t.expectEqual(o.capacity, e.slots[0].state.layout.capacity);
        try t.expect(e.mapped_selection.?.reserve_unmet);
        var line: [512]u8 = undefined;
        const message = try e.mapped_selection.?.describe(&line);
        for ([_][]const u8{ "prefill may read from disk", "--parallel", "--context", "--prompt-cache-gib" }) |part|
            try t.expect(std.mem.indexOf(u8, message, part) != null);
    }
    try t.expectEqual(@as(usize, 0), b.held);
    const Cu = @import("engine.zig").Engine(Gpu(.cuda));
    var unmapped = o;
    unmapped.mapped = null;
    const plain = try Cu.open(a, t.io, path, &b, unmapped, &p, Loader(.cuda){});
    const plain_plan = plain.plan; // main's plan, input-embedding bytes included
    try plain.close();
    {
        const cu = try Cu.open(a, t.io, path, &b, o, &p, Loader(.cuda){});
        defer cu.close() catch unreachable;
        try t.expect(cu.mapped_selection == null);
        try t.expectEqualDeep(o, cu.o);
        try t.expectEqualDeep(plain_plan, cu.plan);
    }
    try t.expectEqual(@as(usize, 0), b.held);
}
