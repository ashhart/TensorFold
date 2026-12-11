//! The native family's readiness source reaches the real lane host without a device.
const std = @import("std");
const api = @import("engine_api");
const Phase = @import("cuda").startup_watch.Phase;
const lanes = @import("lanes");

pub fn check(comptime Host: type, comptime readiness: anytype, comptime serve: anytype) !void {
    const gpa = std.testing.allocator;
    const Family = struct {
        available: std.atomic.Value(bool) = .init(true),
        phases: [2]Phase = undefined,
        notes: usize = 0,
        pub fn startup_phase(ctx: *anyopaque, phase: Phase) void {
            const f: *@This() = @ptrCast(@alignCast(ctx));
            f.phases[f.notes] = phase;
            f.notes += 1;
        }
        pub fn healthy(ctx: *anyopaque) bool {
            const f: *@This() = @ptrCast(@alignCast(ctx));
            return f.available.load(.acquire);
        }
        fn release(_: *anyopaque) void {}
        fn event(_: *anyopaque, _: api.Id, _: *const api.Event) void {
            @panic("an unavailable family must refuse admission");
        }
    };
    var family: Family = .{};
    var backend: lanes.fake.Fake = .{ .gpa = gpa };
    defer backend.deinit();
    const h = try gpa.create(Host);
    defer gpa.destroy(h);
    h.* = .{ .gpa = gpa, .gpu = null, .family = &family, .release = Family.release, .inner = backend.backend(), .vtable = undefined, .cfg = undefined, .clock = undefined, .core = undefined, .host = undefined };
    readiness(h, struct {}); // existing families need no readiness callback
    try std.testing.expect(h.health == null);
    try std.testing.expect(h.startup_phase == null);
    readiness(h, Family);
    try serve(h, std.testing.io, .{ .exact_width = 8 }, 8, .{ .lanes = 2 }, null, 0);
    try std.testing.expectEqual(@as(usize, 2), family.notes);
    try std.testing.expectEqual(Phase.calibration, family.phases[0]);
    try std.testing.expectEqual(Phase.ready, family.phases[1]);
    defer {
        h.host.stop();
        h.core.deinit();
        h.cfg.deinit(gpa);
    }
    const engine = h.host.engine();
    var status: api.Status = .{};
    engine.status(&status, &.{});
    try std.testing.expect(status.healthy);
    family.available.store(false, .release);
    engine.status(&status, &.{});
    try std.testing.expect(!status.healthy);
    const request: api.Request = .{ .prompt = &.{1}, .max_tokens = 1 };
    try std.testing.expectError(error.Closed, engine.submit(1, &request, .{ .ctx = &family, .event = Family.event }));
    family.available.store(true, .release);
    engine.status(&status, &.{});
    try std.testing.expect(status.healthy);
    engine.drain();
    engine.status(&status, &.{});
    try std.testing.expect(!status.healthy);
    try eager(Host, serve);
    try failedStartup(Host, readiness, serve);
}

fn eager(comptime Host: type, comptime serve: anytype) !void {
    const gpa = std.testing.allocator;
    const Probe = struct {
        threadlocal var opening: bool = false;
        calls: usize = 0,
        costs: [64]lanes.config.Cost = undefined,
        fn run(ctx: *anyopaque) !lanes.drafter.Facts {
            try std.testing.expect(opening);
            const p: *@This() = @ptrCast(@alignCast(ctx));
            p.calls += 1;
            return .{ .depth = 63, .step_ms = 1, .window_costs = &p.costs, .lane_costs = &p.costs };
        }
        fn release(_: *anyopaque) void {}
    };
    var probe: Probe = .{};
    for (&probe.costs, 1..) |*cost, rows| cost.* = .{ .width = @intCast(rows), .ms = @floatFromInt(rows) };
    var backend: lanes.fake.Fake = .{ .gpa = gpa };
    defer backend.deinit();
    const h = try gpa.create(Host);
    defer gpa.destroy(h);
    const facts: lanes.Model = .{ .exact_width = 64, .batch_rows = 128 };
    h.* = .{ .gpa = gpa, .gpu = null, .family = &probe, .release = Probe.release, .inner = backend.backend(), .vtable = undefined, .cfg = undefined, .clock = undefined, .core = undefined, .host = undefined, .served = .{ .backend = backend.backend(), .facts = facts, .stream_bytes = 0, .prepare = .{ .ctx = &probe, .run = Probe.run } } };
    Probe.opening = true;
    defer Probe.opening = false;
    try serve(h, std.testing.io, facts, 64, .{ .lanes = 1 }, null, 0);
    defer {
        h.host.stop();
        h.core.deinit();
        h.cfg.deinit(gpa);
    }
    try std.testing.expectEqual(@as(usize, 1), probe.calls);
    try std.testing.expect(h.served.prepare == null);
    for (probe.costs) |cost| try std.testing.expectEqual(@as(?f64, cost.ms), h.cfg.family_costs.get(cost.width));
    var status: api.Status = .{};
    h.host.engine().status(&status, &.{});
    try std.testing.expect(status.healthy and !status.warming);
    try std.testing.expectEqual(@as(usize, 1), probe.calls);
}

/// Real native readiness composes the context fault with family readiness and the LaneHost admission check.
pub fn context(comptime H: type, comptime serve: anytype) !void {
    const cuda = @import("cuda");
    const Gpu = @import("cuda_load_gpu.zig").Gpu;
    const Fake = struct {
        fn device(out: *cuda.abi.Device, _: c_int) callconv(.c) cuda.abi.Result {
            out.* = 0;
            return 0;
        }
        fn attr(out: *c_int, a: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
            if (a != .max_shared_memory_per_block_optin) return 1;
            out.* = 98_304;
            return 0;
        }
        fn retain(out: *cuda.abi.Context, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
            out.* = @ptrFromInt(0x3254);
            return 0;
        }
        fn current(_: cuda.abi.Context) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn release(_: cuda.abi.Device) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn sync() callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn event(_: *anyopaque, _: api.Id, _: *const api.Event) void {
            @panic("faulted CUDA must refuse queue admission");
        }
    };
    var gpu: Gpu = undefined;
    gpu.driver.api.cuDeviceGet = Fake.device;
    gpu.driver.api.cuDeviceGetAttribute = Fake.attr;
    gpu.driver.api.cuDevicePrimaryCtxRetain = Fake.retain;
    gpu.driver.api.cuCtxSetCurrent = Fake.current;
    gpu.driver.api.cuDevicePrimaryCtxRelease_v2 = Fake.release;
    gpu.driver.api.cuCtxSynchronize = Fake.sync;
    const previous = cuda.copy_source.current();
    defer cuda.copy_source.setCurrent(previous);
    gpu.ctx = try cuda.Context.init(&gpu.driver, 0);
    defer gpu.ctx.deinit();
    const a = std.testing.allocator;
    var backend: lanes.fake.Fake = .{ .gpa = a };
    defer backend.deinit();
    var dummy: u8 = 0;
    var h: H = .{ .gpa = a, .gpu = &gpu, .family = &dummy, .release = undefined, .inner = backend.backend(), .vtable = undefined, .cfg = undefined, .clock = undefined, .core = undefined, .host = undefined };
    try serve(&h, std.testing.io, .{}, 1, .{ .lanes = 1 }, null, 0);
    defer {
        h.host.stop();
        h.core.deinit();
        h.cfg.deinit(a);
    }
    const engine = h.host.engine();
    var status: api.Status = .{};
    engine.status(&status, &.{});
    try std.testing.expect(status.healthy);
    try std.testing.expectError(error.CudaContextLost, gpu.driver.result(700));
    try gpu.driver.result(0); // a later successful query cannot repair the context
    engine.status(&status, &.{});
    try std.testing.expect(!status.healthy);
    const request: api.Request = .{ .prompt = &.{1}, .max_tokens = 1 };
    try std.testing.expectError(error.Closed, engine.submit(1, &request, .{ .ctx = &dummy, .event = Fake.event }));
    try std.testing.expectEqual(@as(usize, 0), h.host.queued.items.len);
}

test "CUDA context health: sticky driver failure reaches native status and refuses admission" {
    const Host = @import("cuda.zig").Host;
    try context(Host, Host.serve);
}

fn failedStartup(comptime Host: type, comptime readiness: anytype, comptime serve: anytype) !void {
    const Family = struct {
        phases: [2]Phase = undefined,
        count: usize = 0,
        pub fn startup_phase(ctx: *anyopaque, p: Phase) void {
            const f: *@This() = @ptrCast(@alignCast(ctx));
            f.phases[f.count] = p;
            f.count += 1;
        }
        fn prepare(_: *anyopaque) !lanes.drafter.Facts {
            return error.InjectedCalibration;
        }
        fn release(_: *anyopaque) void {}
    };
    const a = std.testing.allocator;
    var family: Family = .{};
    var backend: lanes.fake.Fake = .{ .gpa = a };
    defer backend.deinit();
    const h = try a.create(Host);
    defer a.destroy(h);
    const facts: lanes.Model = .{ .exact_width = 8 };
    h.* = .{ .gpa = a, .gpu = null, .family = &family, .release = Family.release, .inner = backend.backend(), .vtable = undefined, .cfg = undefined, .clock = undefined, .core = undefined, .host = undefined, .served = .{ .backend = backend.backend(), .facts = facts, .stream_bytes = 0, .prepare = .{ .ctx = &family, .run = Family.prepare } } };
    readiness(h, Family);
    try std.testing.expectError(error.InjectedCalibration, serve(h, std.testing.io, facts, 8, .{ .lanes = 2 }, null, 0));
    try std.testing.expectEqual(@as(usize, 2), family.count);
    try std.testing.expectEqualSlices(Phase, &.{ .calibration, .failed }, &family.phases);
}
