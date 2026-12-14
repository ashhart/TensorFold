//! Context.shared and Stream.borrowed against a fake driver: which contexts they retain, make current and release.
const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Context = @import("context.zig").Context;
const Stream = @import("stream.zig").Stream;
const source = @import("copy_source.zig");
const stale: abi.Context = @ptrFromInt(0x5555); // the copy-source owner's context before a test

/// The driver as the calls see it: device n's primary context is 0x1000 + n, and ordinal k names device k + 5.
const Fake = struct {
    var current: abi.Context = null;
    var device_of_current: abi.Device = 0;
    var set_result: abi.Result = abi.success;
    var retains: usize = 0;
    var releases: usize = 0;
    var released: abi.Device = -1;
    var switches: usize = 0;
    var device_reads: usize = 0;
    var streams: usize = 0;

    fn primary(dev: abi.Device) abi.Context {
        return @ptrFromInt(0x1000 + @as(usize, @intCast(dev)));
    }

    fn getCurrent(ctx: *abi.Context) callconv(.c) abi.Result {
        ctx.* = current;
        return abi.success;
    }

    fn getDevice(dev: *abi.Device) callconv(.c) abi.Result {
        device_reads += 1;
        dev.* = device_of_current;
        return abi.success;
    }

    fn deviceGet(dev: *abi.Device, ordinal: c_int) callconv(.c) abi.Result {
        dev.* = ordinal + 5;
        return abi.success;
    }

    var attr_result: abi.Result = abi.success;
    var attr_optin: c_int = 98_304;

    fn deviceAttr(out: *c_int, attr: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
        if (attr != .max_shared_memory_per_block_optin) return 1;
        if (attr_result != abi.success) return attr_result;
        out.* = attr_optin;
        return abi.success;
    }

    fn retain(ctx: *abi.Context, dev: abi.Device) callconv(.c) abi.Result {
        retains += 1;
        ctx.* = primary(dev);
        return abi.success;
    }

    fn release(dev: abi.Device) callconv(.c) abi.Result {
        releases += 1;
        released = dev;
        return abi.success;
    }

    fn setCurrent(ctx: abi.Context) callconv(.c) abi.Result {
        switches += 1;
        if (set_result == abi.success) current = ctx;
        return set_result;
    }

    fn synchronize() callconv(.c) abi.Result {
        return abi.success;
    }

    fn streamCreate(s: *abi.Stream, _: c_uint) callconv(.c) abi.Result {
        streams += 1;
        s.* = null;
        return abi.success;
    }

    var launches: usize = 0;

    fn launchFn(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        launches += 1;
        return abi.success;
    }

    /// A driver whose thread has `ctx` current, on device `dev`; every count starts at zero.
    fn driver(ctx: abi.Context, dev: abi.Device) Driver {
        current = ctx;
        device_of_current = dev;
        set_result = abi.success;
        retains = 0;
        releases = 0;
        released = -1;
        switches = 0;
        device_reads = 0;
        streams = 0;
        launches = 0;
        attr_result = abi.success;
        attr_optin = 98_304;
        var d: Driver = undefined;
        d.func_name = null;
        d.api.cuCtxGetCurrent = getCurrent;
        d.api.cuCtxGetDevice = getDevice;
        d.api.cuDeviceGet = deviceGet;
        d.api.cuDeviceGetAttribute = deviceAttr;
        d.api.cuDevicePrimaryCtxRetain = retain;
        d.api.cuDevicePrimaryCtxRelease_v2 = release;
        d.api.cuCtxSetCurrent = setCurrent;
        d.api.cuCtxSynchronize = synchronize;
        d.api.cuStreamCreate = streamCreate;
        d.api.cuLaunchKernel = launchFn;
        return d;
    }
};

test "Context.view retains the primary, makes it current, then restores the thread's own and drops the retain" {
    const launch = @import("launch.zig");
    var d = Fake.driver(stale, 3);
    source.setCurrent(stale);
    defer source.setCurrent(null);
    const prior_launch = launch.currentContext();
    defer launch.setCurrentContext(prior_launch);
    launch.setCurrentContext(stale);
    var v = try Context.view(&d, 2);
    try std.testing.expectEqual(Fake.primary(7), v.ctx.handle); // ordinal 2 names device 7
    try std.testing.expectEqual(Fake.primary(7), Fake.current);
    try std.testing.expectEqual(Fake.primary(7), launch.currentContext());
    try std.testing.expectEqual(@as(usize, 1), Fake.retains);
    try std.testing.expectEqual(stale, source.current()); // a plan claims no copy source of its own
    v.deinit();
    try std.testing.expectEqual(stale, Fake.current); // the thread's own context is what it was
    try std.testing.expectEqual(stale, launch.currentContext());
    try std.testing.expectEqual(@as(usize, 1), Fake.releases);
    try std.testing.expectEqual(@as(abi.Device, 7), Fake.released);
}

test "Context.shared keeps the host's current primary context, on its own device, and makes nothing current" {
    var d = Fake.driver(Fake.primary(3), 3);
    source.setCurrent(stale);
    defer source.setCurrent(null);
    var c = try Context.shared(&d);
    try std.testing.expectEqual(Fake.primary(3), source.current()); // copy sources from here on carry the host's context
    try std.testing.expectEqual(@as(abi.Device, 3), c.device);
    try std.testing.expectEqual(Fake.primary(3), c.handle);
    try std.testing.expectEqual(@as(usize, 1), Fake.retains);
    try std.testing.expectEqual(@as(usize, 0), Fake.switches);
    c.deinit();
    try std.testing.expectEqual(@as(usize, 1), Fake.releases);
    try std.testing.expectEqual(@as(abi.Device, 3), Fake.released);
    try std.testing.expectEqual(Fake.primary(3), Fake.current);
}

test "Context.shared refuses a current context that is not a primary one and drops the retain it took" {
    const foreign: abi.Context = @ptrFromInt(0x9000);
    var d = Fake.driver(foreign, 2);
    source.setCurrent(stale);
    defer source.setCurrent(null);
    try std.testing.expectError(error.Invalid, Context.shared(&d));
    try std.testing.expectEqual(stale, source.current());
    try std.testing.expectEqual(@as(usize, 1), Fake.retains);
    try std.testing.expectEqual(@as(usize, 1), Fake.releases);
    try std.testing.expectEqual(@as(abi.Device, 2), Fake.released);
    try std.testing.expectEqual(@as(usize, 0), Fake.switches);
    try std.testing.expectEqual(foreign, Fake.current);
}

test "Context.shared with no current context makes device 0's primary current" {
    var d = Fake.driver(null, 0);
    source.setCurrent(stale);
    defer source.setCurrent(null);
    var c = try Context.shared(&d);
    try std.testing.expectEqual(Fake.primary(5), source.current());
    try std.testing.expectEqual(@as(abi.Device, 5), c.device);
    try std.testing.expectEqual(Fake.primary(5), c.handle);
    try std.testing.expectEqual(Fake.primary(5), Fake.current);
    try std.testing.expectEqual(@as(usize, 1), Fake.switches);
    try std.testing.expectEqual(@as(usize, 0), Fake.device_reads);
    c.deinit();
    try std.testing.expectEqual(@as(usize, 1), Fake.releases);
}

test "Context.shared drops device 0's primary when making it current fails" {
    var d = Fake.driver(null, 0);
    Fake.set_result = abi.error_not_ready; // a failure check() returns without logging: an error log fails a test
    source.setCurrent(stale);
    defer source.setCurrent(null);
    try std.testing.expectError(error.NotReady, Context.shared(&d));
    try std.testing.expectEqual(stale, source.current());
    try std.testing.expectEqual(@as(usize, 1), Fake.retains);
    try std.testing.expectEqual(@as(usize, 1), Fake.releases);
    try std.testing.expectEqual(@as(abi.Device, 5), Fake.released);
    try std.testing.expectEqual(@as(abi.Context, null), Fake.current);
}

test "Stream.borrowed carries the caller's handle, null for the legacy stream, and creates no stream" {
    var d = Fake.driver(null, 0);
    const theirs: abi.Stream = @ptrFromInt(0x7000);
    const s = Stream.borrowed(&d, theirs);
    try std.testing.expectEqual(theirs, s.handle);
    try std.testing.expect(s.d == &d);
    try std.testing.expectEqual(@as(abi.Stream, null), Stream.borrowed(&d, null).handle);
    try std.testing.expectEqual(@as(usize, 0), Fake.streams);
}

test "Context.shared records queried smem_optin and falls back to conservative 48 KB floor when attribute query fails" {
    const launch = @import("launch.zig");
    var d = Fake.driver(Fake.primary(3), 3);
    source.setCurrent(stale);
    defer source.setCurrent(null);

    // Attribute succeeds with V100 96 KB opt-in.
    Fake.attr_result = abi.success;
    Fake.attr_optin = 98_304;
    var c1 = try Context.shared(&d);
    try std.testing.expectEqual(@as(u32, 98_304), launch.currentSharedOptin());
    c1.deinit();
    try std.testing.expectEqual(@as(u32, 0), launch.currentSharedOptin());

    // Attribute query fails: still records conservative 48 KB architectural minimum (never fail-open).
    Fake.attr_result = 1;
    var c2 = try Context.shared(&d);
    try std.testing.expectEqual(launch.min_shared_optin, launch.currentSharedOptin());
    c2.deinit();
    try std.testing.expectEqual(@as(u32, 0), launch.currentSharedOptin());
}

test "overlapping Context.init and Context.shared keep smem_optin live until final deinit" {
    const launch = @import("launch.zig");
    const Function = @import("module.zig").Function;
    var d = Fake.driver(null, 5);
    source.setCurrent(stale);
    defer source.setCurrent(null);
    const prior_launch = launch.currentContext();
    defer launch.setCurrentContext(prior_launch);

    var c1 = try Context.init(&d, 0); // ordinal 0 -> device 5, primary 0x1005
    Fake.device_of_current = 5;
    var c2 = try Context.shared(&d);
    try std.testing.expectEqual(c1.handle, c2.handle);
    const f: Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const s = Stream.borrowed(&d, @ptrFromInt(2));
    var a: launch.Args = .{};

    // Dropping the second handle must not clear smem_optin or break launches on the first live handle.
    c2.deinit();
    try std.testing.expectEqual(c1.handle, launch.currentContext());
    try std.testing.expectEqual(@as(u32, 98_304), launch.currentSharedOptin());
    Fake.launches = 0;
    try launch.launch(f, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 }, .shared = 98_304 }, s, &a);
    try std.testing.expectEqual(@as(usize, 1), Fake.launches);
    try std.testing.expectError(error.Invalid, launch.launch(f, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 }, .shared = 98_305 }, s, &a));
    try std.testing.expectEqual(@as(usize, 1), Fake.launches);

    // Dropping the final handle clears smem_optin so subsequent shared > 0 launches fail closed.
    const released_handle = c1.handle;
    c1.deinit();
    try std.testing.expectEqual(@as(abi.Context, null), launch.currentContext());
    try std.testing.expectEqual(@as(u32, 0), launch.currentSharedOptin());
    launch.setCurrentContext(released_handle);
    try std.testing.expectError(error.Invalid, launch.validateDynamicShared(f, 4096));
}

test "Context.view tracks launch.currentContext and restores prior smem_optin enforcement on View.deinit" {
    const launch = @import("launch.zig");
    const Function = @import("module.zig").Function;
    var d = Fake.driver(null, 5);
    source.setCurrent(stale);
    defer source.setCurrent(null);
    const prior_launch = launch.currentContext();
    defer launch.setCurrentContext(prior_launch);

    Fake.attr_optin = 98_304;
    var c1 = try Context.init(&d, 0); // ordinal 0 -> device 5 (96 KB opt-in)
    defer c1.deinit();
    const f: Function = .{ .d = &d, .handle = @ptrFromInt(1) };

    // Before view: c1's 96 KB cap is active.
    try std.testing.expectEqual(c1.handle, launch.currentContext());
    try launch.validateDynamicShared(f, 98_304);
    try std.testing.expectError(error.Invalid, launch.validateDynamicShared(f, 98_305));

    // Inside view of an unrecorded device: currentContext switches and shared > 0 fails closed.
    var v1 = try Context.view(&d, 2); // ordinal 2 -> device 7 (no live Context retain)
    try std.testing.expectEqual(Fake.primary(7), launch.currentContext());
    try std.testing.expectEqual(@as(u32, 0), launch.currentSharedOptin());
    try launch.validateDynamicShared(f, 0);
    try std.testing.expectError(error.Invalid, launch.validateDynamicShared(f, 4096));
    v1.deinit();

    // After View.deinit: c1 is restored with its 96 KB cap intact.
    try std.testing.expectEqual(c1.handle, Fake.current);
    try std.testing.expectEqual(c1.handle, launch.currentContext());
    try std.testing.expectEqual(@as(u32, 98_304), launch.currentSharedOptin());
    try launch.validateDynamicShared(f, 98_304);
    try std.testing.expectError(error.Invalid, launch.validateDynamicShared(f, 98_305));

    // Inside view of another live device with a distinct optin cap (100 KB): its cap applies, then c1 restores.
    Fake.attr_optin = 101_376;
    var c2 = try Context.init(&d, 2); // ordinal 2 -> device 7 (100 KB opt-in)
    defer c2.deinit();
    try c1.makeCurrent();
    var v2 = try Context.view(&d, 2);
    try std.testing.expectEqual(c2.handle, launch.currentContext());
    try launch.validateDynamicShared(f, 101_376);
    try std.testing.expectError(error.Invalid, launch.validateDynamicShared(f, 101_377));
    v2.deinit();
    try std.testing.expectEqual(c1.handle, launch.currentContext());
    try launch.validateDynamicShared(f, 98_304);
    try std.testing.expectError(error.Invalid, launch.validateDynamicShared(f, 98_305));
}

test "View.deinit clears launch.currentContext when cuCtxSetCurrent restore fails and refuses prev's higher cap" {
    const launch = @import("launch.zig");
    const Function = @import("module.zig").Function;
    var d = Fake.driver(null, 5);
    source.setCurrent(stale);
    defer source.setCurrent(null);
    const prior_launch = launch.currentContext();
    defer launch.setCurrentContext(prior_launch);

    Fake.attr_optin = 101_376;
    var c_high = try Context.init(&d, 0); // ordinal 0 -> device 5 (100 KB opt-in)
    defer c_high.deinit();
    Fake.attr_optin = 98_304;
    var c_low = try Context.init(&d, 2); // ordinal 2 -> device 7 (96 KB opt-in)
    defer c_low.deinit();
    const f: Function = .{ .d = &d, .handle = @ptrFromInt(1) };

    // Restore failure when driver stays on a lower-cap viewed context: clears currentContext and enforces lower cap.
    try c_high.makeCurrent();
    try launch.validateDynamicSharedLive(f, 101_376);
    var v_low = try Context.view(&d, 2);
    Fake.set_result = abi.error_not_ready;
    v_low.deinit();
    try std.testing.expectEqual(c_low.handle, Fake.current);
    try std.testing.expectEqual(@as(abi.Context, null), launch.currentContext());
    try std.testing.expectEqual(@as(u32, 0), launch.currentSharedOptin());
    try std.testing.expectError(error.Invalid, launch.validateDynamicSharedLive(f, 101_376));
    try launch.validateDynamicSharedLive(f, 98_304);

    // Restore failure when driver stays on an unrecorded viewed context: shared > 0 fails closed.
    Fake.set_result = abi.success;
    try c_high.makeCurrent();
    var v_unrecorded = try Context.view(&d, 3); // ordinal 3 -> device 8 (unrecorded)
    Fake.set_result = abi.error_not_ready;
    v_unrecorded.deinit();
    try std.testing.expectEqual(Fake.primary(8), Fake.current);
    try std.testing.expectEqual(@as(abi.Context, null), launch.currentContext());
    try std.testing.expectError(error.Invalid, launch.validateDynamicSharedLive(f, 4096));
    try launch.validateDynamicSharedLive(f, 0);
}
