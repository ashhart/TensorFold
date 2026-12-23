//! The XPU open's teardown over a recording Level Zero table: drained first, and everything kept when it will not.
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const ze = @import("ze");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const glue = @import("xpu_glue.zig");
const fixtures = @import("config_test.zig");
const open_ = @import("xpu_open.zig");
const forward_state = @import("xpu_forward_state.zig");
const state = @import("xpu_state.zig");
const t = std.testing;

const Opened = open_.Opened;

/// What the driver was asked, in order.
const Event = enum { sync, free, module_destroy, kernel_destroy, list_destroy, context_destroy };
var events: std.ArrayList(Event) = .empty;
var sync_fails = false;
var next_handle: usize = 0x1000;
var live: usize = 0;

fn note(e: Event) void {
    events.append(std.heap.c_allocator, e) catch @panic("OOM");
}

fn handle() ze.H {
    next_handle += 16;
    return @ptrFromInt(next_handle);
}

fn moduleCreate(_: ze.H, _: ze.H, _: *const ze.ModuleDesc, m: *ze.H, _: ?*ze.H) callconv(.c) u32 {
    m.* = handle();
    return 0;
}

fn kernelCreate(_: ze.H, _: *const ze.KernelDesc, k: *ze.H) callconv(.c) u32 {
    k.* = handle();
    return 0;
}

fn groupSize(_: ze.H, _: u32, _: u32, _: u32) callconv(.c) u32 {
    return 0;
}

fn indirectAccess(_: ze.H, _: u32) callconv(.c) u32 {
    return 0;
}

fn allocDevice(_: ze.H, _: *const ze.DeviceAllocDesc, size: usize, _: usize, _: ze.H, p: *?*anyopaque) callconv(.c) u32 {
    p.* = std.c.malloc(@max(size, 1));
    live += 1;
    return 0;
}

fn memFree(_: ze.H, p: ?*anyopaque) callconv(.c) u32 {
    note(.free);
    live -= 1;
    std.c.free(p);
    return 0;
}

fn appendCopy(_: ze.H, _: ?*anyopaque, _: ?*const anyopaque, _: usize, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
    return 0;
}

fn appendFill(_: ze.H, _: ?*anyopaque, _: *const anyopaque, _: usize, _: usize, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
    return 0;
}

fn hostSync(_: ze.H, _: u64) callconv(.c) u32 {
    note(.sync);
    return if (sync_fails) 0x70000001 else 0;
}

fn moduleDestroy(_: ze.H) callconv(.c) u32 {
    note(.module_destroy);
    return 0;
}

fn kernelDestroy(_: ze.H) callconv(.c) u32 {
    note(.kernel_destroy);
    return 0;
}

fn listDestroy(_: ze.H) callconv(.c) u32 {
    note(.list_destroy);
    return 0;
}

fn contextDestroy(_: ze.H) callconv(.c) u32 {
    note(.context_destroy);
    return 0;
}

fn driver() xpu.Driver {
    var d: xpu.Driver = undefined;
    d.api = undefined;
    d.api.zeModuleCreate = moduleCreate;
    d.api.zeKernelCreate = kernelCreate;
    d.api.zeKernelSetGroupSize = groupSize;
    d.api.zeKernelSetIndirectAccess = indirectAccess;
    d.api.zeMemAllocDevice = allocDevice;
    d.api.zeMemFree = memFree;
    d.api.zeCommandListAppendMemoryCopy = appendCopy;
    d.api.zeCommandListHostSynchronize = hostSync;
    d.x.zeCommandListAppendMemoryFill = appendFill;
    d.x.zeModuleDestroy = moduleDestroy;
    d.x.zeKernelDestroy = kernelDestroy;
    d.x.zeCommandListDestroy = listDestroy;
    d.x.zeContextDestroy = contextDestroy;
    d.lib = std.DynLib.open("libc.so.6") catch @panic("no libc"); // a real handle: the open's close unloads it
    return d;
}

fn reset() void {
    events.clearRetainingCapacity();
    sync_fails = false;
}

/// An open of the tiny Mini up to `made` = 6 (kernels and bump) or 9 (experts, state pool and view as well).
const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    o: *Opened,
    plan: plan_.Plan,

    fn init(f: *Fixture, made: u8) !void {
        const gpa = t.allocator;
        f.arena = .init(gpa);
        var why: config.Why = .{};
        const c = try config.parse(f.arena.allocator(), fixtures.tiny_mini, &why);
        var prec: [config.max_layers]plan_.Precision = @splat(.nvfp4);
        f.plan = try plan_.build(&c.text, prec[0..c.text.layers]);
        const o = try gpa.create(Opened);
        f.o = o;
        o.gpa = gpa;
        o.drv = driver();
        o.ctx = .{ .d = &o.drv, .gpu = .{ .lib = o.drv.lib, .api = o.drv.api, .driver = null, .device = null, .context = null, .props = .{} } };
        o.stream = .{ .ctx = &o.ctx, .list = handle() };
        o.stream_ok = true;
        o.c = c;
        o.ck = .{ .gpa = gpa, .io = t.io };
        o.loaded = .{ .text = .{ .gpa = gpa, .c = c, .p = f.plan }, .gpa = gpa, .attn = &.{} };
        const layers = try gpa.alloc(@TypeOf(o.loaded.text.layers[0]), c.text.layers);
        @memset(std.mem.sliceAsBytes(layers), 0);
        o.loaded.text.layers = layers;
        const arena = try open_.X.Buffer.alloc(.{ .ctx = &o.ctx, .stream = o.stream }, 4096);
        try o.loaded.text.buffers.append(gpa, arena);
        o.kern = try open_.F.load(&o.ctx, .{ .glue = "g", .loop = "l", .attention = .{ "a", "a" }, .proj_p = "p" }, c.text, true);
        o.bump = .{ .ctx = &o.ctx, .gpa = gpa };
        _ = try o.bump.alloc(4096);
        _ = try o.bump.alloc(64);
        o.made = 6;
        if (made < 9) return;
        o.exr = try open_.ER.init(gpa, &o.ctx, o.stream, "e", c.text, o.loaded, &o.bump);
        o.made = 7;
        o.pool = try open_.S.init(gpa, .{ .ctx = &o.ctx, .stream = o.stream }, try state.Shape.init(&c.text, &f.plan, 1024), 2);
        o.made = 8;
        o.view = try forward_state.view(gpa, &o.pool);
        o.made = 9;
    }

    fn deinit(f: *Fixture) void {
        f.arena.deinit();
    }
};

fn first(e: Event) ?usize {
    return std.mem.indexOfScalar(Event, events.items, e);
}

fn expectDrainedBeforeAnyRelease() !void {
    const sync = first(.sync) orelse return error.NeverDrained;
    for ([_]Event{ .free, .module_destroy, .kernel_destroy, .list_destroy, .context_destroy }) |e| {
        if (first(e)) |at| try t.expect(sync < at);
    }
    try t.expect(first(.list_destroy).? < first(.context_destroy).?);
}

test "inkling2 xpu teardown: a close and every unwind depth drain the stream before the first release" {
    for ([_]u8{ 6, 9 }) |made| {
        var f: Fixture = undefined;
        try f.init(made);
        defer f.deinit();
        reset();
        f.o.deinit();
        try expectDrainedBeforeAnyRelease();
        try t.expectEqual(@as(usize, 0), live);
    }
}

test "inkling2 xpu teardown: a stream that does not drain keeps every allocation, module and the context" {
    var f: Fixture = undefined;
    try f.init(9);
    defer f.deinit();
    const held = live;
    reset();
    sync_fails = true;
    f.o.deinit();
    for (events.items) |e| try t.expectEqual(Event.sync, e);
    try t.expectEqual(held, live);
    // ownership was kept, so a later close that drains releases it all
    reset();
    f.o.deinit();
    try expectDrainedBeforeAnyRelease();
    try t.expectEqual(@as(usize, 0), live);
}
