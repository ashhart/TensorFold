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
const forward = @import("xpu_forward.zig");
const attention = @import("xpu_attention.zig");
const lanes = @import("lanes");
const state = @import("xpu_state.zig");
const t = std.testing;

const Opened = open_.Opened;

/// What the driver was asked, in order.
const Event = enum { sync, free, splice, picture_free, module_destroy, kernel_destroy, list_destroy, context_destroy };
var events: std.ArrayList(Event) = .empty;
var sync_fails = false;
var next_handle: usize = 0x1000;
var picture: usize = 0; // the encoder's last picture rows
var drain_fails_after_splice = false;
var live: usize = 0;
var copies_fail: usize = 0; // the next copies the driver refuses
var fills_after_copy: usize = 0; // fills refused once a copy was
var fills_fail: usize = 0;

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
    note(if (@intFromPtr(p) == picture) .picture_free else .free);
    live -= 1;
    std.c.free(p);
    return 0;
}

fn appendCopy(_: ze.H, _: ?*anyopaque, src: ?*const anyopaque, _: usize, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
    if (copies_fail > 0) {
        copies_fail -= 1;
        fills_fail = fills_after_copy;
        return 0x70000001;
    }
    if (picture != 0 and @intFromPtr(src) == picture) {
        note(.splice);
        sync_fails = drain_fails_after_splice;
    }
    return 0;
}

fn setArgument(_: ze.H, _: u32, _: usize, _: ?*const anyopaque) callconv(.c) u32 {
    return 0;
}

fn appendLaunch(_: ze.H, _: ze.H, _: *const ze.GroupCount, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
    return 0;
}

fn appendFill(_: ze.H, _: ?*anyopaque, _: *const anyopaque, _: usize, _: usize, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
    if (fills_fail == 0) return 0;
    fills_fail -= 1;
    return 0x70000001;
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
    d.api.zeKernelSetArgumentValue = setArgument;
    d.api.zeCommandListAppendLaunchKernel = appendLaunch;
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
    drain_fails_after_splice = false;
    picture = 0;
    copies_fail = 0;
    fills_after_copy = 0;
    fills_fail = 0;
}

/// Gives every weight under `v` a non-null address nothing reads, and the tile count the dispatchers check.
fn fakeWeights(v: anytype, tiles: u32) void {
    const T = @TypeOf(v.*);
    if (T == u64) v.* = 1 << 32 else switch (@typeInfo(T)) {
        .@"struct" => |s| inline for (s.field_names) |name| {
            if (comptime std.mem.eql(u8, name, "n_tiles")) v.n_tiles = tiles else fakeWeights(&@field(v.*, name), tiles);
        },
        .array => for (v) |*e| fakeWeights(e, tiles),
        .pointer => |ptr| if (ptr.size == .slice) for (v.*) |*e| fakeWeights(e, tiles),
        else => {},
    }
}

/// An open of the tiny Mini up to `made` = 6 (kernels and bump) or 9 (experts, state pool and view as well).
const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    o: *Opened,
    plan: plan_.Plan,

    fn init(f: *Fixture, made: u8, prompt_path: bool) !void {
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
        o.tower = null;
        o.dspark = null;
        o.dspark_weights = null;
        o.c = c;
        o.ck = .{ .gpa = gpa, .io = t.io };
        o.loaded = .{ .text = .{ .gpa = gpa, .c = c, .p = f.plan }, .gpa = gpa, .attn = &.{} };
        const layers = try gpa.alloc(@TypeOf(o.loaded.text.layers[0]), c.text.layers);
        @memset(std.mem.sliceAsBytes(layers), 0);
        o.loaded.text.layers = layers;
        o.loaded.text.attn_queries = try gpa.alloc(u64, c.text.layers);
        @memset(o.loaded.text.attn_queries, 0x1000);
        o.loaded.text.mlp_queries = try gpa.alloc(u64, c.text.layers);
        @memset(o.loaded.text.mlp_queries, 0x1000);
        o.loaded.attn = try gpa.alloc(@TypeOf(o.loaded.attn[0]), c.text.layers);
        @memset(std.mem.sliceAsBytes(o.loaded.attn), 0);
        const arena = try open_.X.Buffer.alloc(.{ .ctx = &o.ctx, .stream = o.stream }, 4096);
        try o.loaded.text.buffers.append(gpa, arena);
        o.kern = try open_.F.load(&o.ctx, .{ .glue = "g", .loop = "l", .attention = .{ "a", "a" }, .proj_p = "p" }, c.text, prompt_path);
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
        try f.init(made, true);
        defer f.deinit();
        reset();
        f.o.deinit();
        try expectDrainedBeforeAnyRelease();
        try t.expectEqual(@as(usize, 0), live);
    }
}

test "inkling2 xpu teardown: a stream that does not drain keeps every allocation, module and the context" {
    var f: Fixture = undefined;
    try f.init(9, true);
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

const B = open_.Backend;

fn encodePicture(ctx: *anyopaque, _: lanes.stream.Image) anyerror!@import("xpu_backend.zig").Picture {
    const o: *Opened = @ptrCast(@alignCast(ctx));
    const rows = try xpu.DeviceBuffer.alloc(&o.ctx, 4096);
    picture = @intFromPtr(rows.ptr);
    return .{ .ptr = rows.ptr, .handle = rows.len };
}

fn freePicture(ctx: *anyopaque, p: @import("xpu_backend.zig").Picture) void {
    const o: *Opened = @ptrCast(@alignCast(ctx));
    var buf: xpu.DeviceBuffer = .{ .ctx = &o.ctx, .ptr = p.ptr, .len = p.handle };
    buf.free();
}

/// The routed experts stand outside what these tests check.
fn noExperts(_: *anyopaque, _: u32, _: forward.Ptr, _: forward.Ptr, _: u32, _: forward.Ptr) anyerror!void {}

/// The lane backend over the fixture's open, with a prompt of up to 64 rows whose first 6 are a picture's.
const Served = struct {
    f: Fixture,
    b: B,
    s: lanes.Stream,
    prompt: [64]u32,
    images: [1]lanes.stream.Image,

    fn init(x: *Served, rows: usize) !void {
        try x.f.init(9, false);
        const o = x.f.o;
        const t_ = o.c.text;
        const stride = @max(attention.slotsFor(o.view.state.global, 1024), attention.slotsFor(o.view.state.sliding, 1024));
        o.x = try forward.Scratch.init(&o.bump, t_, .{ .rows = 64, .entries = 64 * t_.local.q * stride });
        try open_.F.stackNorms(o.stream, o.loaded, &o.x, &o.bump);
        const g = try glue.Geometry.fromText(t_);
        const tiles: u32 = @intCast(g.vocab / 16);
        const w = &o.loaded.text;
        fakeWeights(&w.layers, tiles);
        fakeWeights(&o.loaded.attn, tiles);
        inline for (.{ &w.embed, &w.embed_norm, &w.norm, &w.output_query, &w.unembed, &o.loaded.head_tiles }) |a| fakeWeights(a, tiles);
        x.b = B.init(t.allocator, .{ .stream = o.stream, .k = &o.kern, .loaded = &o.loaded, .x = &o.x, .ex = .{ .ctx = o, .run = noExperts, .decode_rows = 8 }, .pool = &o.pool, .state = &o.view.state, .context = 1024, .vocab = g.vocab, .unpadded = g.unpadded_vocab, .streams = 1, .encoder = .{ .ctx = o, .encode = encodePicture, .free = freePicture } });
        x.prompt = @splat(1);
        x.images = .{.{ .pixels = &.{}, .gh = 2, .gw = 3, .at = 0, .tokens = 6 }};
        x.s = try lanes.Stream.init(t.allocator, .{ .id = "p", .prompt = x.prompt[0..rows], .max_new = 4, .eos = &.{}, .images = &x.images });
    }

    fn prefill(x: *Served) !void {
        return x.b.backend().vtable.prefill(&x.b, &x.s);
    }

    fn deinit(x: *Served) void {
        x.s.deinit(t.allocator);
        x.b.deinit();
        x.f.o.deinit();
        x.f.deinit();
    }
};

/// The picture is freed once, after a drain that follows the queued splice.
fn expectDrainedBeforePictureFree() !void {
    const splice = first(.splice) orelse return error.NoSplice;
    const freed = first(.picture_free) orelse return error.PictureNotFreed;
    try t.expect(splice < freed);
    try t.expect(std.mem.indexOfScalar(Event, events.items[splice..freed], .sync) != null);
    try t.expectEqual(@as(usize, 1), std.mem.count(Event, events.items, &.{.picture_free}));
}

test "inkling2 xpu teardown: a pictured prefill that fails after its splice drains before the picture is freed" {
    var x: Served = undefined;
    reset();
    try x.init(64); // no prompt projections: 64 rows fail at the first one, the splice already queued
    defer x.deinit();
    try t.expectError(error.Inkling2PromptKernels, x.prefill());
    try expectDrainedBeforePictureFree();
}

test "inkling2 xpu teardown: a picture whose drain fails is held until a later drain succeeds" {
    var x: Served = undefined;
    reset();
    try x.init(64);
    defer x.deinit();
    drain_fails_after_splice = true;
    try t.expectError(error.Inkling2PromptKernels, x.prefill());
    try t.expect(first(.picture_free) == null);
    try t.expectEqual(@as(usize, 1), x.b.held.list.items.len);
    sync_fails = false;
    x.b.deinit(); // the shutdown frees what was held
    x.b.held = .{};
    try expectDrainedBeforePictureFree();
}

test "inkling2 xpu teardown: a release and a shutdown drain before they free a served picture" {
    for ([_]bool{ false, true }) |shutdown| {
        var x: Served = undefined;
        reset();
        try x.init(16); // up to 32 rows take the decode projections, so this prefill succeeds
        defer x.deinit();
        try x.prefill();
        try t.expect(first(.picture_free) == null);
        const before = events.items.len;
        if (shutdown) {
            x.b.deinit();
            x.b.lane = @splat(null);
            x.b.held = .{};
        } else x.b.backend().vtable.release(&x.b, &x.s);
        try expectDrainedBeforePictureFree();
        try t.expectEqual(Event.sync, events.items[before]);
    }
}

/// A failed restore over the fixture: 1 fill failing after the copy fails the reset too, 0 lets it zero the slot.
fn resumeAfterFailedRestore(fills: usize) !void {
    var x: Served = undefined;
    reset();
    try x.init(16);
    defer x.deinit();
    x.f.o.pool.used[1] = true; // slot 1 holds the saved first 8 tokens
    var saved: @import("xpu_backend.zig").Saved = .{ .snap = .{ .slot = 1, .at = 8 } };
    x.s.reuse = .{ .saved = &saved, .at = 8 };
    copies_fail = 1; // the restore stops at its first copy, the slot part-written
    fills_after_copy = fills;
    if (fills == 1) {
        try t.expectError(error.ZeFailed, x.prefill());
        try t.expect(x.b.slotOfStream(&x.s) == null and !x.f.o.pool.used[0]);
    } else {
        try x.prefill(); // the prompt runs from 0 over zeroed state
        try t.expect(x.s.reuse_failed and x.s.cached == 0);
        x.b.backend().vtable.release(&x.b, &x.s);
    }
}

test "inkling2 xpu teardown: a failed resume re-zeroes its slot, and a failed re-zero refuses and frees the slot" {
    for ([_]usize{ 0, 1 }) |fills| {
        // in a child: the refused copy and fill are logged as errors, which fail any test that logs them
        const pid = std.c.fork();
        try t.expect(pid >= 0);
        if (pid == 0) std.c._exit(if (resumeAfterFailedRestore(fills)) 0 else |_| 1);
        var status: c_int = 0;
        try t.expectEqual(pid, std.c.waitpid(pid, &status, 0));
        try t.expectEqual(@as(c_int, 0), status);
    }
}
