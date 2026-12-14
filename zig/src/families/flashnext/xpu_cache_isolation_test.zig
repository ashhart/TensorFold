//! Baseline captured from current main 609a9e93a2699fba9db941cf5f6cdaa98342e546 on Linux x86_64.
const std = @import("std");
const builtin = @import("builtin");
const ze = @import("ze");
const engine = @import("xpu_engine.zig");
const fwd = @import("xpu_forward.zig");
const st = @import("xpu_state.zig");
const store = @import("xpu_store.zig");
const hc = @import("xpu_host_cache.zig");
const t = std.testing;
const a = t.allocator;
const Expected = struct { runner: usize, dev: usize, engine: usize, constructor: []const u8, vram: []const u8, host: []const u8 };
const Event = struct { kind: u8, bytes: usize, alignment: usize };
var trace: [1024]Event = undefined;
var count: usize = 0;
var reject_runner: bool = false;
var bad: usize = 0;
const Block = struct { data: []align(4096) u8, alive: bool = true };
var blocks: [8]Block = undefined;
var block_count: usize = 0;
pub var allow_events: bool = false;
pub var fail_events: bool = false;
pub var fail_host_at: ?usize = null;
var handles: usize = 0;
var ple: [store.ple_tail_n * 16 * 4 * 2]u8 = undefined;
var last: [16 * 4 * 2]u8 = undefined;

fn event(kind: u8, bytes: usize, alignment: usize) void {
    std.debug.assert(count < trace.len);
    trace[count] = .{ .kind = kind, .bytes = bytes, .alignment = alignment };
    count += 1;
}
fn digest() [64]u8 {
    var h: std.crypto.hash.sha2.Sha256 = .init(.{});
    for (trace[0..count]) |e| {
        var bytes: [17]u8 = undefined;
        bytes[0] = e.kind;
        std.mem.writeInt(u64, bytes[1..9], e.bytes, .little);
        std.mem.writeInt(u64, bytes[9..17], e.alignment, .little);
        h.update(&bytes);
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return std.fmt.bytesToHex(out, .lower);
}
fn alloc(_: *anyopaque, n: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
    event('a', n, alignment.toByteUnits());
    if (reject_runner and n == @sizeOf(fwd.Runner)) return null;
    return a.rawAlloc(n, alignment, ra);
}
fn resize(_: *anyopaque, _: []u8, alignment: std.mem.Alignment, n: usize, _: usize) bool {
    event('r', n, alignment.toByteUnits());
    return false;
}
fn remap(_: *anyopaque, _: []u8, alignment: std.mem.Alignment, n: usize, _: usize) ?[*]u8 {
    event('m', n, alignment.toByteUnits());
    return null;
}
fn free(_: *anyopaque, mem: []u8, alignment: std.mem.Alignment, ra: usize) void {
    event('f', mem.len, alignment.toByteUnits());
    a.rawFree(mem, alignment, ra);
}
fn allocator() std.mem.Allocator {
    return .{ .ptr = &count, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
}
fn hostAlloc(_: ze.H, _: *const ze.HostAllocDesc, bytes: usize, alignment: usize, out: *?*anyopaque) callconv(.c) u32 {
    event('h', bytes, alignment);
    if (fail_host_at == block_count) return 1;
    return make(bytes, out);
}
fn deviceAlloc(_: ze.H, _: *const ze.DeviceAllocDesc, bytes: usize, alignment: usize, _: ze.H, out: *?*anyopaque) callconv(.c) u32 {
    event('d', bytes, alignment);
    return make(bytes, out);
}
fn make(bytes: usize, out: *?*anyopaque) u32 {
    if (block_count == blocks.len) return 1;
    const data = a.alignedAlloc(u8, .fromByteUnits(4096), bytes) catch return 1;
    blocks[block_count] = .{ .data = data };
    block_count += 1;
    out.* = data.ptr;
    return 0;
}
fn memFree(_: ze.H, ptr: ?*anyopaque) callconv(.c) u32 {
    for (blocks[0..block_count]) |*b| if (ptr == @as(*anyopaque, @ptrCast(b.data.ptr))) {
        if (!b.alive) {
            bad += 1;
            return 1;
        }
        event('g', b.data.len, 4096);
        a.free(b.data);
        b.alive = false;
        return 0;
    };
    bad += 1;
    return 1;
}
fn valid(ptr: *const anyopaque, bytes: usize) bool {
    const start = @intFromPtr(ptr);
    for ([_][]const u8{ &ple, &last }) |range| {
        const base = @intFromPtr(range.ptr);
        if (start >= base and start - base <= range.len and bytes <= range.len - (start - base)) return true;
    }
    for (blocks[0..block_count]) |b| if (b.alive) {
        const base = @intFromPtr(b.data.ptr);
        if (start >= base and start - base <= b.data.len and bytes <= b.data.len - (start - base)) return true;
    };
    return false;
}
fn copy(_: ze.H, dst: ?*anyopaque, src: ?*const anyopaque, bytes: usize, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
    event('c', bytes, 0);
    if (!valid(dst.?, bytes) or !valid(src.?, bytes)) {
        bad += 1;
        return 1;
    }
    @memcpy(@as([*]u8, @ptrCast(dst.?))[0..bytes], @as([*]const u8, @ptrCast(src.?))[0..bytes]);
    return 0;
}
fn sync(_: ze.H, _: u64) callconv(.c) u32 {
    event('w', 0, 0);
    return 0;
}
fn destroy(_: ze.H) callconv(.c) u32 {
    event('x', 0, 0);
    return 0;
}
fn pool(_: ze.H, desc: *const ze.EventPoolDesc, _: u32, _: ?[*]ze.H, out: *ze.H) callconv(.c) u32 {
    event('p', desc.count, desc.flags);
    if (!allow_events) {
        bad += 1;
        return 1;
    }
    handles += 1;
    out.* = @ptrFromInt(0x100 + handles);
    return 0;
}
fn makeEvent(_: ze.H, desc: *const ze.EventDesc, out: *ze.H) callconv(.c) u32 {
    if (fail_events and desc.index == 1) return 1;
    event('e', desc.index, 0);
    handles += 1;
    out.* = @ptrFromInt(0x100 + handles);
    return 0;
}
fn signal(_: ze.H, _: ze.H) callconv(.c) u32 {
    event('t', 0, 0);
    return 0;
}
fn wait(_: ze.H, _: u64) callconv(.c) u32 {
    event('q', 0, 0);
    return 0;
}
fn resetEvent(_: ze.H) callconv(.c) u32 {
    event('v', 0, 0);
    return 0;
}
pub fn reset() void {
    count = 0;
    block_count = 0;
    bad = 0;
    handles = 0;
    allow_events = false;
    fail_events = false;
    fail_host_at = null;
}
pub fn requests(kind: u8) usize {
    var n: usize = 0;
    for (trace[0..count]) |v| if (v.kind == kind) {
        n += 1;
    };
    return n;
}
pub fn expectFreed() !void {
    for (blocks[0..block_count]) |b| try t.expect(!b.alive);
    try t.expectEqual(@as(usize, 0), bad);
}
fn dump(label: []const u8) void {
    std.debug.print("CACHE_TRACE {s}", .{label});
    for (trace[0..count]) |v| std.debug.print(" {c}:{d}:{d}", .{ v.kind, v.bytes, v.alignment });
    std.debug.print("\n", .{});
}
fn gpu() !ze.Gpu {
    // The fake Level Zero table loads libc.so.6; std.DynLib does not build on Windows.
    if (builtin.os.tag != .linux or builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    var g: ze.Gpu = .{ .lib = try std.DynLib.open("libc.so.6"), .api = undefined, .driver = null, .device = null, .context = null, .props = undefined };
    g.api.zeMemAllocHost = hostAlloc;
    g.api.zeMemAllocDevice = deviceAlloc;
    g.api.zeMemFree = memFree;
    g.api.zeCommandListAppendMemoryCopy = copy;
    g.api.zeCommandListHostSynchronize = sync;
    g.api.zeEventPoolCreate = pool;
    g.api.zeEventCreate = makeEvent;
    g.api.zeCommandListAppendSignalEvent = signal;
    g.api.zeEventHostSynchronize = wait;
    g.api.zeEventHostReset = resetEvent;
    inline for (.{ "zeEventDestroy", "zeEventPoolDestroy", "zeKernelDestroy", "zeModuleDestroy", "zeCommandListDestroy", "zeContextDestroy" }) |field| @field(g.api, field) = destroy;
    return g;
}

fn constructor(dir: []const u8, host_cache: bool, explicit_zero: bool) ![64]u8 {
    count = 0;
    reject_runner = true;
    defer reject_runner = false;
    var options: engine.Options = .{ .tp = 1, .host_cache = host_cache };
    if (comptime @hasField(engine.Options, "host_cache_fast")) {
        if (explicit_zero) options.host_cache_fast = false;
    }
    try t.expectError(error.OutOfMemory, engine.Engine.init(allocator(), t.io, dir, options));
    dump("constructor");
    return digest();
}

pub fn createFixture(host_cache: bool, explicit_zero: bool) !*fwd.Runner {
    const mem = allocator();
    const r = try mem.create(fwd.Runner);
    var shp = try store.TpShape.forTp(1);
    shp.model.layers = 0;
    shp.model.hidden = 16;
    r.* = .{ .gpa = mem, .io = t.io, .tp = 1, .shp = shp, .max_len = 2, .chunk_cap = 1, .eos = 0, .comm = .{ .tp = 1, .max_bytes = 0 }, .ngram = .{ .gpa = mem, .io = t.io, .hash = undefined, .scale = 1 }, .host_cache = host_cache };
    if (comptime @hasField(fwd.Runner, "host_cache_fast")) {
        if (explicit_zero) r.host_cache_fast = false;
    } else if (comptime @hasDecl(hc, "fast")) {
        try hc.fast.enable(r, false);
    }
    r.devs[0] = .{ .g = try gpu(), .list = @ptrFromInt(1), .model = shp.model, .k = undefined };
    r.gpus[0] = r.devs[0].g;
    r.lists[0] = r.devs[0].list;
    r.acts[0] = undefined;
    r.acts[0].gdn_chunk = null;
    r.own = .{ .cap = 2, .pos = 1, .history = .{ 17, 18 } };
    r.own.ranks[0].ple_tail = &ple;
    r.own.ranks[0].last_streams = &last;
    r.cur = &r.own;
    @memset(&ple, 0x35);
    @memset(&last, 0x9a);
    return r;
}

/// Live PLE then last-stream bytes, in snapshot order.
pub const Payload = [ple.len + last.len]u8;
/// Nonuniform odd bytes, so the zero poison below can never match a saved byte.
pub fn fillPayload() void {
    for (&ple, 0..) |*v, i| v.* = @truncate(i * 2 + 1);
    for (&last, 0..) |*v, i| v.* = @truncate(i * 6 + 0x45);
}
pub fn poisonPayload() void {
    @memset(&ple, 0);
    @memset(&last, 0);
}
pub fn payload() Payload {
    return ple ++ last;
}

fn lifecycle(host_cache: bool, explicit_zero: bool) ![64]u8 {
    reset();
    const r = try createFixture(host_cache, explicit_zero);
    const sn = try st.snapSave(r, 1);
    if (sn.host_slab) |slab| {
        try t.expectEqual(@as(usize, 0), @intFromPtr(slab.ptr) % 4096);
        event('s', slab.len, 4096);
    }
    @memset(&ple, 0);
    @memset(&last, 0);
    try st.snapRestore(r, sn);
    for (ple) |v| try t.expectEqual(@as(u8, 0x35), v);
    for (last) |v| try t.expectEqual(@as(u8, 0x9a), v);
    try t.expectEqual(@as(u32, 1), r.cur.pos);
    try t.expectEqual([2]i64{ 17, 18 }, r.cur.history);
    st.snapDrop(r, sn);
    r.deinit();
    try expectFreed();
    dump(if (host_cache) "host snapshot" else "vram snapshot");
    return digest();
}

test "XPU cache isolation: default constructor and first snapshot match frozen current main" {
    if (builtin.os.tag != .linux or builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const expected = try std.json.parseFromSlice(Expected, a, @embedFile("fixtures/xpu_cache_baseline.json"), .{});
    defer expected.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    const prefix = try constructor(dir, false, false);
    try t.expectEqual(prefix, try constructor(dir, true, false));
    try t.expectEqual(prefix, try constructor(dir, false, true));
    try t.expectEqual(prefix, try constructor(dir, true, true));
    const vram = try lifecycle(false, false);
    try t.expectEqual(vram, try lifecycle(false, true));
    const host = try lifecycle(true, false);
    try t.expectEqual(host, try lifecycle(true, true));
    std.debug.print("CACHE_BASELINE {{\"runner\":{d},\"dev\":{d},\"engine\":{d},\"constructor\":\"{s}\",\"vram\":\"{s}\",\"host\":\"{s}\"}}\n", .{ @sizeOf(fwd.Runner), @sizeOf(store.Dev), @sizeOf(engine.Engine), prefix, vram, host });
    try t.expectEqual(expected.value.runner, @sizeOf(fwd.Runner));
    try t.expectEqual(expected.value.dev, @sizeOf(store.Dev));
    try t.expectEqual(expected.value.engine, @sizeOf(engine.Engine));
    try t.expectEqualStrings(expected.value.constructor, &prefix);
    try t.expectEqualStrings(expected.value.vram, &vram);
    try t.expectEqualStrings(expected.value.host, &host);
}
