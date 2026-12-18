//! Host memory and draw-call emulator around the actual Mini launch recorder; no model arithmetic runs.
const std = @import("std");
const cuda = @import("cuda");
const abi = cuda.abi;
const rec = @import("loop_graph_recording.zig");
const engine = @import("loop_engine.zig");
const t = std.testing;
var allocations: [128]?[]align(16) u8 = @splat(null);
var original: cuda.Driver = undefined;
var kernels: *const engine.Kernels = undefined;
pub var mask_calls: usize = 0;
pub var draw_calls: usize = 0;
pub const Draw = struct { logits: u64, vocab: u32, rule: u64, meta: u64, offset: i32, out: u64, prob: u64, rows: u32, mask_calls: usize, position: i32 };
pub var draws: [16]Draw = undefined;
pub var mask_words: [16]u32 = undefined;
pub var mask_ptrs: [16]u64 = undefined;
pub var mask_rows: [16]u32 = undefined;
pub var watched: u64 = 0;
pub var unordered: usize = 0;
pub var synchronized = false;
pub var fail_alloc = false;
pub var fail_sync = false;

fn allocate(bytes: usize) ?[]align(16) u8 {
    for (&allocations) |*slot| if (slot.* == null) {
        const mem = t.allocator.alignedAlloc(u8, .@"16", bytes) catch return null;
        @memset(mem, 0);
        slot.* = mem;
        return mem;
    };
    unreachable;
}
fn release(p: u64) void {
    if (p == watched and !synchronized) unordered += 1;
    for (&allocations) |*slot| if (slot.*) |mem| {
        if (@intFromPtr(mem.ptr) == p) {
            t.allocator.free(mem);
            slot.* = null;
            return;
        }
    };
    unreachable;
}
fn span(p: u64, n: usize) ?[]u8 {
    for (allocations) |slot| if (slot) |mem| {
        const start = @intFromPtr(mem.ptr);
        if (p >= start and p - start <= mem.len and n <= mem.len - (p - start))
            return mem[p - start ..][0..n];
    };
    return null;
}
fn memAlloc(out: *u64, bytes: usize) callconv(.c) i32 {
    if (fail_alloc) return abi.error_not_ready;
    out.* = @intFromPtr((allocate(bytes) orelse return abi.error_not_ready).ptr);
    return 0;
}
fn memFree(p: u64) callconv(.c) i32 {
    release(p);
    return 0;
}
fn hostAlloc(out: *?*anyopaque, bytes: usize, _: c_uint) callconv(.c) i32 {
    out.* = (allocate(bytes) orelse return abi.error_not_ready).ptr;
    return 0;
}
fn hostFree(p: ?*anyopaque) callconv(.c) i32 {
    release(@intFromPtr(p));
    return 0;
}
fn upload(dst: u64, src: ?*const anyopaque, n: usize, _: abi.Stream) callconv(.c) i32 {
    const bytes: [*]const u8 = @ptrCast(src.?);
    if (span(dst, n)) |to| @memcpy(to, bytes[0..n]);
    return 0;
}
fn download(dst: ?*anyopaque, src: u64, n: usize) callconv(.c) i32 {
    const bytes: [*]u8 = @ptrCast(dst.?);
    if (span(src, n)) |from| {
        @memcpy(bytes[0..n], from);
    } else {
        const floats: [*]f32 = @ptrCast(@alignCast(dst.?));
        for (floats[0 .. n / 4], 0..) |*x, i| x.* = @floatFromInt(i % 17);
    }
    return 0;
}
fn device(out: *abi.Device) callconv(.c) i32 {
    out.* = 0;
    return 0;
}
fn attribute(out: *c_int, _: abi.DeviceAttribute, _: abi.Device) callconv(.c) i32 {
    out.* = 0;
    return 0;
}
fn sync(s: abi.Stream) callconv(.c) i32 {
    if (fail_sync) return abi.error_not_ready;
    synchronized = true;
    return original.api.cuStreamSynchronize(s);
}
fn arg(comptime T: type, p: ?[*]?*anyopaque, i: usize) T {
    return @as(*const T, @ptrCast(@alignCast(p.?[i].?))).*;
}
fn kernel(f: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, s: abi.Stream, p: ?[*]?*anyopaque, extra: ?[*]?*anyopaque) callconv(.c) i32 {
    if (f == kernels.glue.tobf.handle) {
        const n: usize = @intCast(arg(i32, p, 2));
        const out: [*]u16 = @ptrFromInt(arg(u64, p, 3));
        for (0..gy * n) |i| out[i] = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt(i % n % 17)))) >> 16);
    } else if (f == kernels.grammar_mask.handle) {
        std.debug.assert(bx == 256 and gy == 1 and gz == 1 and shared == 0);
        const v = arg(u32, p, 1);
        const words = arg(u32, p, 3);
        const bits: [*]const u32 = @ptrFromInt(arg(u64, p, 2));
        const logits: [*]u16 = @ptrFromInt(arg(u64, p, 0));
        mask_words[mask_calls] = words;
        mask_ptrs[mask_calls] = @intFromPtr(bits);
        mask_rows[mask_calls] = gx;
        mask_calls += 1;
        synchronized = false;
        for (0..gx) |r| for (0..v) |i| {
            if (bits[r * words + i / 32] & (@as(u32, 1) << @intCast(i % 32)) == 0) logits[r * v + i] = 0xff80;
        };
    } else if (f == kernels.draws.draw_fn.handle) {
        std.debug.assert(bx == 1024 and mask_calls <= 16);
        const v = arg(u32, p, 1);
        const logits: [*]const u16 = @ptrFromInt(arg(u64, p, 0));
        const out: [*]u32 = @ptrFromInt(arg(u64, p, 5));
        for (0..gx) |r| {
            var best: u32 = 0;
            for (1..v) |i| {
                const x: f32 = @bitCast(@as(u32, logits[r * v + i]) << 16);
                const old: f32 = @bitCast(@as(u32, logits[r * v + best]) << 16);
                if (x > old) best = @intCast(i);
            }
            out[r] = best;
        }
        draws[draw_calls] = .{ .logits = arg(u64, p, 0), .vocab = v, .rule = arg(u64, p, 2), .meta = arg(u64, p, 3), .offset = arg(i32, p, 4), .out = arg(u64, p, 5), .prob = arg(u64, p, 6), .rows = gx, .mask_calls = mask_calls, .position = @as(*const i32, @ptrFromInt(arg(u64, p, 3))).* };
        draw_calls += 1;
    }
    return original.api.cuLaunchKernel(f, gx, gy, gz, bx, by, bz, shared, s, p, extra);
}
pub fn driver(k: *const engine.Kernels) cuda.Driver {
    rec.reset();
    kernels = k;
    mask_calls = 0;
    draw_calls = 0;
    watched = 0;
    unordered = 0;
    synchronized = false;
    fail_alloc = false;
    fail_sync = false;
    original = rec.driver();
    var d = original;
    d.api.cuMemAlloc_v2 = memAlloc;
    d.api.cuMemFree_v2 = memFree;
    d.api.cuMemHostAlloc = hostAlloc;
    d.api.cuMemFreeHost = hostFree;
    d.api.cuMemcpyHtoDAsync_v2 = upload;
    d.api.cuMemcpyDtoH_v2 = download;
    d.api.cuCtxGetDevice = device;
    d.api.cuDeviceGetAttribute = attribute;
    d.api.cuStreamSynchronize = sync;
    d.api.cuLaunchKernel = kernel;
    return d;
}
pub fn close(d: *const cuda.Driver) void {
    _ = cuda.copy_source.keepDriver(d);
    cuda.download_stage.closeDriver(d);
    for (allocations) |slot| std.debug.assert(slot == null);
}
