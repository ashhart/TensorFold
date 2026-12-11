//! The app library's one-stream greedy run (tf_qwen4_greedy) and the helpers its chat sessions share.
const std = @import("std");
const M = @import("metal");
const F = @import("qwen4").family;
const env = F.app_env;
const G = F.metal_gpu.Gpu(M);
const B = G.Storage;
const E = F.engine.Engine(G);

pub const Stats = extern struct {
    load_seconds: f64 = 0,
    prefill_seconds: f64 = 0,
    decode_seconds: f64 = 0,
    decode_tokens_per_second: f64 = 0,
    generated: u32 = 0,
    error_code: i32 = 0,
    error_name: [64]u8 = @splat(0),
    // chat turns only: tokens prefilled this turn, tokens the stream holds after it, prefill rate
    prompt_tokens: u32 = 0,
    context_tokens: u32 = 0,
    prefill_tokens_per_second: f64 = 0,
};

pub const Loader = struct {
    pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, problem: *F.Problem) !G {
        return G.load(a, b, c, problem, .hf);
    }
};

/// malloc for small blocks, whole pages for 1 MiB and up.
pub const split = struct {
    const large = 1 << 20;
    const Alignment = std.mem.Alignment;
    fn pick(len: usize) std.mem.Allocator {
        return if (len >= large) std.heap.page_allocator else std.heap.c_allocator;
    }
    fn alloc(_: *anyopaque, len: usize, alignment: Alignment, ret: usize) ?[*]u8 {
        const a = pick(len);
        return a.vtable.alloc(a.ptr, len, alignment, ret);
    }
    fn resize(_: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret: usize) bool {
        if ((memory.len >= large) != (new_len >= large)) return false;
        const a = pick(memory.len);
        return a.vtable.resize(a.ptr, memory, alignment, new_len, ret);
    }
    fn remap(_: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret: usize) ?[*]u8 {
        if ((memory.len >= large) != (new_len >= large)) return null;
        const a = pick(memory.len);
        return a.vtable.remap(a.ptr, memory, alignment, new_len, ret);
    }
    fn free(_: *anyopaque, memory: []u8, alignment: Alignment, ret: usize) void {
        const a = pick(memory.len);
        a.vtable.free(a.ptr, memory, alignment, ret);
    }
    pub const allocator: std.mem.Allocator = .{ .ptr = undefined, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
};

pub fn now() f64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
    return @as(f64, @floatFromInt(t.sec)) + @as(f64, @floatFromInt(t.nsec)) * 1e-9;
}

pub fn argmax(logits: []const u16) u32 {
    var best: usize = 0;
    var bv: f32 = -std.math.inf(f32);
    for (logits, 0..) |h, i| {
        const v: f32 = @bitCast(@as(u32, h) << 16);
        if (v > bv) {
            bv = v;
            best = i;
        }
    }
    return @intCast(best);
}

/// The memory the engine may plan with.
pub fn roomOn(device: M.Device) u64 {
    const most = device.maxWorkingSet();
    if (most == 0 and @import("builtin").abi == .simulator) return @as(u64, 8) << 30;
    return most -| device.allocated();
}

pub fn run(dir: []const u8, prompt: []const u32, out: []u32, context: usize, stats: *Stats) !void {
    const a = split.allocator;
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const t0 = now();
    const device = try M.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var commands = M.CommandSession.init(a, queue);
    defer commands.deinit() catch {};
    var b: B = .{ .device = device, .queue = queue, .commands = &commands };
    var p: F.Problem = .{};
    const budget = roomOn(device);
    const e = E.open(a, io, dir, &b, .{ .capacity = context, .window = 16, .streams = 1, .budget = budget }, &p, Loader{}) catch |err| {
        if (p.name().len > 0) std.log.err("qwen4 open refused {s}", .{p.name()});
        return err;
    };
    defer e.close() catch {};
    const slot = try e.lease();
    stats.load_seconds = now() - t0;
    // The prompt in 16-token windows, as the server's prompt pass cuts it.
    const t1 = now();
    var at: usize = 0;
    while (at < prompt.len) {
        const end = @min(prompt.len, at + 16);
        try e.forward(&.{.{ .state = &slot.state, .tokens = prompt[at..end] }}, E.NoDraw{}, &p);
        try e.keep(slot, end - at);
        try b.drain();
        at = end;
    }
    const vocab = e.c.vocab;
    const logits: [*]const u16 = @ptrCast(@alignCast(slot.last.contents()));
    var token = argmax(logits[0..vocab]);
    stats.prefill_seconds = now() - t1;
    const t2 = now();
    const gpu0 = commands.gpu_seconds;
    defer std.debug.print("QWEN4_DECODE_GPU_S {d:.3}\n", .{commands.gpu_seconds - gpu0});
    // A quality comparison's two files.
    var forced: []u32 = &.{};
    if (try env.forcedIds()) |path| {
        const f = std.c.fopen(try a.dupeSentinel(u8, path, 0), "rb") orelse return error.Qwen4ForcedIds;
        defer _ = std.c.fclose(f);
        forced = try a.alloc(u32, out.len);
        forced = forced[0..std.c.fread(@ptrCast(forced.ptr), 4, forced.len, f)];
    }
    const dump: ?*std.c.FILE = if (try env.logitsOut()) |path| std.c.fopen(try a.dupeSentinel(u8, path, 0), "wb") orelse return error.Qwen4LogitsOut else null;
    defer if (dump) |f| {
        _ = std.c.fclose(f);
    };
    for (out, 0..) |*o, i| {
        o.* = token;
        stats.generated = @intCast(i + 1);
        if (dump) |f| if (std.c.fwrite(@ptrCast(logits), 2, vocab, f) != vocab) return error.Qwen4LogitsOut;
        if (i + 1 == out.len) break;
        if (i < forced.len) token = forced[i];
        try e.forward(&.{.{ .state = &slot.state, .tokens = &.{token} }}, E.NoDraw{}, &p);
        try e.keep(slot, 1);
        try b.drain();
        token = argmax(logits[0..vocab]);
    }
    stats.decode_seconds = now() - t2;
    if (out.len > 1 and stats.decode_seconds > 0) stats.decode_tokens_per_second = @as(f64, @floatFromInt(out.len - 1)) / stats.decode_seconds;
    try e.release(slot);
}
