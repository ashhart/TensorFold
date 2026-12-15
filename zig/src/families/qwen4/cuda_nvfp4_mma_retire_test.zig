//! A failed NVFP4 mma layer load retires its buffers once, and only after packing and default-stream copies complete.
const std = @import("std");
const cuda = @import("cuda");
const retire = @import("cuda_nvfp4_mma_retire.zig").retire;
const abi = cuda.abi;

const inference: abi.Stream = @ptrFromInt(0x5000);

/// The driver's waits: each stream clears only its own work, the context clears both; queued failures come first.
const Mock = struct {
    var default_pending = false;
    var stream_pending = false;
    var default_fails: usize = 0;
    var stream_fails: usize = 0;
    var ctx_fails: usize = 0;
    var default_waits: usize = 0;
    var stream_waits: usize = 0;
    var ctx_waits: usize = 0;

    fn init() cuda.Driver {
        default_pending = false;
        stream_pending = false;
        default_fails = 0;
        stream_fails = 0;
        ctx_fails = 0;
        default_waits = 0;
        stream_waits = 0;
        ctx_waits = 0;
        Hook.reset();
        var d: cuda.Driver = undefined;
        d.api.cuMemcpyHtoD_v2 = copy;
        d.api.cuStreamSynchronize = sync;
        d.api.cuCtxSynchronize = context;
        d.api.cuGetErrorName = name;
        d.api.cuGetErrorString = name;
        return d;
    }
    fn copy(_: abi.DevicePtr, _: ?*const anyopaque, _: usize) callconv(.c) abi.Result {
        default_pending = true;
        return 0;
    }
    fn sync(s: abi.Stream) callconv(.c) abi.Result {
        if (s == null) {
            default_waits += 1;
            if (default_fails > 0) {
                default_fails -= 1;
                return abi.error_not_ready;
            }
            default_pending = false;
        } else {
            std.debug.assert(s == inference);
            stream_waits += 1;
            if (stream_fails > 0) {
                stream_fails -= 1;
                return abi.error_not_ready;
            }
            stream_pending = false;
        }
        return 0;
    }
    fn context() callconv(.c) abi.Result {
        ctx_waits += 1;
        if (ctx_fails > 0) {
            ctx_fails -= 1;
            return abi.error_not_ready;
        }
        default_pending = false;
        stream_pending = false;
        return 0;
    }
    fn name(_: abi.Result, out: *?[*:0]const u8) callconv(.c) abi.Result {
        out.* = "mock";
        return 0;
    }
};

/// An owner's sub-allocator: counts allocations and frees, and frees made while any copy or packing was pending.
const Hook = struct {
    var live: [8]bool = @splat(false);
    var allocs: usize = 0;
    var frees: usize = 0;
    var early: usize = 0;
    var ctx: u8 = 0;

    fn reset() void {
        live = @splat(false);
        allocs = 0;
        frees = 0;
        early = 0;
    }
    fn alloc(_: *anyopaque, _: usize) ?abi.DevicePtr {
        live[allocs] = true;
        allocs += 1;
        return 0x100000 * @as(abi.DevicePtr, allocs);
    }
    fn free(_: *anyopaque, p: abi.DevicePtr) bool {
        const i: usize = @intCast(p / 0x100000 - 1);
        if (i >= live.len or !live[i]) return false;
        live[i] = false;
        frees += 1;
        if (Mock.default_pending or Mock.stream_pending) early += 1;
        return true;
    }
    fn hook() cuda.memory.Hook {
        return .{ .ctx = &ctx, .alloc = alloc, .free = free };
    }
};

/// The loader's two buffers, and a staging upload whose copy is accepted while packing is queued on the stream.
fn failedLoad(d: *const cuda.Driver, upload_fails: usize) !struct { buf: cuda.DeviceBuffer, dev: cuda.DeviceBuffer } {
    var buf = try cuda.DeviceBuffer.allocVia(d, 4096, Hook.hook());
    errdefer buf.free();
    const dev = try cuda.DeviceBuffer.allocVia(d, 4096, Hook.hook());
    Mock.stream_pending = true;
    Mock.default_fails = upload_fails;
    const bytes: [64]u8 = @splat(3);
    try std.testing.expectError(error.NotReady, dev.upload(0, &bytes));
    try std.testing.expect(Mock.default_pending);
    return .{ .buf = buf, .dev = dev };
}

fn retiredOnce() !void {
    try std.testing.expectEqual(@as(usize, 2), Hook.allocs);
    try std.testing.expectEqual(@as(usize, 2), Hook.frees);
    try std.testing.expectEqual(@as(usize, 0), Hook.early);
    try std.testing.expect(!Hook.live[0] and !Hook.live[1]);
    try std.testing.expect(!Mock.default_pending and !Mock.stream_pending);
    try std.testing.expectEqual(@as(usize, 0), cuda.copy_source.retained());
}

test "Qwen4 NVFP4 mma: a completed inference-stream wait does not retire a buffer whose default-stream copy is pending" {
    var d = Mock.init();
    var l = try failedLoad(&d, 1);
    // The candidate's cleanup: an ignored inference-stream wait, then the free, recycles a destination still written.
    cuda.Stream.borrowed(&d, inference).synchronize() catch {};
    l.dev.free();
    try std.testing.expectEqual(@as(usize, 1), Hook.early);
    try d.synchronize();
    l.buf.free();
    try std.testing.expectEqual(@as(usize, 0), cuda.copy_source.retained());
}

test "Qwen4 NVFP4 mma: a failed default-stream wait after a good inference-stream wait drains the context first" {
    var d = Mock.init();
    var l = try failedLoad(&d, 2);
    const stream = cuda.Stream.borrowed(&d, inference);
    retire(cuda, &d, stream, &l.dev);
    try std.testing.expectEqual(@as(usize, 1), Hook.frees);
    try std.testing.expectEqual(@as(usize, 1), Mock.ctx_waits);
    retire(cuda, &d, stream, &l.buf);
    try std.testing.expectEqual(@as(usize, 1), Mock.ctx_waits);
    try std.testing.expectEqual(@as(usize, 2), Mock.stream_waits);
    try retiredOnce();
}

test "Qwen4 NVFP4 mma: a failed inference-stream wait is completed by the context before either buffer is freed" {
    var d = Mock.init();
    var l = try failedLoad(&d, 1);
    Mock.stream_fails = 1;
    const stream = cuda.Stream.borrowed(&d, inference);
    retire(cuda, &d, stream, &l.dev);
    retire(cuda, &d, stream, &l.buf);
    try std.testing.expectEqual(@as(usize, 1), Mock.ctx_waits);
    try retiredOnce();
}

test "Qwen4 NVFP4 mma: failed inference and default waits each complete through their own context wait" {
    var d = Mock.init();
    var l = try failedLoad(&d, 2);
    Mock.stream_fails = 1;
    const stream = cuda.Stream.borrowed(&d, inference);
    retire(cuda, &d, stream, &l.dev);
    try std.testing.expectEqual(@as(usize, 2), Mock.ctx_waits);
    retire(cuda, &d, stream, &l.buf);
    try std.testing.expectEqual(@as(usize, 2), Mock.ctx_waits);
    try retiredOnce();
}

const Child = struct {
    extern "c" fn fork() c_int;
    extern "c" fn kill(c_int, c_int) c_int;
};

/// In a child: a load whose `which` waits never complete must exit 1 inside retire, before the hook frees anything.
fn stops(which: enum { inference, default }) !void {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // the child process comes from fork
    const pid = Child.fork();
    if (pid < 0) return error.ForkFailed;
    if (pid == 0) {
        var d = Mock.init();
        var l = failedLoad(&d, 1) catch std.c._exit(8);
        Mock.ctx_fails = 100;
        switch (which) {
            .inference => Mock.stream_fails = 100,
            .default => Mock.default_fails = 100,
        }
        retire(cuda, &d, cuda.Stream.borrowed(&d, inference), &l.dev);
        std.c._exit(if (Hook.frees == 0) 9 else 10);
    }
    var reaped = false;
    defer if (!reaped) {
        _ = Child.kill(pid, 9);
        var status: c_int = 0;
        _ = std.c.waitpid(pid, &status, 0);
    };
    for (0..5000) |_| {
        var status: c_int = 0;
        if (std.c.waitpid(pid, &status, 1) == pid) {
            reaped = true;
            try std.testing.expectEqual(@as(c_int, 0), status & 0x7f);
            try std.testing.expectEqual(@as(c_int, 1), (status >> 8) & 0xff);
            return;
        }
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    return error.ChildTimeout;
}

test "Qwen4 NVFP4 mma: packing whose stream and context never complete stops the process before the free" {
    try stops(.inference);
}

test "Qwen4 NVFP4 mma: a copy whose default stream and context never complete stops the process before the free" {
    try stops(.default);
}

test "Qwen4 NVFP4 mma: loadLayer retires both buffers through the completion policy and frees staging once" {
    const src = @embedFile("cuda_nvfp4_mma_experts.zig");
    const start = std.mem.indexOf(u8, src, "fn loadLayer(") orelse return error.MissingLoadLayer;
    const end = std.mem.indexOfPos(u8, src, start, "fn go(") orelse return error.MissingLoadLayer;
    const body = src[start..end];
    try std.testing.expect(std.mem.indexOf(u8, body, "errdefer retire(C, driver, stream, &buf);") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "errdefer if (staged) retire(C, driver, stream, &dev);") != null);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, body, "dev.free();"));
    try std.testing.expect(std.mem.indexOf(u8, body, "dev.free();\n            staged = false;") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "synchronize() catch") == null);
    try std.testing.expect(std.mem.indexOf(u8, body, "buf.free()") == null);
    try std.testing.expect(std.mem.indexOf(u8, body, "defer dev.free()") == null);
}
