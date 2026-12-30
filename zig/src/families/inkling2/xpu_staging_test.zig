//! The lane backend's host staging over a device whose copies finish only at a successful wait.
const std = @import("std");
const lanes = @import("lanes");
const fwd = @import("xpu_forward.zig");
const backend = @import("xpu_backend.zig");
const t = std.testing;

/// The host side of the copy in flight, and the waits that still succeed before every later one fails.
var pending: ?[2]usize = null;
var ok_waits: usize = std.math.maxInt(usize);

const Queue = struct {
    pub fn synchronize(_: Queue) !void {
        if (ok_waits == 0) return error.WaitFailed;
        ok_waits -= 1;
        pending = null;
    }

    pub fn drained(s: Queue) bool {
        s.synchronize() catch return false;
        return true;
    }
};

/// A device that queues copies and finishes them at a wait.
const Dev = struct {
    pub const Context = u8;
    pub const Module = u8;
    pub const Kernel = struct { id: usize };
    pub const Pool = struct {
        pub const Context = u8;
        pub const Stream = Queue;
        pub const Memory = u64;
    };
    pub const Stream = Queue;

    pub fn copy(_: Queue, dst: ?*anyopaque, src: ?*anyopaque, n: usize) !void {
        pending = .{ @intFromPtr(dst), @intFromPtr(src) };
        if (dst) |d| @memset(@as([*]u8, @ptrCast(d))[0..n], 0);
    }
    pub fn readback(q: Queue, dst: ?*anyopaque, src: ?*anyopaque, n: usize) !void {
        try copy(q, dst, src, n);
        try q.synchronize();
    }
};

const Backend = backend.Backend(Dev, struct {});

/// An allocator that notes a free of memory a pending copy still names, and the last block it handed out.
const Probe = struct {
    violated: bool = false,
    last: []u8 = &.{},
    alignment: std.mem.Alignment = .@"1",

    fn allocator(p: *Probe) std.mem.Allocator {
        return .{ .ptr = p, .vtable = &.{ .alloc = alloc, .resize = std.mem.Allocator.noResize, .remap = std.mem.Allocator.noRemap, .free = free } };
    }

    fn alloc(ctx: *anyopaque, n: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        const out = t.allocator.rawAlloc(n, alignment, ra) orelse return null;
        p.last = out[0..n];
        p.alignment = alignment;
        return out;
    }

    fn free(ctx: *anyopaque, old: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        if (pending) |host| for (host) |h| if (h == @intFromPtr(old.ptr)) {
            p.violated = true;
        };
        t.allocator.rawFree(old, alignment, ra);
    }
};

fn rig(x: *fwd.Scratch, gpa: std.mem.Allocator) Backend {
    pending = null;
    ok_waits = std.math.maxInt(usize);
    x.* = undefined;
    x.capped = @ptrFromInt(0x10000);
    x.top_id = @ptrFromInt(0x20000);
    return Backend.init(gpa, .{ .stream = .{}, .k = undefined, .loaded = undefined, .x = x, .ex = undefined, .pool = undefined, .state = undefined, .context = 8, .vocab = 8, .unpadded = 8 });
}

fn drawn(b: *Backend) !u32 {
    var s: lanes.Stream = undefined;
    s.sampling = null;
    return b.draw(&s, 0, 0, 1, &.{0b10}); // a mask: the draw reads the row, and only token 1 is allowed
}

test "inkling2 xpu staging: a drawn row's host buffer is freed once its wait succeeded" {
    var probe: Probe = .{};
    var x: fwd.Scratch = undefined;
    var b = rig(&x, probe.allocator());
    try t.expectEqual(@as(u32, 1), try drawn(&b));
    try t.expect(!probe.violated and pending == null);
}

test "inkling2 xpu staging: a drawn row's host buffer is kept while its copy may still run" {
    var probe: Probe = .{};
    var x: fwd.Scratch = undefined;
    var b = rig(&x, probe.allocator());
    ok_waits = 0;
    try t.expectError(error.WaitFailed, drawn(&b));
    try t.expect(pending != null and !probe.violated);
    ok_waits = std.math.maxInt(usize);
    try t.expect(b.p.stream.drained());
    // what the kept buffer's owner frees once the stream is quiet
    t.allocator.rawFree(probe.last, probe.alignment, @returnAddress());
}

test "inkling2 xpu staging: the best-id rows stay owned by the backend past a failed wait" {
    var probe: Probe = .{};
    var x: fwd.Scratch = undefined;
    var b = rig(&x, probe.allocator());
    ok_waits = 1; // the wait before the copy passes, the one after it fails
    try t.expectError(error.WaitFailed, b.tops(2));
    try t.expect(pending != null and !probe.violated);
    ok_waits = 0;
    b.deinit(); // a stream that will not drain keeps the staging
    try t.expect(!probe.violated);
    ok_waits = std.math.maxInt(usize);
    t.allocator.rawFree(probe.last, probe.alignment, @returnAddress()); // freed by its owner on a quiet stream
}

test "inkling2 xpu staging: the best-id rows are freed by a backend whose stream drained" {
    var probe: Probe = .{};
    var x: fwd.Scratch = undefined;
    var b = rig(&x, probe.allocator());
    try t.expectEqual(@as(usize, 2), (try b.tops(2)).len);
    b.deinit();
    try t.expect(!probe.violated and pending == null);
}
