//! The contract's CUDA buffers: inputs uploaded, outputs poisoned, every payload between guard bytes.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");

pub const guard = 256;
const pattern = 0xa5;

const Kind = enum { input, output, scratch };
const Slot = struct { buf: cuda.DeviceBuffer, len: usize, kind: Kind };

/// One call's device buffers on one stream: each payload its own allocation, guarded on both sides.
pub const Rig = struct {
    gpu: check.Gpu,
    s: cuda.Stream,
    slots: std.ArrayList(Slot) = .empty,
    seen: std.ArrayList(u8) = .empty,
    outs: std.ArrayList(u8) = .empty,
    host: std.ArrayList(u8) = .empty,

    pub fn deinit(r: *Rig) void {
        r.finishGates();
    }

    /// A kernel's gates are done: free its device buffers and host copies; the next `prepare` starts them again.
    pub fn finishGates(r: *Rig) void {
        r.reset();
        r.slots.deinit(r.gpu.gpa);
        r.seen.deinit(r.gpu.gpa);
        r.outs.deinit(r.gpu.gpa);
        r.host.deinit(r.gpu.gpa);
        r.slots = .empty;
        r.seen = .empty;
        r.outs = .empty;
        r.host = .empty;
    }

    pub fn reset(r: *Rig) void {
        r.s.synchronize() catch {};
        for (r.slots.items) |*s| s.buf.free();
        r.slots.clearRetainingCapacity();
    }

    fn slot(r: *Rig, data: ?[]const u8, len: usize, fill: u8, kind: Kind) !u64 {
        const a = r.gpu.gpa;
        const all = try a.alloc(u8, len + 2 * guard);
        defer a.free(all);
        @memset(all, pattern);
        if (data) |d| @memcpy(all[guard..][0..len], d) else @memset(all[guard..][0..len], fill);
        var buf = try cuda.DeviceBuffer.fromHost(r.gpu.d, all);
        errdefer buf.free();
        try r.slots.append(a, .{ .buf = buf, .len = len, .kind = kind });
        return buf.ptr + guard;
    }

    pub fn input(r: *Rig, data: []const u8) !u64 {
        return r.slot(data, data.len, 0, .input);
    }

    /// An output of `len` bytes, all 0xff: an element no launch writes reads as NaN.
    pub fn output(r: *Rig, len: usize) !u64 {
        return r.slot(null, len, 0xff, .output);
    }

    /// Working memory between a call's launches: neither an input nor an output.
    pub fn scratch(r: *Rig, len: usize) !u64 {
        return r.slot(null, len, 0, .scratch);
    }

    /// `len` bytes at a device address of this rig's, downloaded after the stream drains.
    pub fn bytes(r: *Rig, ptr: u64, len: usize) ![]u8 {
        try r.s.synchronize();
        try r.host.resize(r.gpu.gpa, len);
        const b: cuda.DeviceBuffer = .{ .d = r.gpu.d, .ptr = ptr, .len = len };
        try b.download(0, r.host.items);
        return r.host.items;
    }

    /// Zeroes an output's payload before a launch that adds into it.
    pub fn zero(r: *Rig, ptr: u64, len: usize) !void {
        const b: cuda.DeviceBuffer = .{ .d = r.gpu.d, .ptr = ptr, .len = len };
        try b.fill8(0, r.s.handle);
    }

    fn gather(r: *Rig, kind: Kind, out: *std.ArrayList(u8)) ![]const u8 {
        try r.s.synchronize();
        out.clearRetainingCapacity();
        for (r.slots.items) |s| if (s.kind == kind) {
            const at = out.items.len;
            try out.resize(r.gpu.gpa, at + s.len);
            try s.buf.download(guard, out.items[at..][0..s.len]);
        };
        return out.items;
    }

    pub fn outputBytes(r: *Rig) ![]const u8 {
        return r.gather(.output, &r.outs);
    }

    pub fn inputBytes(r: *Rig) ![]const u8 {
        return r.gather(.input, &r.seen);
    }

    /// Downloads only the two guard spans around each payload.
    fn guardBytes(r: *Rig) ![]const u8 {
        try r.s.synchronize();
        r.seen.clearRetainingCapacity();
        for (r.slots.items) |s| {
            const at = r.seen.items.len;
            try r.seen.resize(r.gpu.gpa, at + 2 * guard);
            try s.buf.download(0, r.seen.items[at..][0..guard]);
            try s.buf.download(guard + s.len, r.seen.items[at + guard ..][0..guard]);
        }
        return r.seen.items;
    }

    /// Every guard of every buffer still holds its pattern.
    pub fn intact(r: *Rig) !bool {
        const all = try r.guardBytes();
        var at: usize = 0;
        for (r.slots.items) |_| {
            for (all[at..][0..guard]) |v| if (v != pattern) return false;
            for (all[at + guard ..][0..guard]) |v| if (v != pattern) return false;
            at += 2 * guard;
        }
        return true;
    }

    /// Each payload is its own allocation, so an overlap means one buffer bound as both input and output.
    pub fn overlap(r: *Rig) bool {
        for (r.slots.items, 0..) |s, i| for (r.slots.items[i + 1 ..]) |t| {
            if (s.buf.ptr == t.buf.ptr and s.kind != t.kind) return true;
        };
        return false;
    }
};

test "guard checks download only the leading and trailing red zones" {
    const Fake = struct {
        var calls: usize = 0;
        var bytes: usize = 0;
        var offsets: [2]cuda.abi.DevicePtr = undefined;

        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return 0;
        }

        fn currentDevice(device: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
            device.* = 0;
            return 0;
        }

        fn attribute(value: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
            value.* = 0;
            return 0;
        }

        fn download(dst: ?*anyopaque, src: cuda.abi.DevicePtr, len: usize) callconv(.c) cuda.abi.Result {
            offsets[calls] = src;
            calls += 1;
            bytes += len;
            @memset(@as([*]u8, @ptrCast(dst.?))[0..len], pattern);
            return 0;
        }
    };

    var d: cuda.Driver = undefined;
    d.api.cuStreamSynchronize = Fake.sync;
    d.api.cuCtxGetDevice = Fake.currentDevice;
    d.api.cuDeviceGetAttribute = Fake.attribute;
    d.api.cuMemcpyDtoH_v2 = Fake.download;
    cuda.download_stage.forget();
    defer cuda.download_stage.forget();
    var r: Rig = .{
        .gpu = .{ .d = &d, .ctx = undefined, .gpa = std.testing.allocator, .io = undefined },
        .s = .{ .d = &d, .handle = null },
    };
    defer r.slots.deinit(r.gpu.gpa);
    defer r.seen.deinit(r.gpu.gpa);
    Fake.calls = 0;
    Fake.bytes = 0;
    const payload_len = 1 << 20;
    const base = 256;
    try r.slots.append(r.gpu.gpa, .{
        .buf = .{ .d = &d, .ptr = base, .len = payload_len + 2 * guard },
        .len = payload_len,
        .kind = .scratch,
    });
    try std.testing.expect(try r.intact());
    try std.testing.expectEqual(@as(usize, 2), Fake.calls);
    try std.testing.expectEqual(@as(usize, 2 * guard), Fake.bytes);
    try std.testing.expectEqual(@as(cuda.abi.DevicePtr, base), Fake.offsets[0]);
    try std.testing.expectEqual(@as(cuda.abi.DevicePtr, base + guard + payload_len), Fake.offsets[1]);
}

test "completed CUDA fixtures release each buffer once and remain reusable" {
    const Fake = struct {
        var freed: usize = 0;
        var synced: usize = 0;
        fn alloc(ptr: *cuda.abi.DevicePtr, _: usize) callconv(.c) cuda.abi.Result {
            ptr.* = 256;
            return 0;
        }
        fn free(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
            freed += 1;
            return 0;
        }
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            synced += 1;
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Fake.alloc;
    d.api.cuMemFree_v2 = Fake.free;
    d.api.cuStreamSynchronize = Fake.sync;
    var r: Rig = .{
        .gpu = .{ .d = &d, .ctx = undefined, .gpa = std.testing.allocator, .io = undefined },
        .s = .{ .d = &d, .handle = null },
    };
    defer r.deinit();
    Fake.freed = 0;
    Fake.synced = 0;
    for (0..2) |i| {
        try r.slots.append(r.gpu.gpa, .{ .buf = try cuda.DeviceBuffer.alloc(&d, 64), .len = 64, .kind = .input });
        try r.seen.resize(r.gpu.gpa, 4096);
        try r.outs.resize(r.gpu.gpa, 2048);
        try r.host.resize(r.gpu.gpa, 1024);
        const before = Fake.synced;
        r.finishGates();
        try std.testing.expect(Fake.synced > before);
        try std.testing.expectEqual(i + 1, Fake.freed);
        inline for (.{ "slots", "seen", "outs", "host" }) |field| {
            try std.testing.expectEqual(@as(usize, 0), @field(r, field).capacity);
            try std.testing.expectEqual(@as(usize, 0), @field(r, field).items.len);
        }
        r.finishGates();
        try std.testing.expectEqual(i + 1, Fake.freed);
    }
}
