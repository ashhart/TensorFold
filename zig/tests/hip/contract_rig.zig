//! The contract's HIP buffers: inputs uploaded, outputs poisoned, every payload between guard bytes.
const std = @import("std");
const hip = @import("hip");

pub const guard = 256;
const pattern = 0xa5;

const Kind = enum { input, output, scratch };
const Slot = struct { buf: hip.DeviceBuffer, len: usize, kind: Kind };
const MappedSlot = struct { buf: hip.HostBuffer, len: usize };

/// One call's device buffers on one stream: each payload its own allocation, guarded on both sides.
pub const Rig = struct {
    a: std.mem.Allocator,
    r: *const hip.Runtime,
    s: hip.Stream,
    slots: std.ArrayList(Slot) = .empty,
    mapped: std.ArrayList(MappedSlot) = .empty,
    release_uncertain: bool = false,
    seen: std.ArrayList(u8) = .empty,
    outs: std.ArrayList(u8) = .empty,
    host: std.ArrayList(u8) = .empty,

    pub fn deinit(r: *Rig) void {
        if (r.release_uncertain) {
            std.log.err("HIP contract rig has an uncertain pinned-host release; terminating without retry", .{});
            std.c._exit(1);
        }
        r.deinitChecked() catch |err| {
            std.log.err("HIP contract rig cleanup failed ({t}); terminating before ownership is lost", .{err});
            std.c._exit(1);
        };
    }

    pub fn deinitChecked(r: *Rig) hip.Error!void {
        try r.resetChecked();
        r.slots.deinit(r.a);
        r.mapped.deinit(r.a);
        r.seen.deinit(r.a);
        r.outs.deinit(r.a);
        r.host.deinit(r.a);
        r.* = undefined;
    }

    pub fn reset(r: *Rig) void {
        r.resetChecked() catch |err| {
            std.log.err("HIP contract rig reset failed ({t}); terminating before ownership is lost", .{err});
            std.c._exit(1);
        };
    }

    pub fn resetChecked(r: *Rig) hip.Error!void {
        if (r.release_uncertain) return error.HipFailed;
        r.s.drain();
        for (r.slots.items) |*s| s.buf.free();
        r.slots.clearRetainingCapacity();
        while (r.mapped.items.len > 0) {
            r.mapped.items[0].buf.freeChecked() catch |err| {
                r.release_uncertain = true;
                return err;
            };
            _ = r.mapped.orderedRemove(0);
        }
        r.release_uncertain = false;
    }

    fn slot(r: *Rig, data: ?[]const u8, len: usize, fill: u8, kind: Kind) !u64 {
        const all = try r.a.alloc(u8, len + 2 * guard);
        defer r.a.free(all);
        @memset(all, pattern);
        if (data) |d| @memcpy(all[guard..][0..len], d) else @memset(all[guard..][0..len], fill);
        var buf = try hip.DeviceBuffer.fromHost(r.r, all);
        errdefer buf.free();
        try r.slots.append(r.a, .{ .buf = buf, .len = len, .kind = kind });
        return buf.base() + guard;
    }

    pub fn input(r: *Rig, data: []const u8) !u64 {
        return r.slot(data, data.len, 0, .input);
    }

    /// A mapped host input with guards; its payload joins immutable-input checks.
    pub fn mappedInput(r: *Rig, data: []const u8) !u64 {
        const len = try std.math.add(usize, data.len, 2 * guard);
        var buf = try hip.HostBuffer.allocMapped(r.r, len);
        errdefer buf.freeOrExit();
        @memset(buf.bytes, pattern);
        @memcpy(buf.bytes[guard..][0..data.len], data);
        const address = try std.math.add(u64, try buf.device(), guard);
        try r.mapped.append(r.a, .{ .buf = buf, .len = data.len });
        return address;
    }

    /// Checks one mapped input's source bytes and both guard regions without copying its payload.
    pub fn mappedInputIntact(r: *const Rig, index: usize, expected: []const u8) bool {
        if (index >= r.mapped.items.len) return false;
        const s = r.mapped.items[index];
        if (s.len != expected.len) return false;
        for (s.buf.bytes[0..guard]) |v| if (v != pattern) return false;
        const payload = s.buf.bytes[guard..][0..s.len];
        if (!std.mem.eql(u8, payload, expected)) return false;
        for (s.buf.bytes[guard + s.len ..]) |v| if (v != pattern) return false;
        return true;
    }

    /// Compares a device input exactly in bounded chunks; never snapshots the full payload.
    pub fn deviceInputIntact(r: *Rig, ptr: u64, expected: []const u8) !bool {
        for (r.slots.items) |s| {
            if (s.kind != .input or ptr != s.buf.base() + guard or expected.len != s.len) continue;
            try r.s.synchronize();
            const chunk = try r.a.alloc(u8, 1024 * 1024);
            defer r.a.free(chunk);
            var at: usize = 0;
            while (at < expected.len) {
                const n = @min(chunk.len, expected.len - at);
                try s.buf.download(guard + at, chunk[0..n]);
                if (!std.mem.eql(u8, expected[at..][0..n], chunk[0..n])) return false;
                at += n;
            }
            return true;
        }
        return false;
    }

    /// An output of `len` bytes, all 0xff: an element no launch writes reads as NaN.
    pub fn output(r: *Rig, len: usize) !u64 {
        return r.slot(null, len, 0xff, .output);
    }

    /// Working memory between a call's launches: neither an input nor an output.
    pub fn scratch(r: *Rig, len: usize) !u64 {
        return r.slot(null, len, 0, .scratch);
    }

    /// The slot a device address of this rig's lies in, and the offset of the address in it.
    fn find(r: *Rig, ptr: u64) !struct { hip.DeviceBuffer, usize } {
        for (r.slots.items) |s| {
            if (ptr >= s.buf.base() and ptr < s.buf.base() + s.buf.len) return .{ s.buf, ptr - s.buf.base() };
        }
        return error.Invalid;
    }

    /// `len` bytes at a device address of this rig's, downloaded after the stream drains.
    pub fn bytes(r: *Rig, ptr: u64, len: usize) ![]u8 {
        try r.s.synchronize();
        try r.host.resize(r.a, len);
        const b, const off = try r.find(ptr);
        try b.download(off, r.host.items);
        return r.host.items;
    }

    /// Writes `data` at a device address of this rig's (a run restoring a state it updates in place).
    pub fn put(r: *Rig, ptr: u64, data: []const u8) !void {
        try r.s.synchronize();
        const b, const off = try r.find(ptr);
        try b.upload(off, data);
    }

    fn gather(r: *Rig, kind: Kind, out: *std.ArrayList(u8), whole: bool) ![]const u8 {
        try r.s.synchronize();
        out.clearRetainingCapacity();
        for (r.slots.items) |s| if (s.kind == kind or whole) {
            const at = out.items.len;
            const n = if (whole) s.len + 2 * guard else s.len;
            try out.resize(r.a, at + n);
            try s.buf.download(if (whole) 0 else guard, out.items[at..][0..n]);
        };
        return out.items;
    }

    pub fn outputBytes(r: *Rig) ![]const u8 {
        return r.gather(.output, &r.outs, false);
    }

    pub fn inputBytes(r: *Rig) ![]const u8 {
        _ = try r.gather(.input, &r.seen, false);
        for (r.mapped.items) |s| try r.seen.appendSlice(r.a, s.buf.bytes[guard..][0..s.len]);
        return r.seen.items;
    }

    /// Every guard of every buffer still holds its pattern.
    pub fn intact(r: *Rig) !bool {
        return r.guardsIntact();
    }

    /// Checks device and mapped guards without downloading the device payloads.
    pub fn guardsIntact(r: *Rig) !bool {
        try r.s.synchronize();
        var ends: [2 * guard]u8 = undefined;
        for (r.slots.items) |s| {
            try s.buf.download(0, ends[0..guard]);
            try s.buf.download(guard + s.len, ends[guard..]);
            for (ends) |v| if (v != pattern) return false;
        }
        for (r.mapped.items) |s| {
            for (s.buf.bytes[0..guard]) |v| if (v != pattern) return false;
            for (s.buf.bytes[guard + s.len ..]) |v| if (v != pattern) return false;
        }
        return true;
    }

    /// Each payload is its own allocation, so an overlap means one buffer bound as both input and output.
    pub fn overlap(r: *Rig) bool {
        for (r.slots.items, 0..) |s, i| for (r.slots.items[i + 1 ..]) |t| {
            if (s.buf.base() == t.buf.base() and s.kind != t.kind) return true;
        };
        return false;
    }
};
