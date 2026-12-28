//! Shared Metal lane-backend helpers: token flight ring, Room, residency binding, and bf16 argmax.
const std = @import("std");
const builtin = @import("builtin");
const types = @import("types.zig");
const device_mod = @import("device.zig");
const command_mod = @import("command.zig");
const residency_mod = @import("residency.zig");
const resident_mod = @import("resident.zig");

const Root = @This();

const RealMetal = struct {
    pub const ResourceOptions = types.ResourceOptions;
    pub const Device = device_mod.Device;
    pub const Buffer = device_mod.Buffer;
    pub const CommandBuffer = command_mod.CommandBuffer;
    pub const ResidencySet = residency_mod.ResidencySet;
    pub const resident = resident_mod;
};

/// Default token ring capacity (u32 slots) for in-flight Metal lane backends.
pub const default_ring: usize = 4096;

/// Prompt cache room beside live streams: kept states fit in `bytes`, never evicting `restoring`.
pub const Room = struct {
    ctx: *anyopaque,
    fit: *const fn (ctx: *anyopaque, bytes: u64, restoring: ?*anyopaque, prompt: []const u32) void,
};

/// A committed GPU step: token slots below `end` are written when `cb` completes.
pub fn FlightFor(comptime M: type) type {
    return struct {
        end: u64,
        cb: M.CommandBuffer,
    };
}

pub const Flight = FlightFor(RealMetal);

/// Non-wrapping u32 token slot ring paired with FIFO in-flight Metal command buffers.
pub fn FlightRingFor(comptime M: type, comptime capacity: usize) type {
    return struct {
        const Self = @This();
        pub const cap = capacity;
        pub const Entry = FlightFor(M);

        tokens: M.Buffer = undefined,
        next: u64 = 0,
        landed: u64 = 0,
        flights: std.ArrayList(Entry) = .empty,

        pub fn init(device: M.Device) !Self {
            const tokens = try device.buffer(capacity * 4, M.ResourceOptions.shared);
            return .{ .tokens = tokens };
        }

        pub fn deinit(r: *Self, gpa: std.mem.Allocator) void {
            while (r.flights.items.len > 0) {
                const f = r.flights.orderedRemove(0);
                f.cb.wait();
                f.cb.release();
            }
            r.flights.deinit(gpa);
            r.tokens.deinit();
        }

        /// Reserve `n` consecutive token slots without wrapping across the ring boundary.
        pub fn take(r: *Self, n: usize) u64 {
            if (r.next % capacity + n > capacity) r.next += capacity - r.next % capacity;
            const h = r.next;
            r.next += n;
            return h;
        }

        pub fn slotOffset(h: u64) usize {
            return @intCast(h % capacity * 4);
        }

        pub fn slot(r: *const Self, comptime Ref: type, h: u64) Ref {
            return .{ .buf = r.tokens, .off = slotOffset(h) };
        }

        pub fn put(r: *Self, h: u64, token: u32) void {
            r.tokens.slice(u32, capacity)[h % capacity] = token;
        }

        pub fn putNext(r: *Self, token: u32) u64 {
            const h = r.take(1);
            r.put(h, token);
            return h;
        }

        /// Track a committed command buffer; waits and releases it if appending fails.
        pub fn push(r: *Self, gpa: std.mem.Allocator, end: u64, cb: M.CommandBuffer) !void {
            r.flights.append(gpa, .{ .end = end, .cb = cb }) catch |err| {
                cb.wait();
                cb.release();
                return err;
            };
        }

        pub fn ensurePushCapacity(r: *Self, gpa: std.mem.Allocator) !void {
            try r.flights.ensureUnusedCapacity(gpa, 1);
        }

        pub fn pushAssumeCapacity(r: *Self, end: u64, cb: M.CommandBuffer) void {
            r.flights.appendAssumeCapacity(.{ .end = end, .cb = cb });
        }

        pub fn markLanded(r: *Self, end: u64) void {
            r.landed = @max(r.landed, end);
        }

        pub fn inFlight(r: *const Self) usize {
            return r.flights.items.len;
        }

        /// Wait for the oldest command buffer in flight and advance `landed`.
        pub fn land(r: *Self, comptime log_prefix: []const u8) !void {
            const f = r.flights.orderedRemove(0);
            defer f.cb.release();
            f.cb.wait();
            if (f.cb.failure()) |msg| {
                if (!builtin.is_test) std.log.err(log_prefix ++ ": {s}", .{msg});
                return error.GpuFailed;
            }
            r.landed = @max(r.landed, f.end);
        }

        /// Retire every command buffer in flight.
        pub fn drain(r: *Self, comptime log_prefix: []const u8) !void {
            while (r.flights.items.len > 0) try r.land(log_prefix);
        }

        /// Wait only until `handle` has landed, then read its u32 slot.
        pub fn read(r: *Self, comptime log_prefix: []const u8, handle: u64) !u32 {
            while (handle >= r.landed and r.flights.items.len > 0) try r.land(log_prefix);
            return r.tokens.slice(u32, capacity)[handle % capacity];
        }
    };
}

pub fn For(comptime M: type) type {
    return struct {
        pub const default_ring = Root.default_ring;
        pub const Room = Root.Room;
        pub const Flight = FlightFor(M);
        pub const FlightRing = FlightRingFor(M, Root.default_ring);
        pub const gib = Root.gib;
        pub const argmaxBf16 = Root.argmaxBf16;

        /// Rebind scratch, prompt scratch, and every live cache buffer to a residency follow hook.
        pub fn setResident(
            follow: *?M.ResidencySet.Follow,
            scratch: anytype,
            prompt: anytype,
            caches: anytype,
            hook: ?M.ResidencySet.Follow,
        ) void {
            if (follow.*) |f| {
                M.resident.fields.apply(scratch, f, false);
                M.resident.fields.apply(prompt, f, false);
            }
            follow.* = hook;
            if (hook) |f| {
                M.resident.fields.apply(scratch, f, true);
                M.resident.fields.apply(prompt, f, true);
            }
            var it = caches.valueIterator();
            while (it.next()) |cache| cache.*.setResident(hook);
        }
    };
}

const RealNs = For(RealMetal);
pub const FlightRing = RealNs.FlightRing;
pub const setResident = RealNs.setResident;

pub fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

fn bf16Value(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// First index of the largest bf16 logit (ties choose the lower index).
pub fn argmaxBf16(logits: []const u16) usize {
    var best: usize = 0;
    for (logits, 0..) |w, i| if (bf16Value(w) > bf16Value(logits[best])) {
        best = i;
    };
    return best;
}

const FakeCb = struct {
    waits: *usize,
    releases: *usize,
    fail_msg: ?[:0]const u8 = null,

    pub fn wait(cb: FakeCb) void {
        cb.waits.* += 1;
    }

    pub fn release(cb: FakeCb) void {
        cb.releases.* += 1;
    }

    pub fn failure(cb: FakeCb) ?[:0]const u8 {
        return cb.fail_msg;
    }
};

const FakeBuf = struct {
    data: []u32,
    freed: *bool,

    pub fn slice(b: FakeBuf, comptime T: type, len: usize) []T {
        const out = std.mem.sliceAsBytes(b.data);
        return @as([*]T, @ptrCast(@alignCast(out.ptr)))[0..len];
    }

    pub fn deinit(b: FakeBuf) void {
        b.freed.* = true;
    }
};

const FakeMetal = struct {
    pub const ResourceOptions = types.ResourceOptions;
    pub const Device = void;
    pub const Buffer = FakeBuf;
    pub const CommandBuffer = FakeCb;
};

test "lane_backend FlightRing: take skips wrap boundary without splitting" {
    var data: [8]u32 = @splat(0);
    var freed = false;
    var r: FlightRingFor(FakeMetal, 8) = .{ .tokens = .{ .data = &data, .freed = &freed } };
    defer r.flights.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(u64, 0), r.take(3));
    try std.testing.expectEqual(@as(u64, 3), r.take(3));
    try std.testing.expectEqual(@as(u64, 6), r.take(3) - 2);
    // The 3-slot reservation at offset 6 jumps to handle 8 (slot 0).
    try std.testing.expectEqual(@as(usize, 0), FlightRingFor(FakeMetal, 8).slotOffset(8));
    try std.testing.expectEqual(@as(u64, 11), r.next);
}

test "lane_backend FlightRing: lazy read waits only as far as handle and retains later flights" {
    var data: [8]u32 = @splat(0);
    var freed = false;
    var w1: usize = 0;
    var r1: usize = 0;
    var w2: usize = 0;
    var r2: usize = 0;
    var r: FlightRingFor(FakeMetal, 8) = .{ .tokens = .{ .data = &data, .freed = &freed } };
    defer r.deinit(std.testing.allocator);

    const h1 = r.putNext(42);
    const h2 = r.putNext(99);
    try r.push(std.testing.allocator, h1 + 1, .{ .waits = &w1, .releases = &r1 });
    try r.push(std.testing.allocator, h2 + 1, .{ .waits = &w2, .releases = &r2 });

    try std.testing.expectEqual(@as(u32, 42), try r.read("fake step", h1));
    try std.testing.expectEqual(@as(usize, 1), w1);
    try std.testing.expectEqual(@as(usize, 1), r1);
    try std.testing.expectEqual(@as(usize, 0), w2);
    try std.testing.expectEqual(@as(usize, 1), r.inFlight());

    try r.drain("fake step");
    try std.testing.expectEqual(@as(usize, 1), w2);
    try std.testing.expectEqual(@as(usize, 1), r2);
    try std.testing.expectEqual(@as(usize, 0), r.inFlight());
}

test "lane_backend FlightRing: failing command buffer returns GpuFailed and releases cb" {
    var data: [8]u32 = @splat(0);
    var freed = false;
    var w: usize = 0;
    var rel: usize = 0;
    var r: FlightRingFor(FakeMetal, 8) = .{ .tokens = .{ .data = &data, .freed = &freed } };
    defer r.deinit(std.testing.allocator);

    try r.push(std.testing.allocator, 1, .{ .waits = &w, .releases = &rel, .fail_msg = "boom" });
    try std.testing.expectError(error.GpuFailed, r.land("fake step"));
    try std.testing.expectEqual(@as(usize, 1), w);
    try std.testing.expectEqual(@as(usize, 1), rel);
    try std.testing.expectEqual(@as(usize, 0), r.inFlight());
}

test "lane_backend argmaxBf16: handles negative values and keeps first tie" {
    // bf16: -2.0 = 0xC000, -1.0 = 0xBF80, 1.5 = 0x3FC0, 2.0 = 0x4000
    const logits = [_]u16{ 0xC000, 0x3FC0, 0x4000, 0xBF80, 0x4000 };
    try std.testing.expectEqual(@as(usize, 2), argmaxBf16(&logits));
    const negs = [_]u16{ 0xC000, 0xBF80, 0xC000 };
    try std.testing.expectEqual(@as(usize, 1), argmaxBf16(&negs));
}
