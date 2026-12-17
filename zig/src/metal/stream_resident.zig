//! Storage-backed and explicit-inventory families share enrollment and paired callbacks for later stream state.
const std = @import("std");
pub fn Streams(comptime mtl: type) type {
    return struct {
        pub fn set(b: anytype, hook: ?mtl.ResidencySet.Follow) void {
            b.scratch.memory.setResident(hook);
            var it = b.caches.valueIterator();
            while (it.next()) |cache| cache.*.memory.setResident(hook);
            b.residency = hook;
        }
        pub fn hold(h: anytype, io: std.Io, label: []const u8) !void {
            var list: std.ArrayList(mtl.Buffer) = .empty;
            defer list.deinit(h.gpa);
            for (h.model.checkpoint.shards.items) |shard| try list.append(h.gpa, shard.buffer);
            try list.appendSlice(h.gpa, h.metal.scratch.memory.buffers.items);
            var it = h.metal.caches.valueIterator();
            while (it.next()) |cache| try list.appendSlice(h.gpa, cache.*.memory.buffers.items);
            if (@hasDecl(@TypeOf(h.model.*), "dropResident")) h.model.dropResident();
            h.resident = mtl.resident.Resident.hold(h.gpa, io, h.model.device, h.model.queue, list.items, label) catch |err| blk: {
                std.log.warn("{s}: residency skipped ({s})", .{ label, @errorName(err) });
                break :blk null;
            };
            if (h.resident) |*r| set(h.metal, r.follow());
            h.warm = if (h.resident) |*r| r.target() else .{ .queue = h.model.queue };
        }
        pub fn drop(h: anytype) void {
            set(h.metal, null);
            if (h.resident) |*r| r.deinit();
            h.resident = null;
            h.warm = .{ .queue = h.model.queue };
        }
        pub fn Inventory(comptime label: []const u8, comptime with_drafter: bool, comptime appendFamily: anytype) type {
            return struct {
                pub fn hold(h: anytype) !void {
                    var list: std.ArrayList(mtl.Buffer) = .empty;
                    defer list.deinit(h.gpa);
                    const m = h.model;
                    for (m.checkpoint.shards.items) |sh| try list.append(h.gpa, sh.buffer);
                    try appendFamily(h, &list);
                    h.resident = try mtl.resident.Resident.hold(h.gpa, h.io, m.device, m.queue, list.items, label);
                    if (h.resident) |*r| {
                        h.metal.setResident(r.follow());
                        if (with_drafter) if (h.drafter) |d| d.setResident(r.follow());
                    }
                    h.warm = if (h.resident) |*r| r.target() else .{ .queue = m.queue };
                }
                pub fn drop(h: anytype) void {
                    h.metal.setResident(null);
                    if (with_drafter) if (h.drafter) |d| d.setResident(null);
                    if (h.resident) |*r| r.deinit();
                    h.resident = null;
                    h.warm = .{ .queue = h.model.queue };
                }
            };
        }
    };
}

const FakeMetal = struct {
    const Buffer = struct { id: u8 };
    const ResidencySet = struct {
        const Follow = struct {
            ctx: *anyopaque,
            join: *const fn (ctx: *anyopaque, buffer: Buffer) void,
            leave: *const fn (ctx: *anyopaque, buffer: Buffer) void,
        };
    };
    const resident = struct {
        const Resident = FakeResident;
    };
};

const Device = struct { rec: *Recorder, id: u8 };
const Queue = struct { rec: *Recorder, id: u8 };

const HoldEvent = struct {
    label: []const u8,
    device_id: u8,
    queue_id: u8,
    buffers: [8]u8 = @splat(0),
    count: usize,
};

const FakeEvent = union(enum) {
    hold: HoldEvent,
    backend: ?FakeMetal.ResidencySet.Follow,
    drafter: ?FakeMetal.ResidencySet.Follow,
    target: struct { owner: usize, queue_id: u8 },
    deinit: usize,
};

const Recorder = struct {
    events: [32]FakeEvent = undefined,
    len: usize = 0,
    hold_error: ?anyerror = null,
    hold_null: bool = false,

    fn note(r: *Recorder, event: FakeEvent) void {
        r.events[r.len] = event;
        r.len += 1;
    }
};

const Warm = struct { queue: Queue, owner: ?usize = null };

const FakeResident = struct {
    const Self = @This();
    rec: *Recorder,
    device: Device,
    queue: Queue,

    pub fn hold(gpa: std.mem.Allocator, io: std.Io, device: Device, work: Queue, buffers: []const FakeMetal.Buffer, label: []const u8) !?Self {
        _ = gpa;
        _ = io;
        const rec = device.rec;
        var entry: HoldEvent = .{ .label = label, .device_id = device.id, .queue_id = work.id, .count = buffers.len };
        for (buffers, 0..) |buffer, i| entry.buffers[i] = buffer.id;
        rec.note(.{ .hold = entry });
        if (rec.hold_error) |err| return err;
        if (rec.hold_null) return null;
        return .{ .rec = rec, .device = device, .queue = work };
    }

    pub fn follow(r: *Self) FakeMetal.ResidencySet.Follow {
        return .{ .ctx = @ptrCast(r), .join = joinOne, .leave = leaveOne };
    }

    fn joinOne(_: *anyopaque, _: FakeMetal.Buffer) void {}
    fn leaveOne(_: *anyopaque, _: FakeMetal.Buffer) void {}

    pub fn target(r: *Self) Warm {
        r.rec.note(.{ .target = .{ .owner = @intFromPtr(r), .queue_id = r.queue.id } });
        return .{ .queue = r.queue, .owner = @intFromPtr(r) };
    }

    pub fn deinit(r: *Self) void {
        r.rec.note(.{ .deinit = @intFromPtr(r) });
    }
};

const FakeBackend = struct {
    rec: *Recorder,
    hook: ?FakeMetal.ResidencySet.Follow = null,

    pub fn setResident(self: *FakeBackend, hook: ?FakeMetal.ResidencySet.Follow) void {
        self.hook = hook;
        self.rec.note(.{ .backend = hook });
    }
};

const FakeDrafter = struct {
    rec: *Recorder,
    hook: ?FakeMetal.ResidencySet.Follow = null,

    pub fn setResident(self: *FakeDrafter, hook: ?FakeMetal.ResidencySet.Follow) void {
        self.hook = hook;
        self.rec.note(.{ .drafter = hook });
    }
};

const Shard = struct { buffer: FakeMetal.Buffer };
const TestModel = struct {
    checkpoint: struct { shards: struct { items: []const Shard } },
    family: []const FakeMetal.Buffer = &.{},
    device: Device,
    queue: Queue,
};

const Host = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *const TestModel,
    metal: FakeBackend,
    drafter: ?*FakeDrafter,
    resident: ?FakeResident = null,
    warm: Warm,
};

const BareHost = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *const TestModel,
    metal: FakeBackend,
    resident: ?FakeResident = null,
    warm: Warm,
};

fn testFamily(h: anytype, list: *std.ArrayList(FakeMetal.Buffer)) !void {
    for (h.model.family) |buffer| try list.append(h.gpa, buffer);
}

fn appendThenFail(h: anytype, list: *std.ArrayList(FakeMetal.Buffer)) !void {
    try list.append(h.gpa, h.model.family[0]);
    return error.AppendRejected;
}

fn expectFollow(hook: ?FakeMetal.ResidencySet.Follow, owner: usize) !void {
    const followed = hook orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(owner, @intFromPtr(followed.ctx));
    try std.testing.expect(followed.join == FakeResident.joinOne and followed.leave == FakeResident.leaveOne);
}

fn expectSentinel(warm: Warm, rec: *Recorder) !void {
    try std.testing.expectEqual(@as(u8, 99), warm.queue.id);
    try std.testing.expectEqual(@as(usize, 77), warm.owner.?);
    try std.testing.expect(warm.queue.rec == rec);
}

test "residency inventory: shard and family order, owner hooks, paired drop" {
    var rec: Recorder = .{};
    const shards = [_]Shard{ .{ .buffer = .{ .id = 1 } }, .{ .buffer = .{ .id = 2 } } };
    const family = [_]FakeMetal.Buffer{ .{ .id = 3 }, .{ .id = 2 }, .{ .id = 4 } };
    const model: TestModel = .{
        .checkpoint = .{ .shards = .{ .items = shards[0..] } },
        .family = family[0..],
        .device = .{ .rec = &rec, .id = 7 },
        .queue = .{ .rec = &rec, .id = 9 },
    };
    var drafter: FakeDrafter = .{ .rec = &rec };
    var host: Host = .{ .gpa = std.testing.allocator, .io = std.testing.io, .model = &model, .metal = .{ .rec = &rec }, .drafter = &drafter, .warm = .{ .queue = .{ .rec = &rec, .id = 99 } } };
    const Inventory = Streams(FakeMetal).Inventory("inventory", true, testFamily);
    try Inventory.hold(&host);
    const owner = @intFromPtr(&host.resident.?);
    try std.testing.expect(host.resident != null);
    try std.testing.expectEqual(@as(usize, 4), rec.len);
    try std.testing.expect(std.meta.activeTag(rec.events[0]) == .hold);
    const held = rec.events[0].hold;
    try std.testing.expectEqualStrings("inventory", held.label);
    try std.testing.expectEqual(@as(u8, 7), held.device_id);
    try std.testing.expectEqual(@as(u8, 9), held.queue_id);
    try std.testing.expectEqual(@as(usize, 5), held.count);
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3, 2, 4 }, held.buffers[0..held.count]);
    try std.testing.expect(std.meta.activeTag(rec.events[1]) == .backend);
    try expectFollow(rec.events[1].backend, owner);
    try std.testing.expect(std.meta.activeTag(rec.events[2]) == .drafter);
    try expectFollow(rec.events[2].drafter, owner);
    try std.testing.expect(std.meta.activeTag(rec.events[3]) == .target);
    try std.testing.expectEqual(owner, rec.events[3].target.owner);
    try std.testing.expectEqual(@as(u8, 9), rec.events[3].target.queue_id);
    try std.testing.expect(host.warm.queue.rec == &rec and host.warm.queue.id == 9 and host.warm.owner.? == owner);
    try expectFollow(host.metal.hook, owner);
    try expectFollow(host.drafter.?.hook, owner);
    var holds: usize = 0;
    for (rec.events[0..rec.len]) |event| if (std.meta.activeTag(event) == .hold) {
        holds += 1;
    };
    try std.testing.expectEqual(@as(usize, 1), holds);

    Inventory.drop(&host);
    try std.testing.expectEqual(@as(usize, 7), rec.len);
    try std.testing.expect(std.meta.activeTag(rec.events[4]) == .backend and rec.events[4].backend == null);
    try std.testing.expect(std.meta.activeTag(rec.events[5]) == .drafter and rec.events[5].drafter == null);
    try std.testing.expect(std.meta.activeTag(rec.events[6]) == .deinit and rec.events[6].deinit == owner);
    try std.testing.expect(host.resident == null and host.metal.hook == null and host.drafter.?.hook == null);
    try std.testing.expect(host.warm.queue.rec == &rec and host.warm.queue.id == 9 and host.warm.owner == null);

    Inventory.drop(&host);
    try std.testing.expectEqual(@as(usize, 9), rec.len);
    try std.testing.expect(std.meta.activeTag(rec.events[7]) == .backend and rec.events[7].backend == null);
    try std.testing.expect(std.meta.activeTag(rec.events[8]) == .drafter and rec.events[8].drafter == null);
    var deinits: usize = 0;
    for (rec.events[0..rec.len]) |event| if (std.meta.activeTag(event) == .deinit) {
        deinits += 1;
    };
    try std.testing.expectEqual(@as(usize, 1), deinits);
    try std.testing.expect(host.warm.queue.rec == &rec and host.warm.queue.id == 9 and host.warm.owner == null);
}

test "residency inventory: drafter-free and null-drafter hosts bind backend only or skip null holds" {
    const shards = [_]Shard{.{ .buffer = .{ .id = 1 } }};
    const family = [_]FakeMetal.Buffer{.{ .id = 2 }};
    {
        var rec: Recorder = .{};
        const model: TestModel = .{ .checkpoint = .{ .shards = .{ .items = shards[0..] } }, .family = family[0..], .device = .{ .rec = &rec, .id = 3 }, .queue = .{ .rec = &rec, .id = 4 } };
        var host: BareHost = .{ .gpa = std.testing.allocator, .io = std.testing.io, .model = &model, .metal = .{ .rec = &rec }, .warm = .{ .queue = .{ .rec = &rec, .id = 99 } } };
        const Inventory = Streams(FakeMetal).Inventory("bare", false, testFamily);
        try Inventory.hold(&host);
        const owner = @intFromPtr(&host.resident.?);
        try std.testing.expectEqual(@as(usize, 3), rec.len);
        try std.testing.expect(std.meta.activeTag(rec.events[0]) == .hold and std.meta.activeTag(rec.events[1]) == .backend and std.meta.activeTag(rec.events[2]) == .target);
        try expectFollow(rec.events[1].backend, owner);
        try std.testing.expectEqual(owner, rec.events[2].target.owner);
        try std.testing.expect(host.warm.queue.id == 4 and host.warm.owner.? == owner);
        Inventory.drop(&host);
        try std.testing.expectEqual(@as(usize, 5), rec.len);
        try std.testing.expect(std.meta.activeTag(rec.events[3]) == .backend and rec.events[3].backend == null);
        try std.testing.expect(std.meta.activeTag(rec.events[4]) == .deinit and rec.events[4].deinit == owner);
        try std.testing.expect(host.resident == null and host.metal.hook == null and host.warm.queue.id == 4 and host.warm.owner == null);
    }
    {
        var rec: Recorder = .{};
        const model: TestModel = .{ .checkpoint = .{ .shards = .{ .items = shards[0..] } }, .family = family[0..], .device = .{ .rec = &rec, .id = 3 }, .queue = .{ .rec = &rec, .id = 4 } };
        var host: Host = .{ .gpa = std.testing.allocator, .io = std.testing.io, .model = &model, .metal = .{ .rec = &rec }, .drafter = null, .warm = .{ .queue = .{ .rec = &rec, .id = 99 } } };
        const Inventory = Streams(FakeMetal).Inventory("nullable", true, testFamily);
        try Inventory.hold(&host);
        const owner = @intFromPtr(&host.resident.?);
        try std.testing.expectEqual(@as(usize, 3), rec.len);
        try std.testing.expect(std.meta.activeTag(rec.events[0]) == .hold and std.meta.activeTag(rec.events[1]) == .backend and std.meta.activeTag(rec.events[2]) == .target);
        try expectFollow(rec.events[1].backend, owner);
        try std.testing.expectEqual(owner, rec.events[2].target.owner);
        try std.testing.expect(host.warm.queue.id == 4 and host.warm.owner.? == owner);
        Inventory.drop(&host);
        try std.testing.expectEqual(@as(usize, 5), rec.len);
        try std.testing.expect(std.meta.activeTag(rec.events[3]) == .backend and rec.events[3].backend == null);
        try std.testing.expect(std.meta.activeTag(rec.events[4]) == .deinit and rec.events[4].deinit == owner);
        try std.testing.expect(host.resident == null and host.metal.hook == null and host.warm.queue.id == 4 and host.warm.owner == null);
    }
    {
        var rec: Recorder = .{ .hold_null = true };
        const model: TestModel = .{ .checkpoint = .{ .shards = .{ .items = shards[0..] } }, .family = family[0..], .device = .{ .rec = &rec, .id = 3 }, .queue = .{ .rec = &rec, .id = 4 } };
        var drafter: FakeDrafter = .{ .rec = &rec };
        var host: Host = .{ .gpa = std.testing.allocator, .io = std.testing.io, .model = &model, .metal = .{ .rec = &rec }, .drafter = &drafter, .warm = .{ .queue = .{ .rec = &rec, .id = 99 } } };
        const Inventory = Streams(FakeMetal).Inventory("refused", true, testFamily);
        try Inventory.hold(&host);
        try std.testing.expectEqual(@as(usize, 1), rec.len);
        try std.testing.expect(std.meta.activeTag(rec.events[0]) == .hold and rec.events[0].hold.count == 2);
        try std.testing.expect(host.resident == null and host.metal.hook == null and host.drafter.?.hook == null);
        try std.testing.expect(host.warm.queue.rec == &rec and host.warm.queue.id == 4 and host.warm.owner == null);
        Inventory.drop(&host);
        try std.testing.expectEqual(@as(usize, 3), rec.len);
        try std.testing.expect(std.meta.activeTag(rec.events[1]) == .backend and rec.events[1].backend == null);
        try std.testing.expect(std.meta.activeTag(rec.events[2]) == .drafter and rec.events[2].drafter == null);
        try std.testing.expect(host.resident == null and host.metal.hook == null and host.drafter.?.hook == null and host.warm.queue.id == 4 and host.warm.owner == null);
    }
}

test "residency inventory: append and hold errors propagate without callbacks or list leaks" {
    const shards = [_]Shard{.{ .buffer = .{ .id = 1 } }};
    const family = [_]FakeMetal.Buffer{.{ .id = 2 }};
    {
        var rec: Recorder = .{};
        const model: TestModel = .{ .checkpoint = .{ .shards = .{ .items = shards[0..] } }, .family = family[0..], .device = .{ .rec = &rec, .id = 3 }, .queue = .{ .rec = &rec, .id = 4 } };
        var drafter: FakeDrafter = .{ .rec = &rec };
        var host: Host = .{ .gpa = std.testing.allocator, .io = std.testing.io, .model = &model, .metal = .{ .rec = &rec }, .drafter = &drafter, .warm = .{ .queue = .{ .rec = &rec, .id = 99 }, .owner = 77 } };
        const Inventory = Streams(FakeMetal).Inventory("append-fail", true, appendThenFail);
        try std.testing.expectError(error.AppendRejected, Inventory.hold(&host));
        try std.testing.expectEqual(@as(usize, 0), rec.len);
        try std.testing.expect(host.resident == null and host.metal.hook == null and host.drafter.?.hook == null);
        try expectSentinel(host.warm, &rec);
    }
    {
        var rec: Recorder = .{ .hold_error = error.HoldRejected };
        const model: TestModel = .{ .checkpoint = .{ .shards = .{ .items = shards[0..] } }, .family = family[0..], .device = .{ .rec = &rec, .id = 3 }, .queue = .{ .rec = &rec, .id = 4 } };
        var drafter: FakeDrafter = .{ .rec = &rec };
        var host: Host = .{ .gpa = std.testing.allocator, .io = std.testing.io, .model = &model, .metal = .{ .rec = &rec }, .drafter = &drafter, .warm = .{ .queue = .{ .rec = &rec, .id = 99 }, .owner = 77 } };
        const Inventory = Streams(FakeMetal).Inventory("hold-fail", true, testFamily);
        try std.testing.expectError(error.HoldRejected, Inventory.hold(&host));
        try std.testing.expectEqual(@as(usize, 1), rec.len);
        try std.testing.expect(std.meta.activeTag(rec.events[0]) == .hold);
        const held = rec.events[0].hold;
        try std.testing.expectEqualStrings("hold-fail", held.label);
        try std.testing.expectEqual(@as(u8, 3), held.device_id);
        try std.testing.expectEqual(@as(u8, 4), held.queue_id);
        try std.testing.expectEqual(@as(usize, 2), held.count);
        try std.testing.expectEqualSlices(u8, &.{ 1, 2 }, held.buffers[0..held.count]);
        try std.testing.expect(host.resident == null and host.metal.hook == null and host.drafter.?.hook == null);
        try expectSentinel(host.warm, &rec);
    }
}
