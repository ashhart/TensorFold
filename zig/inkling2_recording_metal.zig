//! Recording Metal buffers and ordered command flights; target arithmetic is a deterministic host fixture.
const std = @import("std");
const real = @import("real_metal");
const Self = @This();
const lanes = @import("lanes");
const emulator = @import("inkling2_recording_ops.zig");
pub const ResourceOptions = real.ResourceOptions;
pub const types = real.types;
pub const ResourceUsage = real.ResourceUsage;
pub const Size = real.Size;
pub const DispatchType = real.DispatchType;
pub const Pipeline = struct {
    id: real.objc.Id = @ptrFromInt(1),
    name: []const u8 = "",
    record: ?*Record = null, // counts its release; null for a pipeline made outside a device
    pub fn init(d: Device, _: Library, name: []const u8, _: bool) !@This() {
        d.record.pipelines += 1;
        return .{ .name = name, .record = d.record };
    }
    pub fn initOptional(_: Device, _: Library, _: []const u8, _: bool) !@This() {
        return .{ .id = @ptrFromInt(1) };
    }
    pub fn deinit(p: @This()) void {
        if (p.record) |r| r.released += 1;
    }
    pub fn simdWidth(_: @This()) usize {
        return 32;
    }
    pub fn maxThreads(_: @This()) usize {
        return 1024;
    }
};
pub const Library = struct {
    id: real.objc.Id = @ptrFromInt(1),
    pub fn fromFile(_: Device, _: []const u8) !@This() {
        return .{};
    }
    pub fn fromBytes(_: Device, _: []const u8) !@This() {
        return .{};
    }
    pub fn fromSource(d: Device, _: []const u8, _: CompileOptions) !@This() {
        defer d.record.libraries += 1;
        if (d.record.fail_library == d.record.libraries) return error.LibraryLoad;
        return .{};
    }
    pub fn deinit(_: @This()) void {}
};
pub const CompileOptions = struct {
    pub fn mlx() @This() {
        return .{};
    }
};
pub const Event = real.Event;
pub const SharedEvent = struct {
    pub fn value(_: @This()) u64 {
        return std.math.maxInt(u64);
    }
    pub fn wait(_: @This(), _: u64, _: u32) bool {
        return true;
    }
    pub fn set(_: @This(), _: u64) void {}
};
pub const ane = struct {
    pub const Program = real.ane.Program;
    pub const Request = real.ane.Request;
    pub const Surface = struct { buffer: Buffer };
};
pub const MappedFile = real.MappedFile;
pub const clock = struct {
    pub fn seconds() f64 {
        return 0;
    }
};
pub const residency_policy = real.residency_policy;
pub const keepalive = struct {
    pub const Target = real.keepalive.TargetFor(Self);
};
pub const resident = struct {
    pub const Resident = real.resident.Owner(Self);
    pub const fields = real.resident.Fields(Self);
    pub const streams = real.resident.Streams(Self);
};
pub const objc = struct {
    pub const Id = real.objc.Id;
    pub fn release(_: Id) void {}
    pub fn retain(id: Id) Id {
        return id;
    }
    pub fn msg(comptime R: type, _: Id, comptime _: [:0]const u8, _: anytype) R {
        if (R != void) @compileError("ownership fixture permits only inert fence messages");
    }
    pub const Pool = struct {
        pub fn push() @This() {
            return .{};
        }
        pub fn pop(_: @This()) void {}
    };
};

const Allocation = struct { record: *Record, data: []align(256) u8, bytes: usize, alive: bool = true, enrolled: bool = false };
pub const Record = struct {
    gpa: std.mem.Allocator,
    allocations: std.ArrayList(*Allocation) = .empty,
    active: bool = false,
    attached: bool = false,
    commits: usize = 0,
    waits: usize = 0,
    queue_releases: usize = 0,
    uses: usize = 0,
    copies: usize = 0,
    bad: usize = 0,
    set_commits: usize = 0,
    initial_missing: usize = 0,
    fail_at: ?usize = null,
    refuse_set: bool = false,
    host_scans: usize = 0,
    libraries: usize = 0, // source libraries made; fail_library fails the one at that count
    fail_library: ?usize = null,
    pipelines: usize = 0, // pipelines made, and released by deinit
    released: usize = 0,
    commands: std.ArrayList(emulator.Command) = .empty,
    completed: usize = 0,
    pub fn command(r: *Record) CommandBuffer {
        r.commands.append(r.gpa, .{}) catch @panic("record command allocation");
        return .{ .record = r, .index = r.commands.items.len - 1 };
    }
    pub fn complete(r: *Record, index: usize) void {
        while (r.completed <= index) : (r.completed += 1) {
            const c = &r.commands.items[r.completed];
            std.debug.assert(c.committed);
            for (c.ops[0..c.len]) |op| emulator.execute(op) catch @panic("recorded operation");
        }
    }

    pub fn device(r: *Record) Device {
        return .{ .record = r };
    }
    pub fn queue(r: *Record) Queue {
        return .{ .record = r };
    }
    pub fn deinit(r: *Record) void {
        for (r.allocations.items) |p| {
            if (p.alive) r.gpa.free(p.data);
            r.gpa.destroy(p);
        }
        r.allocations.deinit(r.gpa);
        r.commands.deinit(r.gpa);
    }
    pub fn check(r: *const Record) !void {
        try std.testing.expectEqual(@as(usize, 0), r.bad);
        for (r.allocations.items) |p| try std.testing.expectEqual(p.alive and r.active, p.enrolled);
    }
    pub fn allFreed(r: *const Record) !void {
        try std.testing.expectEqual(@as(usize, 0), r.bad);
        try std.testing.expect(!r.active and !r.attached);
        for (r.allocations.items) |p| try std.testing.expect(!p.alive);
    }
    pub fn checkInitial(r: *const Record) !void {
        try std.testing.expect(r.set_commits > 0);
        try std.testing.expectEqual(@as(usize, 0), r.initial_missing);
    }
};

pub const Buffer = struct {
    id: *Allocation,
    pub fn length(b: Buffer) usize {
        return b.id.bytes;
    }
    pub fn contents(b: Buffer) [*]u8 {
        return b.id.data.ptr;
    }
    pub fn slice(b: Buffer, comptime T: type, n: usize) []T {
        return @as([*]T, @ptrCast(@alignCast(b.contents())))[0..n];
    }
    pub fn deinit(b: Buffer) void {
        if (!b.id.alive or b.id.enrolled) b.id.record.bad += 1;
        if (b.id.alive) b.id.record.gpa.free(b.id.data);
        b.id.alive = false;
    }
};

pub const Device = struct {
    record: *Record,
    pub fn buffer(d: Device, bytes: usize, _: usize) !Buffer {
        if (d.record.fail_at == d.record.allocations.items.len) return error.InjectedBufferFailure;
        const p = try d.record.gpa.create(Allocation);
        errdefer d.record.gpa.destroy(p);
        const data = try d.record.gpa.alignedAlloc(u8, .fromByteUnits(256), @max(1, @min(bytes, 1024 * 1024)));
        errdefer d.record.gpa.free(data);
        @memset(data, 0);
        p.* = .{ .record = d.record, .data = data, .bytes = bytes };
        try d.record.allocations.append(d.record.gpa, p);
        return .{ .id = p };
    }
    pub fn queue(d: Device) !Queue {
        return d.record.queue();
    }
    pub fn maxWorkingSet(_: Device) usize {
        return 256 * ResidencySet.GiB;
    }
    pub fn tensorUnits(_: Device) bool {
        return false;
    }
    pub fn allocated(d: Device) usize {
        var bytes: usize = 0;
        for (d.record.allocations.items) |p| if (p.alive) {
            bytes += p.bytes;
        };
        return bytes;
    }
    pub fn residencySet(d: Device, _: usize) !ResidencySet {
        if (d.record.refuse_set) return error.InjectedSetUnavailable;
        if (d.record.active) return error.SetAlreadyActive;
        d.record.active = true;
        return .{ .record = d.record };
    }
};

pub const ResidencySet = struct {
    record: *Record,
    pub const GiB = real.ResidencySet.GiB;
    pub const margin = real.ResidencySet.margin;
    pub const share_percent = real.ResidencySet.share_percent;
    pub const fitsUnder = real.ResidencySet.fitsUnder;
    pub const fits = real.ResidencySet.fits;
    pub const refusedUnder = real.ResidencySet.refusedUnder;
    pub const gibs = real.ResidencySet.gibs;
    pub fn totalRam() ?u64 {
        return 256 * GiB;
    }
    pub const Follow = struct { ctx: *anyopaque, join: *const fn (*anyopaque, Buffer) void, leave: *const fn (*anyopaque, Buffer) void };
    pub fn add(s: ResidencySet, b: Buffer) void {
        if (!s.record.active or !b.id.alive or b.id.enrolled) s.record.bad += 1;
        b.id.enrolled = true;
    }
    pub fn remove(s: ResidencySet, b: Buffer) void {
        if (!s.record.active or !b.id.alive or !b.id.enrolled) s.record.bad += 1;
        b.id.enrolled = false;
    }
    pub fn commit(s: ResidencySet) void {
        if (s.record.set_commits == 0) for (s.record.allocations.items) |p| {
            if (p.alive and !p.enrolled) s.record.initial_missing += 1;
        };
        s.record.set_commits += 1;
    }
    pub fn requestResidency(_: ResidencySet) void {}
    pub fn deinit(s: ResidencySet) void {
        for (s.record.allocations.items) |p| p.enrolled = false;
        s.record.active = false;
    }
};

pub const counters = struct {
    pub const Fence = struct {
        pub fn init(_: Device) !@This() {
            return .{};
        }
        pub fn deinit(_: @This()) void {}
        pub fn waitCompute(_: @This(), _: ComputeEncoder) void {}
        pub fn update(_: @This(), _: ComputeEncoder) void {}
    };
};

pub const Queue = struct {
    pub fn isMetal4(_: Queue) bool {
        return false;
    }
    record: *Record,
    pub fn deinit(q: Queue) void {
        q.record.queue_releases += 1;
    }
    pub fn commandBuffer(q: Queue) CommandBuffer {
        return q.record.command();
    }
    pub fn commandBufferUnretained(q: Queue) CommandBuffer {
        return q.commandBuffer();
    }
    pub fn addResidencySet(q: Queue, _: ResidencySet) void {
        q.record.attached = true;
    }
    pub fn removeResidencySet(q: Queue, _: ResidencySet) void {
        q.record.attached = false;
    }
};

pub const CommandBuffer = struct {
    record: *Record,
    index: usize = 0,
    id: objc.Id = undefined,
    pub fn useResidencySet(c: CommandBuffer, _: ResidencySet) void {
        c.record.uses += 1;
    }
    pub fn blit(c: CommandBuffer) BlitEncoder {
        return .{ .record = c.record };
    }
    pub fn compute(c: CommandBuffer, _: DispatchType) ComputeEncoder {
        return .{ .record = c.record, .index = c.index };
    }
    pub fn commit(c: CommandBuffer) void {
        c.record.commits += 1;
        c.record.commands.items[c.index].committed = true;
    }
    pub fn wait(c: CommandBuffer) void {
        c.record.waits += 1;
        c.record.complete(c.index);
    }
    pub fn failure(_: CommandBuffer) ?[]const u8 {
        return null;
    }
    pub fn gpuStart(_: CommandBuffer) f64 {
        return 0;
    }
    pub fn gpuEnd(_: CommandBuffer) f64 {
        return 0;
    }
    pub fn gpuSeconds(_: CommandBuffer) f64 {
        return 0;
    }
    pub fn retain(c: CommandBuffer) CommandBuffer {
        return c;
    }
    pub fn release(c: CommandBuffer) void {
        c.record.commands.items[c.index].released = true;
    }
    pub fn waitFor(_: CommandBuffer, _: SharedEvent, _: u64) void {}
    pub fn signal(_: CommandBuffer, _: SharedEvent, _: u64) void {}
    pub fn status(_: CommandBuffer) types.CommandBufferStatus {
        return .completed;
    }
};

pub const BlitEncoder = struct {
    record: *Record,
    pub fn copy(e: BlitEncoder, from: Buffer, at: usize, to: Buffer, out: usize, n: usize) void {
        if (at > from.length() or n > from.length() - at or out > to.length() or n > to.length() - out) {
            e.record.bad += 1;
            return;
        }
        if (at + n <= from.id.data.len and out + n <= to.id.data.len)
            std.mem.copyForwards(u8, to.contents()[out..][0..n], from.contents()[at..][0..n]);
        e.record.copies += 1;
    }
    pub fn fill(_: BlitEncoder, b: Buffer, at: usize, n: usize, value: u8) void {
        if (at + n <= b.id.data.len) @memset(b.contents()[at..][0..n], value);
    }
    pub fn end(_: BlitEncoder) void {}
};

pub const ComputeEncoder = struct {
    id: objc.Id = @ptrFromInt(1),
    record: *Record,
    index: usize,
    pipeline: *const Pipeline = undefined,
    pub fn setPipeline(e: ComputeEncoder, pipeline: Pipeline) void {
        e.record.commands.items[e.index].pipeline = pipeline.name;
    }
    pub fn setBuffer(e: ComputeEncoder, b: Buffer, off: usize, slot: usize) void {
        e.record.commands.items[e.index].buffers[slot] = .{ .buf = b, .off = off };
    }
    pub fn setValue(_: ComputeEncoder, _: anytype, _: usize) void {}
    pub fn setBytes(e: ComputeEncoder, bytes: []const u8, slot: usize) void {
        e.record.commands.items[e.index].setBytes(bytes, slot);
    }
    pub fn dispatchThreads(e: ComputeEncoder, g: Size, t: Size) void {
        e.dispatchGroups(g, t);
    }
    pub fn dispatchGroups(e: ComputeEncoder, g: Size, _: Size) void {
        e.record.commands.items[e.index].draw(g.width);
    }
    pub fn dispatchIndirect(_: ComputeEncoder, _: Buffer, _: usize, _: Size) void {}
    pub fn barrier(_: ComputeEncoder) void {}
    pub fn updateFence(_: ComputeEncoder, _: objc.Id) void {}
    pub fn waitForFence(_: ComputeEncoder, _: objc.Id) void {}
    pub fn end(_: ComputeEncoder) void {}
};

pub fn recordForward(m: anytype, s: anytype, segments: anytype, ids: []const u32, options: anytype, comptime encode: anytype) !void {
    const cb = m.queue.commandBuffer();
    var row: usize = 0;
    for (segments) |seg| {
        for (0..seg.rows) |j| {
            const cache = seg.cache;
            const dst: Buffer = if (options.all) s.logits_all else cache.logits;
            cb.record.commands.items[cb.index].add(.{ .forward = .{
                .source = if (options.ids) |x| .{ .buf = x.buf, .off = x.off + j * 4 } else null,
                .token = ids[row + j],
                .position = cache.len + j,
                .out = .{ .buf = dst, .off = if (options.all) (row + j) * 128 else 0 },
            } });
        }
        row += seg.rows;
    }
    const enc = cb.compute(.serial);
    encode(m, enc, s, .{ .buf = if (options.all) s.logits_all else segments[0].cache.logits }, options.draw, options.draws, 32);
    cb.commit();
    for (segments) |seg| if (seg.cache.pending != null) {
        seg.cache.conv_backed_up = true;
    };
    if (options.flight) |out| {
        out.* = cb.retain();
    } else cb.wait();
}

pub fn recordHostDraw(device: Device) void {
    device.record.host_scans += 1;
}
