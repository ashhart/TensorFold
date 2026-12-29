//! Host allocations, set membership and keepalive commands recorded without Objective-C or a GPU.
const std = @import("std");
const real = @import("src/metal/metal.zig");
const Self = @This();
pub const ResourceOptions = real.ResourceOptions;
pub const types = real.types;
pub const ResourceUsage = real.ResourceUsage;
pub const Size = real.Size;
pub const DispatchType = real.DispatchType;
pub const phase_trace = real.phase_trace;
pub const pass_metrics = real.pass_metrics;
pub const Pipeline = struct {
    id: real.objc.Id,
    pub fn init(_: Device, _: Library, _: []const u8, _: bool) !@This() {
        return .{ .id = @ptrFromInt(1) };
    }
    pub fn initOptional(_: Device, _: Library, _: []const u8, _: bool) !@This() {
        return .{ .id = @ptrFromInt(1) };
    }
    pub fn fromSource(device: Device, source: []const u8, options: CompileOptions, name: []const u8) !@This() {
        const lib = try Library.fromSource(device, source, options);
        defer lib.deinit();
        return init(device, lib, name, false);
    }
    pub fn loadAll(device: Device, library: Library, names: anytype, out: []@This(), indirect: bool) !void {
        std.debug.assert(out.len == names.len);
        var built_count: usize = 0;
        errdefer deinitAll(out[0..built_count]);
        for (names, 0..) |name, i| {
            out[i] = try init(device, library, name, indirect);
            built_count += 1;
        }
    }
    pub fn fromSourceAll(device: Device, source: []const u8, options: CompileOptions, names: anytype, out: []@This()) !void {
        const lib = try Library.fromSource(device, source, options);
        defer lib.deinit();
        try loadAll(device, lib, names, out, false);
    }
    pub fn deinitAll(pipes: []const @This()) void {
        for (pipes) |item| item.deinit();
    }
    pub fn deinit(_: @This()) void {}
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
    pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !@This() {
        return .{};
    }
    pub fn deinit(_: @This()) void {}
};
pub const CompileOptions = struct {
    pub fn mlx() @This() {
        return .{};
    }
    pub fn mlxPrecise() @This() {
        return .{};
    }
};
pub fn PipelineTable(comptime names: anytype) type {
    return struct {
        const Table = @This();
        items: [names.len]Pipeline,

        pub fn init(device: Device, library: Library) !Table {
            return initIndirect(device, library, false);
        }
        pub fn initIndirect(device: Device, library: Library, indirect: bool) !Table {
            var out: Table = undefined;
            try Pipeline.loadAll(device, library, names, &out.items, indirect);
            return out;
        }
        pub fn fromSource(device: Device, source: []const u8, options: CompileOptions) !Table {
            var out: Table = undefined;
            try Pipeline.fromSourceAll(device, source, options, names, &out.items);
            return out;
        }
        pub fn get(self: *const Table, comptime key: []const u8) Pipeline {
            inline for (names, 0..) |name, i| if (comptime std.mem.eql(u8, name, key)) return self.items[i];
            @compileError("unknown Metal pipeline " ++ key);
        }
        pub fn deinit(self: *Table) void {
            Pipeline.deinitAll(&self.items);
        }
    };
}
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
pub const ane_share = real.ane_share;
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
pub const lfm = real.lfm.For(Self);
pub const kv_cache = real.kv_cache.For(Self);
pub const kv_copy = real.kv_copy;
pub const kv_snapshot = real.kv_snapshot.For(Self);
pub const vision_ops = real.vision_ops.For(Self);
pub const lane_backend = real.lane_backend.For(Self);
pub const resident = struct {
    pub const trace = real.resident.trace;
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
    pub fn msg(comptime R: type, id: Id, comptime selector: [:0]const u8, _: anytype) R {
        if (R == ?Id) {
            std.debug.assert(std.mem.eql(u8, selector, "newFence"));
            return id;
        }
        std.debug.assert(R == void);
        const record: *Record = @ptrCast(@alignCast(id));
        if (std.mem.eql(u8, selector, "updateFence:")) record.fence_updates += 1;
        if (std.mem.eql(u8, selector, "waitForFence:")) record.fence_waits += 1;
    }
    pub const Pool = struct {
        pub fn push() @This() {
            return .{};
        }
        pub fn pop(_: @This()) void {}
    };
};

const Allocation = struct { record: *Record, data: []align(256) u8, bytes: usize, alive: bool = true, enrolled: bool = false, set: usize = 0 };
/// One residency set the device handed out: an owner may spread its buffers over several.
pub const SetState = struct { live: bool = false, requested: bool = false, attached: bool = false, uses: usize = 0 };
pub const Record = struct {
    gpa: std.mem.Allocator,
    allocations: std.ArrayList(*Allocation) = .empty,
    sets: std.ArrayList(SetState) = .empty,
    max_live: usize = 1, // an owner that holds more than this many live sets at once is refused
    commits: usize = 0,
    waits: usize = 0,
    queue_releases: usize = 0,
    uses: usize = 0,
    copies: usize = 0,
    passes: [512]Pass = undefined,
    pass_count: usize = 0,
    capture: bool = false,
    record_passes: bool = false,
    current: Pass = .{},
    fence_updates: usize = 0,
    fence_waits: usize = 0,
    logits: usize = 0,
    bad: usize = 0,
    set_commits: usize = 0,
    initial_missing: usize = 0,
    fail_at: ?usize = null,
    refuse_set: bool = false,
    /// The set made at this index fails; earlier ones succeed.
    refuse_set_at: ?usize = null,
    /// Buffers over 4 KiB report their length but hold one byte, for owners past hundreds of GiB.
    hollow: bool = false,

    pub fn device(r: *Record) Device {
        return .{ .record = r, .id = @ptrCast(r) };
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
        r.sets.deinit(r.gpa);
    }
    pub fn live(r: *const Record) usize {
        var n: usize = 0;
        for (r.sets.items) |s| n += @intFromBool(s.live);
        return n;
    }
    pub fn check(r: *const Record) !void {
        try std.testing.expectEqual(@as(usize, 0), r.bad);
        for (r.allocations.items) |p| try std.testing.expectEqual(p.alive and r.live() > 0, p.enrolled);
    }
    pub fn allFreed(r: *const Record) !void {
        try std.testing.expectEqual(@as(usize, 0), r.bad);
        for (r.sets.items) |s| try std.testing.expect(!s.live and !s.attached);
        for (r.allocations.items) |p| try std.testing.expect(!p.alive);
    }
    pub fn checkInitial(r: *const Record) !void {
        try std.testing.expect(r.set_commits > 0);
        try std.testing.expectEqual(@as(usize, 0), r.initial_missing);
    }
};

pub const Buffer = struct {
    pub fn didModifyAll(_: Buffer) void {}
    id: *Allocation,
    pub fn length(b: Buffer) usize {
        return b.id.bytes;
    }
    pub fn contents(b: Buffer) [*]u8 {
        return b.id.data.ptr;
    }
    pub fn gpuAddress(b: Buffer) u64 {
        return @intFromPtr(b.contents());
    }
    pub fn slice(b: Buffer, comptime T: type, n: usize) []T {
        return @as([*]T, @ptrCast(@alignCast(b.contents())))[0..@min(n, b.id.data.len / @sizeOf(T))]; // a hollow buffer holds one byte
    }
    pub fn deinit(b: Buffer) void {
        if (!b.id.alive or b.id.enrolled) b.id.record.bad += 1;
        if (b.id.alive) b.id.record.gpa.free(b.id.data);
        b.id.alive = false;
    }
};

pub const Bound = struct { id: usize = 0, off: usize = 0, buffer: ?Buffer = null, offset: usize = 0 };
pub const Binding = Bound;
pub const Pass = struct {
    pipe: usize = 0,
    pipeline: ?objc.Id = null,
    buffers: [16]Bound = @splat(.{}),
    values: [16][64]u8 = @splat(@splat(0)),
    lengths: [16]usize = @splat(0),
    output: ?Buffer = null,
    grid: Size = .{ .width = 0 },
    threads: Size = .{ .width = 0 },
    direct: bool = false,
};

pub const Device = struct {
    id: objc.Id = @ptrFromInt(1),
    record: *Record,
    pub fn init() !Device {
        return error.NoDevice;
    }
    pub fn deinit(_: Device) void {}
    pub fn name(_: Device) [*:0]const u8 {
        return "recording";
    }
    pub fn generation(_: Device) u32 {
        return 15;
    }
    pub fn maxBufferLength(_: Device) u64 {
        return 1 << 30;
    }
    pub fn responds(_: Device, comptime _: [:0]const u8) bool {
        return false;
    }
    pub fn queue(d: Device) !Queue {
        return .{ .record = d.record };
    }
    pub fn hasMetal4(_: Device) bool {
        return false;
    }
    pub fn queue4(d: Device) !Queue {
        return .{ .record = d.record };
    }
    pub fn bufferNoCopy(d: Device, _: *anyopaque, len: usize, options: usize) !Buffer {
        return d.buffer(len, options);
    }
    pub fn sharedEvent(_: Device) !SharedEvent {
        return .{};
    }
    pub fn event(_: Device) !Event {
        return .{ .id = @ptrFromInt(1) };
    }
    pub fn buffer(d: Device, bytes: usize, _: usize) !Buffer {
        if (d.record.fail_at == d.record.allocations.items.len) return error.InjectedBufferFailure;
        const p = try d.record.gpa.create(Allocation);
        errdefer d.record.gpa.destroy(p);
        const data = try d.record.gpa.alignedAlloc(u8, .fromByteUnits(256), if (d.record.hollow and bytes > 4096) 1 else @max(1, bytes));
        errdefer d.record.gpa.free(data);
        @memset(data, 0);
        p.* = .{ .record = d.record, .data = data, .bytes = bytes };
        try d.record.allocations.append(d.record.gpa, p);
        return .{ .id = p };
    }
    pub fn tensorUnits(_: Device) bool {
        return false;
    }
    pub fn maxWorkingSet(_: Device) usize {
        return 256 * ResidencySet.GiB;
    }
    pub fn allocated(d: Device) usize {
        var bytes: usize = 0;
        for (d.record.allocations.items) |p| if (p.alive) {
            bytes += p.bytes;
        };
        return bytes;
    }
    pub fn residencySet(d: Device, _: usize) !ResidencySet {
        if (d.record.refuse_set or d.record.refuse_set_at == d.record.sets.items.len) return error.InjectedSetUnavailable;
        if (d.record.live() == d.record.max_live) return error.SetAlreadyActive;
        try d.record.sets.append(d.record.gpa, .{ .live = true });
        return .{ .record = d.record, .i = d.record.sets.items.len - 1 };
    }
};

pub const ResidencySet = struct {
    record: *Record,
    i: usize,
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
        if (!s.record.sets.items[s.i].live or !b.id.alive or b.id.enrolled) s.record.bad += 1;
        b.id.enrolled = true;
        b.id.set = s.i;
    }
    pub fn remove(s: ResidencySet, b: Buffer) void {
        if (!s.record.sets.items[s.i].live or !b.id.alive or !b.id.enrolled or b.id.set != s.i) s.record.bad += 1;
        b.id.enrolled = false;
    }
    pub fn commit(s: ResidencySet) void {
        if (s.record.set_commits == 0) for (s.record.allocations.items) |p| {
            if (p.alive and !p.enrolled) s.record.initial_missing += 1;
        };
        s.record.set_commits += 1;
    }
    pub fn requestResidency(s: ResidencySet) void {
        if (!s.record.sets.items[s.i].live) s.record.bad += 1;
        s.record.sets.items[s.i].requested = true;
    }
    pub fn deinit(s: ResidencySet) void {
        if (!s.record.sets.items[s.i].live or s.record.sets.items[s.i].attached) s.record.bad += 1;
        for (s.record.allocations.items) |p| if (p.set == s.i) {
            p.enrolled = false;
        };
        s.record.sets.items[s.i].live = false;
    }
};

pub const Queue = struct {
    record: *Record,
    pub fn deinit(q: Queue) void {
        q.record.queue_releases += 1;
    }
    pub fn commandBuffer(q: Queue) CommandBuffer {
        return .{ .record = q.record };
    }
    pub fn commandBufferUnretained(q: Queue) CommandBuffer {
        return q.commandBuffer();
    }
    pub fn addResidencySet(q: Queue, s: ResidencySet) void {
        const set = &q.record.sets.items[s.i];
        if (!set.live or set.attached) q.record.bad += 1;
        set.attached = true;
    }
    pub fn removeResidencySet(q: Queue, s: ResidencySet) void {
        const set = &q.record.sets.items[s.i];
        if (!set.live or !set.attached) q.record.bad += 1;
        set.attached = false;
    }
};

pub const CommandBuffer = struct {
    record: *Record,
    id: objc.Id = undefined,
    pub fn useResidencySet(c: CommandBuffer, s: ResidencySet) void {
        c.record.uses += 1;
        if (!c.record.sets.items[s.i].live) c.record.bad += 1;
        c.record.sets.items[s.i].uses += 1;
    }
    pub fn blit(c: CommandBuffer) BlitEncoder {
        return .{ .record = c.record };
    }
    pub fn compute(c: CommandBuffer, _: DispatchType) ComputeEncoder {
        return .{ .record = c.record, .id = @ptrCast(c.record) };
    }
    pub fn commit(c: CommandBuffer) void {
        c.record.commits += 1;
    }
    pub fn wait(c: CommandBuffer) void {
        c.record.waits += 1;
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
    pub fn gpuTimes(_: CommandBuffer) ?[2]f64 {
        return .{ 0, 0 };
    }
    pub fn gpuSeconds(_: CommandBuffer) f64 {
        return 0;
    }
    pub fn retain(c: CommandBuffer) CommandBuffer {
        return c;
    }
    pub fn release(_: CommandBuffer) void {}
    pub fn waitFor(_: CommandBuffer, _: SharedEvent, _: u64) void {}
    pub fn signal(_: CommandBuffer, _: SharedEvent, _: u64) void {}
    pub fn status(_: CommandBuffer) types.CommandBufferStatus {
        return .completed;
    }
};

/// A recording runs its encoders in order, so a fence holds nothing and allocates nothing.
pub const Fence = struct {
    id: objc.Id = @ptrFromInt(1),
    pub fn deinit(_: Fence) void {}
};

pub const BlitEncoder = struct {
    record: *Record,
    pub fn copy(e: BlitEncoder, from: Buffer, at: usize, to: Buffer, out: usize, n: usize) void {
        if (at > from.id.data.len or n > from.id.data.len - at or out > to.id.data.len or n > to.id.data.len - out) {
            e.record.bad += 1;
            return;
        }
        std.mem.copyForwards(u8, to.contents()[out..][0..n], from.contents()[at..][0..n]);
        e.record.copies += 1;
    }
    pub fn fill(e: BlitEncoder, buffer: Buffer, at: usize, n: usize, value: u8) void {
        if (at > buffer.length() or n > buffer.length() - at) {
            e.record.bad += 1;
            return;
        }
        @memset(buffer.contents()[at..][0..n], value);
    }
    pub fn end(_: BlitEncoder) void {}
};

pub const ComputeEncoder = struct {
    id: objc.Id = @ptrFromInt(1),
    record: *Record,
    pub fn setPipeline(e: @This(), p: Pipeline) void {
        if (!e.record.capture and !e.record.record_passes) return;
        e.record.current = .{ .pipe = @intFromPtr(p.id), .pipeline = p.id };
    }
    pub fn setBuffer(e: @This(), b: Buffer, off: usize, at: usize) void {
        if (!e.record.capture and !e.record.record_passes) return;
        if (at < e.record.current.buffers.len) e.record.current.buffers[at] = .{ .id = @intFromPtr(b.id), .off = off, .buffer = b, .offset = off };
        if (at == 5) e.record.current.output = b;
    }
    pub fn setValue(e: @This(), v: anytype, at: usize) void {
        e.setBytes(std.mem.asBytes(&v), at);
    }
    pub fn setBytes(e: @This(), bytes: []const u8, at: usize) void {
        if (!e.record.capture and !e.record.record_passes) return;
        if (at >= e.record.current.values.len) return;
        const n = @min(bytes.len, e.record.current.values[at].len);
        e.record.current.lengths[at] = bytes.len;
        @memcpy(e.record.current.values[at][0..n], bytes[0..n]);
    }
    fn dispatch(e: @This(), grid: Size, threads: Size, direct: bool) void {
        const r = e.record;
        if (!r.capture and !r.record_passes) return;
        r.current.grid = grid;
        r.current.threads = threads;
        r.current.direct = direct;
        if (r.logits != 0 and r.current.buffers[5].id == r.logits and r.current.lengths[4] == 24) {
            const dims = std.mem.bytesToValue([6]i32, r.current.values[4][0..24]);
            const vocab: usize = @intCast(dims[1]);
            const rows: usize = @intCast(dims[3]);
            const out = r.current.output.?;
            const all = @as([*]u16, @ptrCast(@alignCast(out.contents() + r.current.buffers[5].off)))[0 .. rows * vocab];
            for (0..rows) |row| {
                const l = all[row * vocab ..][0..vocab];
                @memset(l, 0);
                if (row + 1 < vocab) l[row + 1] = 0x3f80; // each row's greedy token is its one-based global row
            }
        }
        if (r.pass_count == r.passes.len) {
            r.bad += 1;
            return;
        }
        r.passes[r.pass_count] = r.current;
        r.pass_count += 1;
        if (r.record_passes) r.current = .{};
    }
    pub fn dispatchThreads(e: @This(), grid: Size, threads: Size) void {
        e.dispatch(grid, threads, true);
    }
    pub fn dispatchGroups(e: @This(), grid: Size, threads: Size) void {
        e.dispatch(grid, threads, false);
    }
    pub fn dispatchIndirect(e: @This(), _: Buffer, _: usize, _: Size) void {
        e.dispatch(.{ .width = 0 }, .{ .width = 0 }, false);
    }
    pub fn barrier(_: @This()) void {}
    pub fn useResource(_: @This(), _: Buffer, _: usize) void {}
    pub fn updateFence(_: @This(), _: objc.Id) void {}
    pub fn waitForFence(_: @This(), _: objc.Id) void {}
    pub fn dispatchType(_: @This()) DispatchType {
        return .serial;
    }
    pub fn end(_: @This()) void {}
};

fn exercisePipelineHelpers(comptime M: type, device: M.Device, library: M.Library) !void {
    const names = [_][:0]const u8{ "alpha", "beta" };
    const opts = M.CompileOptions.mlxPrecise();
    const single = try M.Pipeline.fromSource(device, "kernel void alpha() {}", opts, "alpha");
    single.deinit();
    var pipes: [names.len]M.Pipeline = undefined;
    try M.Pipeline.fromSourceAll(device, "kernel void alpha() {}", opts, names, &pipes);
    M.Pipeline.deinitAll(&pipes);
    try M.Pipeline.loadAll(device, library, names, &pipes, false);
    M.Pipeline.deinitAll(&pipes);
    const Table = M.PipelineTable(names);
    var t0 = try Table.fromSource(device, "kernel void alpha() {}", opts);
    defer t0.deinit();
    _ = t0.get("alpha");
    _ = t0.get("beta");
    var t1 = try Table.init(device, library);
    defer t1.deinit();
    var t2 = try Table.initIndirect(device, library, true);
    defer t2.deinit();
}

test "residency recording metal: Pipeline and PipelineTable match production signatures" {
    var rec: Record = .{ .gpa = std.testing.allocator };
    defer rec.deinit();
    const device: Device = .{ .record = &rec };
    const library = try Library.fromSource(device, "kernel void alpha() {}", CompileOptions.mlx());
    defer library.deinit();
    try exercisePipelineHelpers(Self, device, library);
    if (comptime @import("builtin").target.os.tag == .macos) {
        const prod_check = struct {
            fn run(d: real.Device, l: real.Library) !void {
                try exercisePipelineHelpers(real, d, l);
            }
        }.run;
        _ = &prod_check;
    }
}
