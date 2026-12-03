//! Recording-only Metal boundary for the Inkling forward-order host test (no Objective-C, devices or shaders).
const std = @import("std");
pub const Pipeline = u32;
pub const Device = struct {
    pub fn init() !@This() {
        return error.SkipZigTest;
    }
    pub fn deinit(_: @This()) void {}
    pub fn buffer(_: @This(), bytes: usize, _: u32) !Buffer {
        return .{ .id = bytes };
    }
};
pub const Library = u32;
pub const ResourceOptions = struct {
    pub const shared: u32 = 1;
    pub const untracked: u32 = 2;
};
pub const ResidencySet = struct {
    pub const Follow = struct {};
};
pub const Buffer = struct {
    id: usize,
    bytes: usize = 1 << 30,
    pub fn length(b: @This()) usize {
        return b.bytes;
    }
    pub fn contents(_: @This()) [*]u8 {
        return @constCast((&[_]u8{}).ptr);
    }
    pub fn deinit(_: @This()) void {}
};
pub const Size = struct {
    width: usize = 1,
    height: usize = 1,
    depth: usize = 1,
    pub fn of(x: usize, y: usize, z: usize) @This() {
        return .{ .width = x, .height = y, .depth = z };
    }
};
pub const Bound = struct { id: usize = 0, off: usize = 0 };
pub const Pass = struct {
    pipe: u32 = 0,
    buffers: [16]Bound = @splat(.{}),
    values: [16][64]u8 = @splat(@splat(0)),
    lengths: [16]usize = @splat(0),
    grid: Size = .{},
    threads: Size = .{},
    direct: bool = false,
};
pub const EventKind = enum { pass, barrier, end };
pub const Event = struct { kind: EventKind, pass: Pass = .{} };
pub const Record = struct {
    current: Pass = .{},
    passes: [16]Pass = undefined,
    n: usize = 0,
    events: [128]Event = undefined,
    event_count: usize = 0,
    commits: usize = 0,
    waits: usize = 0,
    fn add(r: *@This(), kind: EventKind, pass: Pass) void {
        r.events[r.event_count] = .{ .kind = kind, .pass = pass };
        r.event_count += 1;
    }
};
pub const ComputeEncoder = struct {
    r: *Record,
    pub fn setPipeline(e: @This(), p: Pipeline) void {
        e.r.current.pipe = p;
    }
    pub fn setBuffer(e: @This(), b: Buffer, off: usize, i: usize) void {
        e.r.current.buffers[i] = .{ .id = b.id, .off = off };
    }
    pub fn setValue(e: @This(), v: anytype, i: usize) void {
        e.setBytes(std.mem.asBytes(&v), i);
    }
    pub fn setBytes(e: @This(), bytes: []const u8, i: usize) void {
        e.r.current.lengths[i] = bytes.len;
        @memcpy(e.r.current.values[i][0..bytes.len], bytes);
    }
    fn dispatch(e: @This(), g: Size, t: Size, direct: bool) void {
        e.r.current.grid = g;
        e.r.current.threads = t;
        e.r.current.direct = direct;
        e.r.passes[e.r.n] = e.r.current;
        e.r.n += 1;
        e.r.add(.pass, e.r.current);
        e.r.current = .{};
    }
    pub fn dispatchGroups(e: @This(), g: Size, t: Size) void {
        e.dispatch(g, t, false);
    }
    pub fn dispatchThreads(e: @This(), g: Size, t: Size) void {
        e.dispatch(g, t, true);
    }
    pub fn barrier(e: @This()) void {
        e.r.add(.barrier, .{});
    }
    pub fn end(e: @This()) void {
        e.r.add(.end, .{});
    }
};

pub const Queue = struct {
    r: *Record,
    pub fn commandBuffer(q: @This()) CommandBuffer {
        return .{ .r = q.r };
    }
};
pub const CommandBuffer = struct {
    r: *Record,
    pub fn compute(cb: @This(), _: anytype) ComputeEncoder {
        return .{ .r = cb.r };
    }
    pub fn commit(cb: @This()) void {
        cb.r.commits += 1;
    }
    pub fn wait(cb: @This()) void {
        cb.r.waits += 1;
    }
    pub fn failure(_: @This()) ?[]const u8 {
        return null;
    }
    pub fn gpuSeconds(_: @This()) f64 {
        return 0;
    }
};

pub const objc = struct {
    pub const Pool = struct {
        pub fn push() Pool {
            return .{};
        }
        pub fn pop(_: Pool) void {}
    };
};
