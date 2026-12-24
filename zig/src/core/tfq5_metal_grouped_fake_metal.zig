//! The Metal calls tfq5_metal_grouped.zig makes, recorded on the host; a library or pipeline can be made to fail.
const std = @import("std");

pub var fail_library = false;
pub var narrow: ?[]const u8 = null;
pub var live: isize = 0;

pub const Size = struct { width: usize = 1, height: usize = 1, depth: usize = 1 };

pub const ResourceOptions = struct {
    pub const private: usize = 2 << 4;
};

pub const CompileOptions = struct {
    pub fn mlx() CompileOptions {
        return .{};
    }
};

pub const Buffer = struct {
    id: usize,
    len: usize,

    pub fn deinit(_: Buffer) void {
        live -= 1;
    }
};

pub const Device = struct {
    pub fn buffer(_: Device, len: usize, _: usize) !Buffer {
        live += 1;
        return .{ .id = 0xB0F, .len = len };
    }
};

pub const Library = struct {
    pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
        if (fail_library) return error.LibraryFailed;
        live += 1;
        return .{};
    }

    pub fn deinit(_: Library) void {
        live -= 1;
    }
};

pub const Pipeline = struct {
    name: []const u8,

    pub fn init(_: Device, _: Library, name: []const u8, _: bool) !Pipeline {
        live += 1;
        return .{ .name = name };
    }

    pub fn maxThreads(p: Pipeline) usize {
        if (narrow) |n| if (std.mem.eql(u8, n, p.name)) return 64;
        return 1024;
    }

    pub fn deinit(_: Pipeline) void {
        live -= 1;
    }
};

/// One encoder call: a pipeline, a buffer binding, a value, a dispatch or a barrier.
pub const Call = union(enum) {
    pipeline: []const u8,
    buffer: struct { id: usize, off: usize, at: usize },
    value: usize,
    dispatch: struct { groups: Size, threads: Size },
    barrier,
};

pub const Encoder = struct {
    calls: [64]Call = undefined,
    n: usize = 0,

    fn put(e: *Encoder, c: Call) void {
        e.calls[e.n] = c;
        e.n += 1;
    }
    pub fn setPipeline(e: *Encoder, p: Pipeline) void {
        e.put(.{ .pipeline = p.name });
    }
    pub fn setBuffer(e: *Encoder, b: Buffer, off: usize, at: usize) void {
        e.put(.{ .buffer = .{ .id = b.id, .off = off, .at = at } });
    }
    pub fn setValue(e: *Encoder, v: anytype, at: usize) void {
        _ = v;
        e.put(.{ .value = at });
    }
    pub fn dispatchGroups(e: *Encoder, groups: Size, threads: Size) void {
        e.put(.{ .dispatch = .{ .groups = groups, .threads = threads } });
    }
    pub fn barrier(e: *Encoder) void {
        e.put(.barrier);
    }
};
