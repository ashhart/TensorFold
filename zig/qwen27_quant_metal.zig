//! Records construction and dispatch only, without Objective-C, shader compilation or a device.
const std = @import("std");
const real = @import("real_metal");
const Self = @This();
pub const Size = real.Size;
pub const ResourceOptions = real.ResourceOptions;
pub const objc = struct {
    pub const Pool = struct {
        pub fn push() @This() {
            return .{};
        }
        pub fn pop(_: @This()) void {}
    };
};
pub const ResidencySet = struct {
    pub const Follow = struct {
        ctx: *anyopaque,
        join: *const fn (*anyopaque, Buffer) void,
        leave: *const fn (*anyopaque, Buffer) void,
    };
};
pub const resident = struct {
    pub const fields = real.resident.Fields(Self);
};
pub const CompileOptions = struct {
    pub fn mlx() CompileOptions {
        return .{};
    }
};
pub const Record = struct {
    libraries: usize = 0,
    pipelines: usize = 0,
    released: usize = 0,
    live_bytes: usize = 0,
    live_buffers: usize = 0,
    buffers_created: usize = 0,
    buffers_released: usize = 0,
    no_copy_calls: usize = 0,
    fail_no_copy: ?usize = null,
    copy_allocator: ?std.mem.Allocator = null,
    max_buffer: usize = std.math.maxInt(usize),
    fail_pipeline: bool = false,
    tensor_units: bool = true,
    max_threads: usize = 1024,
    name: []const u8 = "",
    width: u32 = 0,
    virtual_ids: usize = 0,
    barriers: usize = 0,
    bindings: [16]?Binding = @splat(null),
    xs: ?bool = null,
    current: usize = 0,
    rows: u32 = 0,
    launches: [256]struct { name: []const u8, threads: Size, width: u32, bindings: [16]?Binding, pipeline: usize, rows: u32, grid: Size, stride: i32, barriers: usize, xs: ?bool, input: ?Binding, output: ?Binding } = undefined,
    sums_stride: i32 = 0,
    count: usize = 0,
    pub fn device(r: *Record) Device {
        return .{ .r = r };
    }
    pub fn encoder(r: *Record) ComputeEncoder {
        return .{ .r = r };
    }
    pub fn virtual(r: *Record) Buffer {
        r.virtual_ids += 1;
        return .{ .r = r, .bytes = 1 << 40, .id = r.virtual_ids };
    }
};
pub const Buffer = struct {
    r: *Record,
    bytes: usize,
    owned: bool = false,
    id: usize = 0,
    data: ?[]u8 = null,
    pub fn length(b: Buffer) usize {
        return b.bytes;
    }
    pub fn contents(b: Buffer) [*]u8 {
        return if (b.data) |bytes| bytes.ptr else @panic("recording buffer cannot be read");
    }
    pub fn slice(b: Buffer, comptime T: type, n: usize) []T {
        return @as([*]T, @ptrCast(@alignCast(b.contents())))[0..n];
    }
    pub fn deinit(b: Buffer) void {
        if (b.data) |bytes| b.r.copy_allocator.?.free(bytes);
        if (b.owned) {
            b.r.live_bytes -= b.bytes;
            b.r.live_buffers -= 1;
            b.r.buffers_released += 1;
        }
    }
};
pub const Binding = struct { id: usize, offset: usize };
pub const Device = struct {
    r: *Record,
    pub fn tensorUnits(d: Device) bool {
        return d.r.tensor_units;
    }
    pub fn generation(d: Device) u32 {
        return if (d.r.tensor_units) 17 else 15;
    }
    pub fn name(_: Device) [*:0]const u8 {
        return ""; // no chip the cutover table lists: its generation's cutover, as before the per-chip key
    }
    pub fn buffer(d: Device, bytes: usize, _: usize) !Buffer {
        var b = d.makeBuffer(bytes);
        if (d.r.copy_allocator) |a| {
            b.data = a.alloc(u8, bytes) catch |err| {
                b.deinit();
                return err;
            };
        }
        return b;
    }
    pub fn bufferNoCopy(d: Device, _: *anyopaque, bytes: usize, _: usize) !Buffer {
        d.r.no_copy_calls += 1;
        if (d.r.fail_no_copy == d.r.no_copy_calls) return error.NoBuffer;
        return d.makeBuffer(bytes);
    }
    pub fn maxBufferLength(d: Device) u64 {
        return d.r.max_buffer;
    }
    fn makeBuffer(d: Device, bytes: usize) Buffer {
        d.r.live_bytes += bytes;
        d.r.live_buffers += 1;
        d.r.buffers_created += 1;
        return .{ .r = d.r, .bytes = bytes, .owned = true };
    }
    pub fn queue(_: Device) !Queue {
        return .{};
    }
};
pub const Library = struct {
    xs: ?bool = null,
    pub fn fromSource(d: Device, source: []const u8, _: CompileOptions) !Library {
        d.r.libraries += 1;
        const xs: ?bool = if (std.mem.startsWith(u8, source, "#define Q27_XS 0\n"))
            false
        else if (std.mem.startsWith(u8, source, "#define Q27_XS 64\n") or
            std.mem.startsWith(u8, source, "#define Q27_XS 128\n") or
            std.mem.startsWith(u8, source, "#define Q27_XS 1\n"))
            true
        else
            null;
        return .{ .xs = xs };
    }
    pub fn fromSourceWithLog(d: Device, source: []const u8, options: CompileOptions, _: []u8, len: *usize) !Library {
        len.* = 0;
        return fromSource(d, source, options);
    }
    pub fn deinit(_: Library) void {}
};
pub const Pipeline = struct {
    r: *Record,
    id: usize,
    xs: ?bool = null,
    name: []const u8,
    pub fn init(d: Device, lib: Library, name: []const u8, _: bool) !Pipeline {
        if (d.r.fail_pipeline) return error.PipelineBuild;
        d.r.pipelines += 1;
        return .{ .r = d.r, .id = d.r.pipelines, .xs = lib.xs, .name = name };
    }
    pub fn initWithLog(d: Device, lib: Library, name: []const u8, indirect: bool, _: []u8, len: *usize) !Pipeline {
        len.* = 0;
        return init(d, lib, name, indirect);
    }
    pub fn deinit(p: Pipeline) void {
        p.r.released += 1;
    }
    pub fn simdWidth(_: Pipeline) usize {
        return 32;
    }
    pub fn maxThreads(p: Pipeline) usize {
        return p.r.max_threads;
    }
};
pub const ComputeEncoder = struct {
    r: *Record,
    pub fn setPipeline(e: ComputeEncoder, p: Pipeline) void {
        e.r.current = p.id;
        e.r.xs = p.xs;
        e.r.name = p.name;
        e.r.width = 0;
        e.r.bindings = @splat(null);
    }
    pub fn setBuffer(e: ComputeEncoder, b: Buffer, offset: usize, at: usize) void {
        e.r.bindings[at] = .{ .id = b.id, .offset = offset };
    }
    pub fn setThreadgroupMemory(_: ComputeEncoder, _: usize, _: usize) void {}
    pub fn setValue(e: ComputeEncoder, v: anytype, at: usize) void {
        if (@TypeOf(v) == u32 and at == 5) e.r.width = v;
        if (@TypeOf(v) == [2]i32 and at == 3) {
            e.r.rows = @intCast(v[0]);
            e.r.sums_stride = v[1];
        }
    }
    pub fn dispatchGroups(e: ComputeEncoder, grid: Size, threads: Size) void {
        e.r.launches[e.r.count] = .{ .name = e.r.name, .threads = threads, .width = e.r.width, .bindings = e.r.bindings, .pipeline = e.r.current, .rows = e.r.rows, .grid = grid, .stride = e.r.sums_stride, .barriers = e.r.barriers, .xs = e.r.xs, .input = e.r.bindings[0], .output = e.r.bindings[5] };
        e.r.count += 1;
    }
    pub fn dispatchThreads(e: ComputeEncoder, grid: Size, threads: Size) void {
        if (std.mem.eql(u8, e.r.name, "q27_stack")) e.dispatchGroups(grid, threads);
    }
    pub fn barrier(e: ComputeEncoder) void {
        e.r.barriers += 1;
    }
    pub fn end(_: ComputeEncoder) void {}
};
pub const Queue = struct {
    pub fn deinit(_: Queue) void {}
    pub fn commandBuffer(_: Queue) CommandBuffer {
        @panic("recording test cannot submit commands");
    }
};
pub const CommandBuffer = struct {
    pub fn compute(_: CommandBuffer, _: real.DispatchType) ComputeEncoder {
        unreachable;
    }
    pub fn commit(_: CommandBuffer) void {
        unreachable;
    }
    pub fn wait(_: CommandBuffer) void {
        unreachable;
    }
    pub fn failure(_: CommandBuffer) ?[]const u8 {
        unreachable;
    }
    pub fn gpuSeconds(_: CommandBuffer) f64 {
        unreachable;
    }
};
