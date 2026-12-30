//! Test-only Metal facade: records real Qwen launches and rejects unsynchronized buffer hazards.
const std = @import("std");
pub const ResourceOptions = struct {
    pub const shared = 0;
    pub const untracked = 0;
};
pub const ResidencySet = struct {
    pub const Follow = struct { ctx: *anyopaque, join: *const fn (*anyopaque, Buffer) void, leave: *const fn (*anyopaque, Buffer) void };
};
pub const Size = struct {
    width: usize = 1,
    height: usize = 1,
    depth: usize = 1,
    pub fn of(x: usize, y: usize, z: usize) Size {
        return .{ .width = x, .height = y, .depth = z };
    }
};
pub const Allocations = struct { bytes: usize = 0, live: usize = 0, next: usize = 2000, attempts: usize = 0, fail_at: ?usize = null };
pub const Buffer = struct {
    id: usize,
    data: []align(16) u8,
    owner: ?*Allocations = null,
    pub fn length(b: Buffer) usize {
        return b.data.len;
    }
    pub fn contents(b: Buffer) [*]u8 {
        return b.data.ptr;
    }
    pub fn slice(b: Buffer, comptime T: type, n: usize) []T {
        std.debug.assert(n * @sizeOf(T) <= b.data.len);
        return @as([*]T, @ptrCast(@alignCast(b.data.ptr)))[0..n];
    }
    pub fn deinit(b: Buffer) void {
        if (b.owner) |a| {
            a.bytes -= b.data.len;
            a.live -= 1;
            std.testing.allocator.free(b.data);
        }
    }
};
pub const Device = struct {
    allocations: *Allocations,
    pub fn buffer(d: Device, bytes: usize, _: usize) !Buffer {
        d.allocations.attempts += 1;
        if (d.allocations.fail_at == d.allocations.attempts) return error.OutOfMemory;
        const data = try std.testing.allocator.alignedAlloc(u8, .@"16", @max(bytes, 16));
        d.allocations.bytes += data.len;
        d.allocations.live += 1;
        const id = d.allocations.next;
        d.allocations.next += 1;
        return .{ .id = id, .data = data, .owner = d.allocations };
    }
};
var pipeline_names: [256][]const u8 = undefined;
var pipeline_count: usize = 0;
pub const Pipeline = struct {
    id: usize,
    pub fn init(_: Device, _: Library, name: []const u8, _: bool) !Pipeline {
        for (pipeline_names[0..pipeline_count], 0..) |saved, i| if (std.mem.eql(u8, saved, name)) return .{ .id = i };
        const id = pipeline_count;
        pipeline_names[id] = name;
        pipeline_count += 1;
        return .{ .id = id };
    }
    pub fn deinit(_: Pipeline) void {}
    pub fn maxThreads(_: Pipeline) usize {
        return 1024;
    }
    pub fn staticThreadgroupBytes(_: Pipeline) usize {
        return 0;
    }
};
pub const Library = struct {
    pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
        return .{};
    }
    pub fn deinit(_: Library) void {}
};
pub const CompileOptions = struct {
    pub fn mlx() CompileOptions {
        return .{};
    }
};
const Binding = struct { buffer: Buffer, offset: usize };
const Access = struct { id: usize, offset: usize, write: bool, launch: usize };
pub const Event = struct { name: []const u8, barrier: bool };
pub const Recorder = struct {
    events: [2048]Event = undefined,
    n: usize = 0,
    bindings: [20]?Binding = @splat(null),
    pipeline: usize = 0,
    pending: [256]Access = undefined,
    accesses: usize = 0,
    unsafe: usize = 0,
    concurrent: bool = false,
    drop_barrier: ?usize = null,
    bad_event: ?usize = null,
    bad_previous: usize = 0,
    fenced: bool = false, // the last compute encoder updated the fence
    waited: bool = false, // the open blit waits on it
    drop_fence: bool = false,
    fn event(r: *Recorder, name: []const u8, is_barrier: bool) void {
        std.debug.assert(r.n < r.events.len);
        r.events[r.n] = .{ .name = name, .barrier = is_barrier };
        r.n += 1;
    }
    fn barrier(r: *Recorder) void {
        const at = r.n;
        r.event("barrier", true);
        if (r.drop_barrier != at) r.accesses = 0;
    }
    fn access(r: *Recorder, slot: usize, write: bool) void {
        const b = r.bindings[slot] orelse return;
        const new: Access = .{ .id = b.buffer.id, .offset = b.offset, .write = write, .launch = r.n - 1 };
        if (r.concurrent) for (r.pending[0..r.accesses]) |old| {
            if (old.launch != new.launch and old.id == new.id and old.offset == new.offset and (old.write or new.write)) {
                r.unsafe += 1;
                if (r.bad_event == null) {
                    r.bad_event = new.launch;
                    r.bad_previous = old.launch;
                }
            }
        };
        r.pending[r.accesses] = new;
        r.accesses += 1;
    }
    fn slots(r: *Recorder, comptime fmt: []const u8) void {
        inline for (fmt) |ch| switch (ch) {
            '0'...'9' => r.access(ch - '0', false),
            'a'...'t' => r.access(ch - 'a' + 10, false),
            'A'...'T' => r.access(ch - 'A', true),
            else => {},
        };
    }
    fn dispatch(r: *Recorder) void {
        const name = pipeline_names[r.pipeline];
        r.event(name, false);
        if (!r.concurrent) return;
        if (std.mem.indexOf(u8, name, "qmm_") != null) r.slots("0234G") else if (std.mem.eql(u8, name, "qwen35_embed")) r.slots("0123E") else if (std.mem.indexOf(u8, name, "norm_nores") != null) r.slots("01D") else if (std.mem.indexOf(u8, name, "qwen35_norm") != null) r.slots("012EF") else if (std.mem.eql(u8, name, "qwen35_delta_qkv_zab")) r.slots("01234678abcefgFJNR") else if (std.mem.indexOf(u8, name, "gdn_pre") != null) r.slots("01234567IJKLMN") else if (std.mem.indexOf(u8, name, "gdn_chain") != null) r.slots("012345FHI") else if (std.mem.indexOf(u8, name, "gdn_post") != null) r.slots("012E") else if (std.mem.eql(u8, name, "qwen35_attention_qkv")) r.slots("01234678abcFJN") else if (std.mem.eql(u8, name, "qwen35_head_norms")) r.slots("0123EF") else if (std.mem.eql(u8, name, "qwen35_head_norm")) r.slots("01C") else if (std.mem.eql(u8, name, "qwen35_queries")) r.slots("0B") else if (std.mem.startsWith(u8, name, "qwen35_keys")) r.slots("01CD") else if (std.mem.indexOf(u8, name, "attn_partial") != null) r.slots("012FGH") else if (std.mem.indexOf(u8, name, "attn_merge") != null) r.slots("012E") else if (std.mem.eql(u8, name, "qwen35_attention_gate")) r.slots("01C") else if (std.mem.eql(u8, name, "qwen35_gate_up_act")) r.slots("01234678JKL") else if (std.mem.indexOf(u8, name, "mlp_act") != null) r.slots("01C") else if (std.mem.eql(u8, name, "qwen35_argmax")) r.slots("0B");
    }
};
pub const ComputeEncoder = struct {
    recorder: *Recorder,
    pub fn setPipeline(e: ComputeEncoder, p: Pipeline) void {
        e.recorder.pipeline = p.id;
        e.recorder.bindings = @splat(null);
    }
    pub fn setBuffer(e: ComputeEncoder, b: Buffer, offset: usize, at: usize) void {
        e.recorder.bindings[at] = .{ .buffer = b, .offset = offset };
    }
    pub fn setValue(_: ComputeEncoder, _: anytype, _: usize) void {}
    pub fn setBytes(_: ComputeEncoder, _: []const u8, _: usize) void {}
    pub fn setThreadgroupMemory(_: ComputeEncoder, _: usize, _: usize) void {}
    pub fn waitForFence(_: ComputeEncoder, _: objc.Id) void {}
    pub fn dispatchThreads(e: ComputeEncoder, _: Size, _: Size) void {
        e.recorder.dispatch();
    }
    pub fn dispatchGroups(e: ComputeEncoder, _: Size, _: Size) void {
        e.recorder.dispatch();
    }
    pub fn barrier(e: ComputeEncoder) void {
        e.recorder.barrier();
    }
    pub fn updateFence(e: ComputeEncoder, _: objc.Id) void {
        e.recorder.fenced = !e.recorder.drop_fence;
    }
    pub fn end(_: ComputeEncoder) void {}
};
pub const Fence = struct { id: objc.Id = null };
/// Copies at once: a copy whose blit did not wait on the kernels' fence counts as a hazard.
pub const BlitEncoder = struct {
    recorder: *Recorder,
    pub fn waitForFence(b: BlitEncoder, _: objc.Id) void {
        b.recorder.waited = b.recorder.fenced;
    }
    pub fn copy(b: BlitEncoder, from: Buffer, from_offset: usize, to: Buffer, to_offset: usize, size: usize) void {
        b.recorder.event("blit_copy", false);
        if (!b.recorder.waited) b.recorder.unsafe += 1;
        @memcpy(to.data[to_offset..][0..size], from.data[from_offset..][0..size]);
    }
    pub fn end(b: BlitEncoder) void {
        b.recorder.fenced = false;
        b.recorder.waited = false;
    }
};
pub const CommandBuffer = struct {
    recorder: *Recorder,
    pub fn compute(cb: CommandBuffer, kind: enum { serial, concurrent }) ComputeEncoder {
        cb.recorder.concurrent = kind == .concurrent;
        return .{ .recorder = cb.recorder };
    }
    pub fn signal(_: CommandBuffer, _: SharedEvent, _: u64) void {}
    pub fn waitFor(_: CommandBuffer, _: SharedEvent, _: u64) void {}
    pub fn blit(cb: CommandBuffer) BlitEncoder {
        return .{ .recorder = cb.recorder };
    }
    pub fn commit(_: CommandBuffer) void {}
    pub fn wait(_: CommandBuffer) void {}
    pub fn failure(_: CommandBuffer) ?[]const u8 {
        return null;
    }
    pub fn gpuSeconds(_: CommandBuffer) f64 {
        return 0;
    }
};

pub const resident = struct {
    pub const fields = struct {
        pub fn apply(_: anytype, _: ResidencySet.Follow, _: bool) void {}
    };
};
pub const Queue = struct {
    recorder: *Recorder,
    pub fn commandBuffer(q: Queue) CommandBuffer {
        return .{ .recorder = q.recorder };
    }
};
pub const objc = struct {
    pub const Id = ?*anyopaque;
    pub const Pool = struct {
        pub fn push() Pool {
            return .{};
        }
        pub fn pop(_: Pool) void {}
    };
};
pub const SharedEvent = struct {
    pub fn deinit(_: SharedEvent) void {}
    pub fn value(_: SharedEvent) u64 {
        return 0;
    }
    pub fn set(_: SharedEvent, _: u64) void {}
};
/// The Neural Engine stand-ins the share facade compiles against; the host schedule never builds one.
pub const ane = struct {
    pub fn available() bool {
        return false;
    }
    pub const Surface = struct {
        buffer: Buffer,
        pub fn init(device: Device, bytes: usize) !Surface {
            return .{ .buffer = try device.buffer(bytes, 0) };
        }
        pub fn deinit(s: Surface) void {
            s.buffer.deinit();
        }
    };
    pub const Request = struct {
        pub fn run(_: Request) !void {}
        pub fn deinit(_: Request) void {}
    };
    pub const Program = struct {
        pub fn init(_: []const u8, _: []const u8) !Program {
            return error.NoNeuralEngine;
        }
        pub fn deinit(_: Program) void {}
        pub fn request(_: Program, _: Surface, _: Surface) !Request {
            return .{};
        }
    };
    pub const Blob = struct {
        offsets: [4]usize = .{ 0, 0, 0, 0 },
        bytes: []align(64) u8 = &.{},
        pub fn init(a: std.mem.Allocator, counts: []const usize) !Blob {
            var b: Blob = .{};
            var total: usize = 0;
            for (counts, 0..) |n, i| {
                b.offsets[i] = total;
                total += n * @sizeOf(f16);
            }
            b.bytes = try a.alignedAlloc(u8, .@"64", @max(total, 64));
            return b;
        }
        pub fn values(b: Blob, i: usize, n: usize) []f16 {
            const base: [*]f16 = @ptrCast(@alignCast(b.bytes.ptr + b.offsets[i]));
            return base[0..n];
        }
        pub fn deinit(b: Blob, a: std.mem.Allocator) void {
            if (b.bytes.len > 0) a.free(b.bytes);
        }
    };
    pub fn gateUpSlice(a: std.mem.Allocator, _: usize, _: usize, _: usize, _: usize) ![]u8 {
        return a.dupe(u8, "mil");
    }
};
/// The share shape the family code names; init always refuses because there is no Neural Engine on the host.
pub const ane_share = struct {
    pub const width = 128;
    pub const max_slices = 16;
    pub const build_threads = 8;
    pub const Shape = struct {
        input: u32,
        output: u32,
        layers: u32,
        weights: u64,
    };
    pub const Maker = *const fn (ctx: *anyopaque, thread: usize, layer: usize) anyerror!ane.Program;
    pub const Share = struct {
        columns: u32,
        shape: Shape,
        slices: u32,
        inputs: []ane.Surface,
        outputs: []ane.Surface,
        partial: ?Buffer,
        event: SharedEvent,
        fence: objc.Id,
        queue: Queue,
        pub fn bytes(shape: Shape) u64 {
            return 2 * shape.weights * shape.layers;
        }
        pub fn admissionBytes(shape: Shape, slices: u32, partial_bytes: u64) !u64 {
            const mul = std.math.mul;
            const weights = try mul(u64, 2, try mul(u64, shape.weights, shape.layers));
            const surfaces = try mul(u64, try mul(u64, @as(u64, shape.input) + shape.output, width), try mul(u64, slices, 2));
            return std.math.add(u64, weights, try std.math.add(u64, surfaces, partial_bytes));
        }
        pub fn totalBytes(shape: Shape, slices: u32, partial_bytes: u64, overhead: ?u64) !u64 {
            const known = try admissionBytes(shape, slices, partial_bytes);
            return std.math.add(u64, known, overhead orelse return error.MissingAneOverhead);
        }
        pub fn cacheBytes(s: *const Share, overhead: ?u64) !u64 {
            return totalBytes(s.shape, s.slices, s.partialBytes(), overhead);
        }
        fn partialBytes(s: *const Share) u64 {
            return if (s.partial) |p| p.length() else 0;
        }
        pub fn init(_: std.mem.Allocator, _: Device, _: Queue, _: *anyopaque, _: Maker, _: Shape, _: u32, _: u32, _: bool) !*Share {
            return error.NoNeuralEngine;
        }
        pub fn deinit(_: *Share) void {}
        pub fn capacity(s: *const Share) u32 {
            return s.slices * width;
        }
        pub fn next(_: *Share, _: usize, _: u32) [2]u64 {
            return .{ 0, 0 };
        }
        pub fn signal(_: *Share, _: anytype, _: u64, _: enum { serial, concurrent }) !void {}
        pub fn wait(_: *Share, _: anytype, _: u64, _: enum { serial, concurrent }) void {}
        pub fn drain(_: *Share) !void {}
    };
};
