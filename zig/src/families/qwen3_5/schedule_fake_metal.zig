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
pub const Allocations = struct { bytes: usize = 0, live: usize = 0, next: usize = 2000 };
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
    pub fn dispatchThreads(e: ComputeEncoder, _: Size, _: Size) void {
        e.recorder.dispatch();
    }
    pub fn dispatchGroups(e: ComputeEncoder, _: Size, _: Size) void {
        e.recorder.dispatch();
    }
    pub fn barrier(e: ComputeEncoder) void {
        e.recorder.barrier();
    }
    pub fn updateFence(e: ComputeEncoder, _: usize) void {
        e.recorder.fenced = !e.recorder.drop_fence;
    }
    pub fn end(_: ComputeEncoder) void {}
};
pub const Fence = struct { id: usize = 0 };
/// Copies at once: a copy whose blit did not wait on the kernels' fence counts as a hazard.
pub const BlitEncoder = struct {
    recorder: *Recorder,
    pub fn waitForFence(b: BlitEncoder, _: usize) void {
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
    pub fn blit(cb: CommandBuffer) BlitEncoder {
        return .{ .recorder = cb.recorder };
    }
    pub fn commit(_: CommandBuffer) void {}
    pub fn wait(_: CommandBuffer) void {}
    pub fn failure(_: CommandBuffer) ?[]const u8 {
        return null;
    }
};
pub const Queue = struct {
    recorder: *Recorder,
    pub fn commandBuffer(q: Queue) CommandBuffer {
        return .{ .recorder = q.recorder };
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
