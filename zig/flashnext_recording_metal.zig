//! Host recording boundary. Tokens below are width sentinels, not Metal arithmetic results.
const std = @import("std");
pub const flashnext_recording = true;
pub var producer_pending: bool = false;
pub var producer_status: ?*const fn () void = null;
pub var command_commits: usize = 0;
pub var command_releases: usize = 0;
pub var event_signals: usize = 0;
pub const DispatchType = @import("src/metal/types.zig").DispatchType;
pub const ResourceOptions = @import("src/metal/types.zig").ResourceOptions;
pub const Size = @import("src/metal/types.zig").Size;
pub var allocator: std.mem.Allocator = undefined;
pub var wrong: usize = 0;
pub var calls: [4]usize = @splat(0);
pub var expected: [4]usize = .{ 4, 64, 4, 64 };
pub var scale_calls: usize = 0;
pub var first_blit: ?struct { offset: usize, bytes: usize } = null;
pub var blits: usize = 0;
pub const Copy = struct { id: ?*anyopaque, off: usize };
pub var sources: [512]Copy = @splat(.{ .id = null, .off = 0 }); // every copy's source buffer and offset, in order
pub var source_count: usize = 0;
pub var destinations: [512]Copy = @splat(.{ .id = null, .off = 0 });
pub var copy_bytes: [512]usize = @splat(0);
pub var draws: usize = 0;
pub var rotary_calls: usize = 0;
pub var fsr_fence_updates: usize = 0;
pub var fsr_fence_waits: usize = 0;
pub var ane_pipelines: usize = 0;
pub var ane_dispatches: usize = 0;
pub var qmm6_dispatches: usize = 0;
pub var qmm6_out_offsets: [8]usize = @splat(0);
pub var pf_act_dispatches: usize = 0;
pub const Buffer = struct {
    id: *anyopaque,
    data: []align(256) u8,
    pub fn contents(b: Buffer) [*]u8 {
        return b.data.ptr;
    }
    pub fn length(b: Buffer) usize {
        return b.data.len;
    }
    pub fn slice(b: Buffer, comptime T: type, n: usize) []T {
        return @as([*]T, @ptrCast(@alignCast(b.data.ptr)))[0..n];
    }
    pub fn deinit(_: Buffer) void {}
    pub fn didModifyAll(_: Buffer) void {}
};
pub const Device = struct {
    id: usize = 0,
    tensor_units: bool = true,
    pub fn allocated(_: Device) u64 {
        return 0;
    }
    pub fn buffer(_: Device, n: usize, _: usize) !Buffer {
        const data = try allocator.alignedAlloc(u8, .fromByteUnits(256), n);
        @memset(data, 0);
        return .{ .id = data.ptr, .data = data };
    }
    pub fn queue(_: Device) !Queue {
        return .{};
    }
    pub fn sharedEvent(_: Device) !SharedEvent {
        return .{};
    }
    pub fn event(_: Device) !Event {
        return .{};
    }
    pub fn tensorUnits(d: Device) bool {
        return d.tensor_units;
    }
    pub fn generation(_: Device) u32 {
        return 14;
    }
    pub fn name(_: Device) [*:0]const u8 {
        return ""; // no chip the cutover table lists
    }
};
pub const CompileOptions = struct {
    pub fn mlx() @This() {
        return .{};
    }
};
pub const Library = struct {
    id: usize = 0,
    text: []const u8,
    pub fn fromSource(_: Device, text: []const u8, _: CompileOptions) !Library {
        return .{ .text = text };
    }
    pub fn fromSourceWithLog(d: Device, source: []const u8, options: CompileOptions, _: []u8, len: *usize) !Library {
        len.* = 0;
        return fromSource(d, source, options);
    }
    pub fn deinit(_: Library) void {}
};
pub const Pipeline = struct {
    id: usize = 0,
    name: []const u8 = "noop",
    text: []const u8 = "",
    pub fn init(_: Device, lib: Library, name: []const u8, _: bool) !Pipeline {
        if (std.mem.eql(u8, name, "fnext_ane_pack") or std.mem.eql(u8, name, "fnext_ane_merge")) ane_pipelines += 1;
        return .{ .name = name, .text = lib.text };
    }
    pub fn initWithLog(d: Device, lib: Library, name: []const u8, indirect: bool, _: []u8, len: *usize) !Pipeline {
        len.* = 0;
        return init(d, lib, name, indirect);
    }
    pub fn maxThreads(_: Pipeline) usize {
        return 1024;
    }
    pub fn simdWidth(_: Pipeline) usize {
        return 32;
    }
    pub fn deinit(_: Pipeline) void {}
};
pub const Bound = struct { b: Buffer, off: usize };
var pipe: Pipeline = .{};
var bound: [32]Bound = undefined;
var consts: [2]u32 = .{ 0, 0 }; // the last two-word setBytes
pub var words: [32]u32 = @splat(0); // the last one-word setBytes at each index
/// fz_penalize_rows' last dispatch: logits, rows, tokens and amounts as bound, its constants and its grid width.
pub var penalized: ?struct { bound: [4]Bound, c: [2]u32, n: usize } = null;
/// Sees every launch: its kernel's name, the buffers bound so far and its grid's width.
pub var launched: ?*const fn (name: []const u8, b: []const Bound, wide: usize) void = null;
pub const ComputeEncoder = struct {
    id: usize = 0,
    pub fn setPipeline(_: ComputeEncoder, p: Pipeline) void {
        pipe = p;
    }
    pub fn setBuffer(_: ComputeEncoder, b: Buffer, off: usize, at: usize) void {
        bound[at] = .{ .b = b, .off = off };
    }
    pub fn setValue(_: ComputeEncoder, _: anytype, _: usize) void {}
    pub fn setBytes(_: ComputeEncoder, bytes: []const u8, at: usize) void {
        if (bytes.len == 8) @memcpy(std.mem.asBytes(&consts), bytes);
        if (bytes.len == 4) @memcpy(std.mem.asBytes(&words[at]), bytes);
    }
    fn value(text: []const u8, name: []const u8) usize {
        const at = (std.mem.indexOf(u8, text, name) orelse unreachable) + name.len;
        const stop = at + (std.mem.indexOfScalar(u8, text[at..], ';') orelse unreachable);
        return std.fmt.parseInt(usize, text[at..stop], 10) catch unreachable;
    }
    fn check(kind: usize, names: []const []const u8, wanted: []const usize) void {
        calls[kind] += 1;
        for (names, wanted) |name, want| if (value(pipe.text, name) != want) {
            wrong += 1;
        };
    }
    pub fn dispatchThreads(_: ComputeEncoder, grid: Size, _: Size) void {
        if (launched) |look| look(pipe.name, &bound, grid.width);
        if (std.mem.eql(u8, pipe.name, "fz_penalize_rows")) {
            penalized = .{ .bound = bound[0..4].*, .c = consts, .n = grid.width };
            return;
        }
        if (std.mem.eql(u8, pipe.name, "tf_rotary_prepare")) {
            rotary_calls += 1;
            return;
        }
        if (std.mem.eql(u8, pipe.name, "fnext_ane_pack") or std.mem.eql(u8, pipe.name, "fnext_ane_merge")) {
            ane_dispatches += 1;
            return;
        }
        if (std.mem.eql(u8, pipe.name, "tf_qmm6_t_nax") or std.mem.eql(u8, pipe.name, "tf_qmm6_t_nax_128")) {
            if (qmm6_dispatches < qmm6_out_offsets.len) qmm6_out_offsets[qmm6_dispatches] = bound[5].off;
            qmm6_dispatches += 1;
            return;
        }
        if (std.mem.eql(u8, pipe.name, "pf_act")) {
            pf_act_dispatches += 1;
            return;
        }
        if (std.mem.eql(u8, pipe.name, "fz_xgu") or std.mem.eql(u8, pipe.name, "fz_xdown")) {
            calls[if (std.mem.eql(u8, pipe.name, "fz_xgu")) @as(usize, 2) else 3] += 1;
            for (expected, [_]usize{ 6, 32, 6, 32 }) |want, actual| if (want != actual) {
                wrong += 1;
            };
            return;
        }
        if (std.mem.eql(u8, pipe.name, "draw")) {
            draws += 1;
            return;
        }
        if (std.mem.indexOf(u8, pipe.name, "qa_embed_rows_") != null) check(0, &.{ "constexpr int BITS = ", "constexpr int GS = " }, expected[0..2]) else if (std.mem.indexOf(u8, pipe.name, "qa_ple_lookup_") != null) check(1, &.{ "constexpr int BITS = ", "constexpr int GS = " }, expected[0..2]) else if (std.mem.indexOf(u8, pipe.name, "qa_expert_gateup_") != null) check(2, &.{ "constexpr int WB = ", "constexpr int WG = ", "constexpr int SWB = ", "constexpr int SWG = " }, &expected) else if (std.mem.indexOf(u8, pipe.name, "qa_expert_down_y_") != null) check(3, &.{ "constexpr int WB = ", "constexpr int WG = ", "constexpr int SWB = ", "constexpr int SWG = " }, &expected) else if (std.mem.eql(u8, pipe.name, "scale")) {
            scale_calls += 1;
        } else if (std.mem.eql(u8, pipe.name, "argmax")) {
            const b = bound[1];
            const out = @as([*]u32, @ptrCast(@alignCast(b.b.contents() + b.off)));
            for (0..grid.width / 1024) |i| out[i] = if (wrong == 0) 7 else 9;
        } else if (std.mem.eql(u8, pipe.name, "fz_argmax_join")) { // the two-launch argmax: one group a row (dispatchGroups)
            const b = bound[1];
            const out = @as([*]u32, @ptrCast(@alignCast(b.b.contents() + b.off)));
            for (0..grid.width) |i| out[i] = if (wrong == 0) 7 else 9;
        }
    }
    pub fn dispatchGroups(e: ComputeEncoder, grid: Size, threads: Size) void {
        e.dispatchThreads(grid, threads);
    }
    pub fn dispatchIndirect(_: ComputeEncoder, _: Buffer, _: usize, _: Size) void {}
    pub fn barrier(_: ComputeEncoder) void {}
    pub fn updateFence(_: ComputeEncoder, _: objc.Id) void {
        fsr_fence_updates += 1;
    }
    pub fn waitForFence(_: ComputeEncoder, _: objc.Id) void {
        fsr_fence_waits += 1;
    }
    pub fn commandBuffer(_: ComputeEncoder) CommandBuffer {
        return .{};
    }
    pub fn dispatchType(_: ComputeEncoder) DispatchType {
        return .serial;
    }
    pub fn end(_: ComputeEncoder) void {}
};
pub const Queue = struct {
    pub fn deinit(_: @This()) void {}
    pub fn commandBuffer(_: Queue) CommandBuffer {
        return .{};
    }
};
pub const CommandBuffer = struct {
    pub fn retain(c: @This()) @This() {
        return c;
    }
    pub fn release(_: @This()) void {
        command_releases += 1;
    }
    pub fn compute(_: CommandBuffer, _: DispatchType) ComputeEncoder {
        return .{};
    }
    pub fn blit(_: CommandBuffer) BlitEncoder {
        return .{};
    }
    pub fn commit(_: CommandBuffer) void {
        command_commits += 1;
    }
    pub fn wait(_: CommandBuffer) void {}
    pub fn waitFor(_: CommandBuffer, _: SharedEvent, _: u64) void {}
    pub fn status(_: CommandBuffer) @import("src/metal/types.zig").CommandBufferStatus {
        if (producer_status) |notify| notify();
        return if (producer_pending) .committed else .completed;
    }
    pub fn gpuTimes(_: CommandBuffer) ?[2]f64 {
        return .{ 0, 0 };
    }
    pub fn gpuSeconds(_: CommandBuffer) f64 {
        return 0;
    }
    pub fn gpuStart(_: CommandBuffer) f64 {
        return 0;
    }
    pub fn gpuEnd(_: CommandBuffer) f64 {
        return 0;
    }
    pub fn failure(_: CommandBuffer) ?[]const u8 {
        return null;
    }
    pub fn waitForEvent(_: CommandBuffer, _: Event, _: u64) void {}
    pub fn signalEvent(_: CommandBuffer, _: Event, _: u64) void {}
};
pub const BlitEncoder = struct {
    pub fn copy(_: BlitEncoder, a: Buffer, ao: usize, b: Buffer, bo: usize, n: usize) void {
        if (first_blit == null) first_blit = .{ .offset = ao, .bytes = n };
        blits += 1;
        if (source_count < sources.len) {
            sources[source_count] = .{ .id = a.id, .off = ao };
            destinations[source_count] = .{ .id = b.id, .off = bo };
            copy_bytes[source_count] = n;
            source_count += 1;
        }
    }
    pub fn end(_: BlitEncoder) void {}
};
/// Recorded calls run in order on the host, so a fence orders nothing here.
pub const counters = struct {
    pub const Fence = struct {
        pub fn init(_: Device) !Fence {
            return .{};
        }
        pub fn updateBlit(_: Fence, _: BlitEncoder) void {}
        pub fn waitCompute(_: Fence, _: ComputeEncoder) void {}
        pub fn deinit(_: Fence) void {}
    };
};
pub const ResidencySet = struct {
    pub const Follow = struct { ctx: *anyopaque, join: *const fn (*anyopaque, Buffer) void, leave: *const fn (*anyopaque, Buffer) void };
};
pub const SharedEvent = struct {
    id: usize = 0,
    pub fn set(_: SharedEvent, _: u64) void {
        event_signals += 1;
    }
    pub fn deinit(_: @This()) void {}
};
pub const Event = struct {
    id: usize = 0,
    pub fn deinit(_: @This()) void {}
};
pub const objc = struct {
    pub const Id = usize;
    pub fn msg(comptime T: type, _: Id, selector: []const u8, _: anytype) T {
        if (comptime T == ?Id) {
            std.debug.assert(std.mem.eql(u8, selector, "newFence"));
            return 1;
        } else if (comptime T == void) {
            if (std.mem.eql(u8, selector, "updateFence:")) fsr_fence_updates += 1 else if (std.mem.eql(u8, selector, "waitForFence:")) fsr_fence_waits += 1 else @panic("unexpected recording selector");
        } else @compileError("unexpected recording return type");
    }
    pub fn release(_: Id) void {}
    pub const Pool = struct {
        pub fn push() @This() {
            return .{};
        }
        pub fn pop(_: @This()) void {}
    };
};
pub const clock = struct {
    pub fn seconds() f64 {
        return 0;
    }
};

pub const MappedFile = struct {
    pub fn deinit(_: MappedFile) void {}
    bytes: [*]const u8,
    size: usize,
    pub fn open(_: []const u8) !MappedFile {
        return error.UnexpectedFile;
    }
};
pub const ane = struct {
    pub const Program = @import("src/metal/ane.zig").Program;
    pub const Request = @import("src/metal/ane.zig").Request;
    pub const Surface = struct { buffer: Buffer };
    pub const Blob = @import("src/metal/ane.zig").Blob;
    pub const gateUpSlice = @import("src/metal/ane.zig").gateUpSlice;
    /// The recording boundary never has a Neural Engine; the share stays absent.
    pub fn available() bool {
        return false;
    }
};
pub const ane_share = struct {
    pub const width = @import("src/metal/ane_share.zig").width;
    pub const Shape = @import("src/metal/ane_share.zig").Shape;
    pub const build_threads = @import("src/metal/ane_share.zig").build_threads;
    pub const handoff = @import("src/metal/ane_share.zig").handoff;
    pub const releaseAll = @import("src/metal/ane_share.zig").releaseAll;
    pub const Maker = *const fn (ctx: *anyopaque, thread: usize, layer: usize) anyerror!ane.Program;
    pub const Share = struct {
        columns: u32 = 0,
        slices: u32 = 0,
        inputs: []ane.Surface = &.{},
        outputs: []ane.Surface = &.{},
        pub fn bytes(s: Shape) u64 {
            return @import("src/metal/ane_share.zig").Share.bytes(s);
        }
        pub fn admissionBytes(s: Shape, slices: u32, extra: u64) !u64 {
            return @import("src/metal/ane_share.zig").Share.admissionBytes(s, slices, extra);
        }
        pub fn totalBytes(s: Shape, slices: u32, extra: u64, overhead: ?u64) !u64 {
            return @import("src/metal/ane_share.zig").Share.totalBytes(s, slices, extra, overhead);
        }
        pub fn cacheBytes(_: *const Share, _: ?u64) !u64 {
            return 0;
        }
        pub fn init(_: std.mem.Allocator, _: Device, _: Queue, _: *anyopaque, _: Maker, _: Shape, _: u32, _: u32, _: bool) !*Share {
            return error.AneUnavailable;
        }
        pub fn deinit(_: *Share) void {}
        pub fn capacity(s: *const Share) u32 {
            return s.slices * width;
        }
        pub fn next(_: *Share, _: usize, _: u32) [2]u64 {
            return .{ 1, 2 };
        }
        pub fn signal(_: *Share, _: anytype, _: u64, _: DispatchType) !void {
            event_signals += 1;
        }
        pub fn wait(_: *Share, _: anytype, _: u64, _: DispatchType) void {}
        pub fn drain(_: *Share) !void {}
    };
};
