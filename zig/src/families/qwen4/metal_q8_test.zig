//! Host unit tests for Qwen4 Metal Q8 cache: pipeline cleanup, maxThreads, OOM safety, and shape-keyed cache.
const std = @import("std");
const wo = @import("core").weight_only;
const metal_q8 = @import("metal_q8.zig");

test "Qwen4 Q8 cache: partial pipeline failure frees pipes, OOM avoids GPU UAF, key tracks shape" {
    const Mock = struct {
        pub const State = struct {
            live_pipes: usize = 0,
            live_bufs: usize = 0,
            dispatches: usize = 0,
            fail_pipe_at: ?usize = null,
            low_threads_at: ?usize = null,
            pipe_calls: usize = 0,
        };
        pub const ResourceOptions = struct {
            pub const private: u32 = 0;
        };
        pub const CompileOptions = struct {
            pub fn mlx() @This() {
                return .{};
            }
        };
        pub const Size = struct {
            width: usize,
            height: usize,
            depth: usize,
            pub fn of(w: usize, h: usize, d: usize) @This() {
                return .{ .width = w, .height = h, .depth = d };
            }
        };
        pub const Device = struct {
            st: *State,
            pub fn buffer(d: @This(), _: usize, _: u32) !Buffer {
                d.st.live_bufs += 1;
                return .{ .st = d.st, .addr = 0x1000 + d.st.live_bufs * 64 };
            }
        };
        pub const Buffer = struct {
            st: *State,
            addr: u64,
            pub fn gpuAddress(b: @This()) u64 {
                return b.addr;
            }
            pub fn deinit(b: @This()) void {
                b.st.live_bufs -= 1;
            }
        };
        pub const Library = struct {
            pub fn fromSourceNoLog(_: Device, _: []const u8, _: CompileOptions) !@This() {
                return .{};
            }
            pub fn deinit(_: @This()) void {}
        };
        pub const Pipeline = struct {
            st: *State,
            max_t: usize,
            pub fn initOptional(d: Device, _: Library, _: []const u8, _: bool) !@This() {
                const idx = d.st.pipe_calls;
                d.st.pipe_calls += 1;
                if (d.st.fail_pipe_at) |at| if (idx == at) return error.NoPipe;
                d.st.live_pipes += 1;
                const mt: usize = if (d.st.low_threads_at != null and idx == d.st.low_threads_at.?) 64 else 128;
                return .{ .st = d.st, .max_t = mt };
            }
            pub fn simdWidth(_: @This()) usize {
                return 32;
            }
            pub fn maxThreads(p: @This()) usize {
                return p.max_t;
            }
            pub fn deinit(p: @This()) void {
                p.st.live_pipes -= 1;
            }
        };
        pub const ComputeEncoder = struct {
            st: *State,
            pub fn setPipeline(_: @This(), _: Pipeline) void {}
            pub fn setBuffer(_: @This(), _: Buffer, _: usize, _: usize) void {}
            pub fn setBytes(_: @This(), _: []const u8, _: usize) void {}
            pub fn dispatchGroups(e: @This(), _: Size, _: Size) void {
                e.st.dispatches += 1;
            }
            pub fn barrier(_: @This()) void {}
        };
    };
    const C = metal_q8.Cache(Mock);
    // 1. Pipeline creation failure at index 10 must free all 10 prior pipelines.
    {
        var st: Mock.State = .{ .fail_pipe_at = 10 };
        try std.testing.expect(C.load(std.testing.allocator, .{ .st = &st }) == null);
        try std.testing.expectEqual(@as(usize, 11), st.pipe_calls);
        try std.testing.expectEqual(@as(usize, 0), st.live_pipes);
    }
    // 2. maxThreads() == 64 on a 128-thread kernel (gemv_r1, idx 1) must fail and free both prior pipelines.
    {
        var st: Mock.State = .{ .low_threads_at = 1 };
        try std.testing.expect(C.load(std.testing.allocator, .{ .st = &st }) == null);
        try std.testing.expectEqual(@as(usize, 2), st.pipe_calls);
        try std.testing.expectEqual(@as(usize, 0), st.live_pipes);
    }
    // 3. OOM before quant dispatch allocates zero GPU buffers and encodes zero dispatches.
    {
        var st: Mock.State = .{};
        var cache = C.load(std.testing.failing_allocator, .{ .st = &st }).?;
        defer cache.deinit();
        try std.testing.expectEqual(@as(usize, 41), st.live_pipes);
        const enc: Mock.ComputeEncoder = .{ .st = &st };
        const w: Mock.Buffer = .{ .st = &st, .addr = 0x5000 };
        const x: Mock.Buffer = .{ .st = &st, .addr = 0x6000 };
        const y: Mock.Buffer = .{ .st = &st, .addr = 0x7000 };
        const p: wo.Params = .{ .rows = 1, .n = 512, .k = 512, .format = .bf16, .group = 64, .scale_kind = .bf16 };
        try std.testing.expect(!cache.tryEncodeAct(enc, p, x, 0, w, y, 0, 512, 0, 0, 1, true));
        try std.testing.expectEqual(@as(usize, 0), st.live_bufs);
        try std.testing.expectEqual(@as(usize, 0), st.dispatches);
    }
    // 4. CacheKey distinguishes different (n, k) sharing one gpuAddress().
    {
        var st: Mock.State = .{};
        var cache = C.load(std.testing.allocator, .{ .st = &st }).?;
        defer cache.deinit();
        const enc: Mock.ComputeEncoder = .{ .st = &st };
        const w: Mock.Buffer = .{ .st = &st, .addr = 0x9000 };
        const x: Mock.Buffer = .{ .st = &st, .addr = 0xa000 };
        const y: Mock.Buffer = .{ .st = &st, .addr = 0xb000 };
        const p1: wo.Params = .{ .rows = 1, .n = 512, .k = 512, .format = .bf16, .group = 64, .scale_kind = .bf16 };
        const p2: wo.Params = .{ .rows = 1, .n = 512, .k = 1024, .format = .bf16, .group = 64, .scale_kind = .bf16 };
        try std.testing.expect(cache.tryEncodeAct(enc, p1, x, 0, w, y, 0, 512, 0, 0, 1, true));
        try std.testing.expect(cache.tryEncodeAct(enc, p2, x, 0, w, y, 0, 512, 0, 0, 1, true));
        try std.testing.expectEqual(@as(usize, 2), cache.map.count());
        try std.testing.expectEqual(@as(usize, 4), st.live_bufs);
    }
}
