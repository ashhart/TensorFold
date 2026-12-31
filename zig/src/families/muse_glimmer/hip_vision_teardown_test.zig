//! Host regression tests for Tower.deinit and Tower.encode quiescence under stream synchronization failures.
const std = @import("std");
const builtin = @import("builtin");
const hip = @import("hip");
const hv = @import("hip_vision.zig");
const VisionConfig = hv.VisionConfig;
const Tower = hv.Tower;

const Mock = struct {
    const State = struct {
        next_dev: usize = 1,
        dev_allocs: usize = 0,
        dev_frees: usize = 0,
        dev_live: [64]bool = @splat(false),
        htod_calls: usize = 0,
        fail_htod_at: usize = 0,
        sync_calls: usize = 0,
        fail_sync: bool = false,
        in_flight: usize = 0,
        blas_destroys: usize = 0,
        blas_gemms: usize = 0,
        kernel_launches: usize = 0,
        mod_unloads: usize = 0,
        freed_while_in_flight: bool = false,
        double_free: bool = false,
    };
    var s: State = .{};

    fn reset() void {
        s = .{};
    }

    fn devMalloc(out: *hip.abi.DevicePtr, _: usize) callconv(.c) hip.abi.Result {
        const id = s.next_dev;
        s.next_dev += 1;
        s.dev_allocs += 1;
        s.dev_live[id] = true;
        out.* = @ptrFromInt(id * 0x10000);
        return 0;
    }

    fn devFree(ptr: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
        if (s.in_flight > 0) s.freed_while_in_flight = true;
        const id = @intFromPtr(ptr) / 0x10000;
        if (id == 0 or id >= s.dev_live.len or !s.dev_live[id]) {
            s.double_free = true;
            return 1;
        }
        s.dev_live[id] = false;
        s.dev_frees += 1;
        return 0;
    }

    fn htod(_: hip.abi.DevicePtr, _: [*]const u8, _: usize, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
        s.htod_calls += 1;
        if (s.fail_htod_at != 0 and s.htod_calls == s.fail_htod_at) return 1;
        s.in_flight += 1;
        return 0;
    }

    fn sync(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
        s.sync_calls += 1;
        if (s.fail_sync) return 1;
        s.in_flight = 0;
        return 0;
    }

    fn modUnload(_: hip.abi.Module) callconv(.c) hip.abi.Result {
        if (s.in_flight > 0) s.freed_while_in_flight = true;
        s.mod_unloads += 1;
        return 0;
    }

    fn errName(_: hip.abi.Result) callconv(.c) ?[*:0]const u8 {
        return "mockError";
    }

    fn blasDestroy(_: ?*anyopaque) callconv(.c) c_int {
        if (s.in_flight > 0) s.freed_while_in_flight = true;
        s.blas_destroys += 1;
        return 0;
    }

    fn blasGemm(_: ?*anyopaque, _: c_int, _: c_int, _: c_int, _: c_int, _: c_int, _: ?*const anyopaque, _: ?*const anyopaque, _: c_int, _: c_int, _: ?*const anyopaque, _: c_int, _: c_int, _: ?*const anyopaque, _: ?*const anyopaque, _: c_int, _: c_int, _: ?*anyopaque, _: c_int, _: c_int, _: c_int, _: c_int, _: i32, _: u32) callconv(.c) c_int {
        s.blas_gemms += 1;
        s.in_flight += 1;
        return 0;
    }

    fn launchKernel(_: hip.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: hip.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) hip.abi.Result {
        s.kernel_launches += 1;
        s.in_flight += 1;
        return 0;
    }

    fn runtime() hip.Runtime {
        var r: hip.Runtime = undefined;
        r.api.hipMalloc = devMalloc;
        r.api.hipFree = devFree;
        r.api.hipMemcpyHtoDAsync = htod;
        r.api.hipStreamSynchronize = sync;
        r.api.hipModuleUnload = modUnload;
        r.api.hipModuleLaunchKernel = launchKernel;
        r.api.hipGetErrorName = errName;
        return r;
    }
};

fn mockBlas(s: hip.Stream) !hip.blas.Blas {
    const Lib = @FieldType(hip.blas.Blas, "lib");
    const lib_name = if (builtin.os.tag == .macos) "/usr/lib/libSystem.B.dylib" else "libc.so.6";
    var b: hip.blas.Blas = .{
        .lib = try Lib.open(lib_name),
        .api = undefined,
        .handle = @ptrFromInt(0x1234),
        .stream = s,
    };
    b.api.rocblas_destroy_handle = Mock.blasDestroy;
    b.api.rocblas_gemm_ex = Mock.blasGemm;
    return b;
}

fn mockKernels(r: *const hip.Runtime) hv.Kernels {
    const f: hip.Function = .{ .r = r, .handle = @ptrFromInt(0x1111) };
    return .{
        .mod = .{ .r = r, .handle = @ptrFromInt(0x5678) },
        .patch_proj_fn = f,
        .pos_add_fn = f,
        .norm_fn = f,
        .qkv_rope_fn = f,
        .residual_fn = f,
        .bias_gelu_fn = f,
        .gelu_fn = f,
        .merge_fn = f,
        .rms_fn = f,
        .mxfp8_fn = f,
        .nvfp4_fn = f,
        .attention_fn = f,
    };
}

fn mockEncodeTower(gpa: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream) !*Tower {
    const c: VisionConfig = .{};
    const t = try gpa.create(Tower);
    errdefer gpa.destroy(t);
    var w: hv.Weights = .{ .gpa = gpa, .storage = .bf16 };
    w.ad1 = .{ .kind = .bf16, .data = 0x1000_0000, .rows = c.projector_hidden_size, .cols = 4 * c.hidden_size };
    w.ad2 = .{ .kind = .bf16, .data = 0x2000_0000, .rows = c.projector_hidden_size, .cols = c.projector_hidden_size };
    w.proj = .{ .kind = .bf16, .data = 0x3000_0000, .rows = c.text_hidden_size, .cols = c.projector_hidden_size };
    const scratch = try hip.DeviceBuffer.alloc(r, hv.Scratch.of(&c, 4).bytes);
    t.* = .{
        .gpa = gpa,
        .r = r,
        .s = s,
        .c = c,
        .w = w,
        .k = mockKernels(r),
        .blas = try mockBlas(s),
        .scratch = scratch,
        .cap = scratch.len,
    };
    return t;
}

fn mockTower(gpa: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream) !*Tower {
    const t = try gpa.create(Tower);
    errdefer gpa.destroy(t);
    var w: hv.Weights = .{ .gpa = gpa, .storage = .@"packed" };
    errdefer w.deinit();
    try w.buffers.append(gpa, try hip.DeviceBuffer.alloc(r, 4096));
    try w.buffers.append(gpa, try hip.DeviceBuffer.alloc(r, 4096));
    w.layers = try gpa.alloc(hv.Layer, 1);
    var k: hv.Kernels = undefined;
    k.mod = .{ .r = r, .handle = @ptrFromInt(0x5678) };
    t.* = .{
        .gpa = gpa,
        .r = r,
        .s = s,
        .c = .{},
        .w = w,
        .k = k,
        .blas = try mockBlas(s),
        .staging = try hip.DeviceBuffer.alloc(r, 8192),
        .scratch = try hip.DeviceBuffer.alloc(r, 8192),
        .cap = 8192,
    };
    return t;
}

test "Tower.deinit preserves all resources on failed quiescence and frees once after sync recovers" {
    const a = std.testing.allocator;
    Mock.reset();
    var r = Mock.runtime();
    const s: hip.Stream = .{ .r = &r, .handle = null };
    const t = try mockTower(a, &r, s);

    // Simulate in-flight GPU work and a failing stream synchronize.
    Mock.s.in_flight = 1;
    Mock.s.fail_sync = true;
    t.deinit();
    try std.testing.expectEqual(@as(usize, 1), Mock.s.sync_calls);
    try std.testing.expectEqual(@as(usize, 0), Mock.s.dev_frees);
    try std.testing.expectEqual(@as(usize, 0), Mock.s.blas_destroys);
    try std.testing.expectEqual(@as(usize, 0), Mock.s.mod_unloads);
    try std.testing.expect(!Mock.s.freed_while_in_flight and !Mock.s.double_free);
    try std.testing.expect(t.scratch != null and t.staging != null and t.w.buffers.items.len == 2);

    // Once synchronization succeeds, retrying deinit drains and frees every resource once.
    Mock.s.fail_sync = false;
    t.deinit();
    try std.testing.expect(Mock.s.sync_calls >= 2);
    try std.testing.expectEqual(@as(usize, 4), Mock.s.dev_frees);
    try std.testing.expectEqual(@as(usize, 1), Mock.s.blas_destroys);
    try std.testing.expectEqual(@as(usize, 1), Mock.s.mod_unloads);
    try std.testing.expectEqual(@as(usize, 0), Mock.s.in_flight);
    try std.testing.expect(!Mock.s.freed_while_in_flight and !Mock.s.double_free);
}

const CountingAllocator = struct {
    child: std.mem.Allocator,
    allocs: usize = 0,
    frees: usize = 0,
    freed_while_in_flight: usize = 0,

    fn allocator(self: *CountingAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{
            .alloc = alloc,
            .resize = resize,
            .remap = remap,
            .free = free,
        } };
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        const p = self.child.rawAlloc(len, alignment, ret_addr) orelse return null;
        self.allocs += 1;
        return p;
    }

    fn resize(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        return self.child.rawResize(buf, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        return self.child.rawRemap(buf, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        if (Mock.s.in_flight > 0) self.freed_while_in_flight += 1;
        self.frees += 1;
        self.child.rawFree(buf, alignment, ret_addr);
    }
};

test "Tower.encode tracks retained uploads on sync failure, poisons repeat calls, and reclaims on quiescence" {
    const a = std.testing.allocator;
    const c: VisionConfig = .{};
    const px = try a.alloc(f32, 4 * c.patchInputDim());
    defer a.free(px);
    @memset(px, 0);

    const Mode = enum { htod_err_sync_ok, htod_err_sync_fail, final_sync_fail };
    for ([_]Mode{ .htod_err_sync_ok, .htod_err_sync_fail, .final_sync_fail }) |mode| {
        Mock.reset();
        var counter: CountingAllocator = .{ .child = a };
        var r = Mock.runtime();
        const s: hip.Stream = .{ .r = &r, .handle = null };
        const t = try mockEncodeTower(counter.allocator(), &r, s);
        Mock.s.fail_htod_at = if (mode == .final_sync_fail) 0 else 2;
        Mock.s.fail_sync = mode != .htod_err_sync_ok;

        try std.testing.expectError(error.HipFailed, t.encode(px, 2, 2, 0x4000_0000));
        try std.testing.expectEqual(@as(usize, 0), counter.freed_while_in_flight);
        try std.testing.expectEqual(@as(usize, 1), Mock.s.sync_calls);

        if (mode == .htod_err_sync_ok) {
            try std.testing.expectEqual(@as(usize, 2), Mock.s.htod_calls);
            try std.testing.expectEqual(@as(usize, 0), Mock.s.in_flight);
            try std.testing.expect(!t.sync_faulted);
            try std.testing.expect(t.retained_upload == null);
            t.deinit();
            try std.testing.expectEqual(counter.allocs, counter.frees);
            continue;
        }

        if (mode == .final_sync_fail) {
            try std.testing.expectEqual(@as(usize, 7), Mock.s.htod_calls);
            try std.testing.expect(Mock.s.kernel_launches > 0 and Mock.s.blas_gemms == 3);
        } else {
            try std.testing.expectEqual(@as(usize, 2), Mock.s.htod_calls);
        }
        try std.testing.expect(Mock.s.in_flight > 0);
        try std.testing.expect(t.sync_faulted);
        try std.testing.expect(t.retained_upload != null);

        // Repeat encode calls must fail fast with VisionStreamFaulted and zero new allocations or uploads.
        const allocs_after_fault = counter.allocs;
        const frees_after_fault = counter.frees;
        const htod_after_fault = Mock.s.htod_calls;
        const sync_after_fault = Mock.s.sync_calls;
        for (0..3) |_| {
            try std.testing.expectError(error.VisionStreamFaulted, t.encode(px, 2, 2, 0x4000_0000));
        }
        try std.testing.expectEqual(allocs_after_fault, counter.allocs);
        try std.testing.expectEqual(frees_after_fault, counter.frees);
        try std.testing.expectEqual(htod_after_fault, Mock.s.htod_calls);
        try std.testing.expectEqual(sync_after_fault, Mock.s.sync_calls);

        // Failed drain and failed deinit must keep retained upload alive while GPU work is still in flight.
        try std.testing.expect(!t.drainRetainedUploads());
        try std.testing.expect(t.retained_upload != null);
        t.deinit();
        try std.testing.expect(t.retained_upload != null);
        try std.testing.expectEqual(@as(usize, 0), counter.freed_while_in_flight);
        try std.testing.expectEqual(@as(usize, 0), Mock.s.dev_frees);

        // Once stream synchronization recovers, drain reclaims upload buffers and deinit frees every allocation.
        Mock.s.fail_sync = false;
        try std.testing.expect(t.drainRetainedUploads());
        try std.testing.expectEqual(@as(usize, 0), Mock.s.in_flight);
        try std.testing.expect(t.retained_upload == null);
        try std.testing.expect(t.sync_faulted);
        try std.testing.expectError(error.VisionStreamFaulted, t.encode(px, 2, 2, 0x4000_0000));
        try std.testing.expectEqual(allocs_after_fault, counter.allocs);

        t.deinit();
        try std.testing.expectEqual(@as(usize, 0), counter.freed_while_in_flight);
        try std.testing.expectEqual(counter.allocs, counter.frees);
        try std.testing.expect(!Mock.s.freed_while_in_flight and !Mock.s.double_free);
    }
}

test "Tower.encode poisons tower on scratch-resize sync failure without leaking host plan" {
    const a = std.testing.allocator;
    const c: VisionConfig = .{};
    const px = try a.alloc(f32, 4 * c.patchInputDim());
    defer a.free(px);
    @memset(px, 0);

    Mock.reset();
    var counter: CountingAllocator = .{ .child = a };
    var r = Mock.runtime();
    const s: hip.Stream = .{ .r = &r, .handle = null };
    const t = try mockEncodeTower(counter.allocator(), &r, s);
    // Shrink cap to force ensure() to synchronize before reallocating scratch.
    t.cap = 0;
    Mock.s.fail_sync = true;
    try std.testing.expectError(error.HipFailed, t.encode(px, 2, 2, 0x4000_0000));
    try std.testing.expect(t.sync_faulted);
    try std.testing.expect(t.retained_upload == null);
    try std.testing.expectEqual(@as(usize, 0), Mock.s.htod_calls);

    const allocs_after = counter.allocs;
    try std.testing.expectError(error.VisionStreamFaulted, t.encode(px, 2, 2, 0x4000_0000));
    try std.testing.expectEqual(allocs_after, counter.allocs);

    Mock.s.fail_sync = false;
    t.deinit();
    try std.testing.expectEqual(counter.allocs, counter.frees);
}
