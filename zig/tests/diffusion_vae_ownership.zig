//! Fault-injection regressions for Ideogram 4.6 and Qwen-Image-2.1 VAE convolution weight ownership.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ideogram46 = @import("ideogram46");
const qwen_image = @import("qwen_image");

const FakeVaeDriver = struct {
    var next_ptr: u64 = 0x1000;
    var allocs: usize = 0;
    var frees: usize = 0;
    var copies: usize = 0;
    var live: usize = 0;
    var double_frees: usize = 0;
    var fail_alloc_at: ?usize = null;
    var fail_copy_at: ?usize = null;
    var active: [32]u64 = @splat(0);
    var active_len: usize = 0;

    fn reset(alloc_fail: ?usize, copy_fail: ?usize) cuda.Driver {
        next_ptr = 0x1000;
        allocs = 0;
        frees = 0;
        copies = 0;
        live = 0;
        double_frees = 0;
        fail_alloc_at = alloc_fail;
        fail_copy_at = copy_fail;
        active_len = 0;
        var api: cuda.abi.Api = undefined;
        api.cuMemAlloc_v2 = memAlloc;
        api.cuMemFree_v2 = memFree;
        api.cuMemcpyHtoD_v2 = memcpyHtoD;
        api.cuStreamSynchronize = streamSync;
        api.cuCtxSynchronize = ctxSync;
        api.cuGetErrorName = errName;
        api.cuGetErrorString = errString;
        return .{ .lib = undefined, .api = api };
    }

    fn memAlloc(out: *cuda.abi.DevicePtr, len: usize) callconv(.c) cuda.abi.Result {
        _ = len;
        allocs += 1;
        if (fail_alloc_at) |at| if (allocs == at) return cuda.abi.error_not_ready;
        const p = next_ptr;
        next_ptr += 0x100;
        active[active_len] = p;
        active_len += 1;
        live += 1;
        out.* = p;
        return cuda.abi.success;
    }

    fn memFree(ptr: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        frees += 1;
        for (active[0..active_len]) |*slot| {
            if (slot.* == ptr) {
                slot.* = 0;
                live -= 1;
                return cuda.abi.success;
            }
        }
        double_frees += 1;
        return cuda.abi.success;
    }

    fn memcpyHtoD(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize) callconv(.c) cuda.abi.Result {
        copies += 1;
        if (fail_copy_at) |at| if (copies == at) return cuda.abi.error_not_ready;
        return cuda.abi.success;
    }

    fn streamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }

    fn ctxSync() callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }

    fn errName(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "CUDA_ERROR_INJECTED";
        return cuda.abi.success;
    }

    fn errString(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "injected fault";
        return cuda.abi.success;
    }
};

fn buildConvSafetensors(gpa: std.mem.Allocator) ![]u8 {
    const hdr =
        \\{"w":{"dtype":"BF16","shape":[1,1,3,3],"data_offsets":[0,18]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[18,20]}}
    ;
    const total = 8 + hdr.len + 20;
    const buf = try gpa.alloc(u8, total);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8 .. 8 + hdr.len], hdr);
    @memset(buf[8 + hdr.len ..], 0);
    return buf;
}

fn openConvCheckpoint(gpa: std.mem.Allocator, tmp: *std.testing.TmpDir) !core.Checkpoint {
    const img = try buildConvSafetensors(gpa);
    defer gpa.free(img);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "vae.safetensors", .data = img });
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", gpa);
    defer gpa.free(dir);
    var ck: core.Checkpoint = .{ .gpa = gpa, .io = std.testing.io };
    errdefer ck.close();
    try ck.add(dir, "vae.safetensors");
    return ck;
}

fn checkBiasFailure(comptime VaeT: type, fail_alloc_at: ?usize, fail_copy_at: ?usize, expected_err: anyerror) !void {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var ck = try openConvCheckpoint(gpa, &tmp);
    defer ck.close();

    const drv = FakeVaeDriver.reset(fail_alloc_at, fail_copy_at);
    var v: VaeT = undefined;
    v.gpa = gpa;
    v.d = &drv;
    v.ck = ck;
    v.buffers = .empty;
    v.bytes = 0;
    defer {
        for (v.buffers.items) |*b| b.free();
        v.buffers.deinit(gpa);
        ck = v.ck;
    }

    try std.testing.expectError(expected_err, v.takeConv3x3("w", "b", 1, 1));
    try std.testing.expectEqual(@as(usize, 1), v.buffers.items.len);
    for (v.buffers.items) |*b| b.free();
    v.buffers.clearRetainingCapacity();

    const expected_frees: usize = if (fail_copy_at != null) 2 else 1;
    try std.testing.expectEqual(expected_frees, FakeVaeDriver.frees);
    try std.testing.expectEqual(@as(usize, 0), FakeVaeDriver.live);
    try std.testing.expectEqual(@as(usize, 0), FakeVaeDriver.double_frees);
}

fn checkAppendOom(comptime VaeT: type) !void {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var ck = try openConvCheckpoint(gpa, &tmp);
    defer ck.close();

    const drv = FakeVaeDriver.reset(null, null);
    var fail_alloc = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 1 });
    var v: VaeT = undefined;
    v.gpa = fail_alloc.allocator();
    v.d = &drv;
    v.ck = ck;
    v.buffers = .empty;
    v.bytes = 0;
    defer {
        for (v.buffers.items) |*b| b.free();
        v.buffers.deinit(v.gpa);
        ck = v.ck;
    }

    try std.testing.expectError(error.OutOfMemory, v.takeConv3x3("w", "b", 1, 1));
    try std.testing.expectEqual(@as(usize, 0), v.buffers.items.len);
    try std.testing.expectEqual(@as(usize, 1), FakeVaeDriver.frees);
    try std.testing.expectEqual(@as(usize, 0), FakeVaeDriver.live);
    try std.testing.expectEqual(@as(usize, 0), FakeVaeDriver.double_frees);
}

test "diffusion vae: Ideogram takeConv3x3 bias alloc/upload and append faults free each weight once" {
    try checkBiasFailure(ideogram46.Vae, 2, null, error.NotReady);
    try checkBiasFailure(ideogram46.Vae, null, 2, error.NotReady);
    try checkAppendOom(ideogram46.Vae);
}

test "diffusion vae: Qwen-Image takeConv3x3 bias alloc/upload and append faults free each weight once" {
    try checkBiasFailure(qwen_image.Vae, 2, null, error.NotReady);
    try checkBiasFailure(qwen_image.Vae, null, 2, error.NotReady);
    try checkAppendOom(qwen_image.Vae);
}
