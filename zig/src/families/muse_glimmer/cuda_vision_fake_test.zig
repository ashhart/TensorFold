//! Host fake CUDA driver executing Muse-Glimmer `tf_mg_vis_*` kernels on host buffers for E2E tests.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const vk = @import("cuda_vision_kernels.zig");
const vref = @import("cuda_vision_ref.zig");
const lt_mod = @import("cuda_fake_lt_test.zig");

const Dtype = cfg_mod.Dtype;

const VisFnId = enum(usize) {
    patch_embed = 101,
    layer_norm = 102,
    rms_norm_weightless = 103,
    add_bias = 104,
    bias_gelu = 105,
    gelu = 106,
    bias_res_add = 107,
    permute = 108,
    rope2d = 109,
    attn = 110,
    video_pool = 111,
    pixel_shuffle = 112,
    embed_override_f32 = 113,
};

pub const FakeVisGpu = struct {
    gpa: std.mem.Allocator,
    drv: cuda.Driver,
    cublas: *lt_mod.FakeCublas,
    allocs: std.AutoHashMapUnmanaged(u64, []align(16) u8) = .empty,
    launches: usize = 0,

    var active: ?*FakeVisGpu = null;

    pub fn init(gpa: std.mem.Allocator) !*FakeVisGpu {
        const cublas = try lt_mod.FakeCublas.init(gpa);
        errdefer cublas.deinit();
        const g = try gpa.create(FakeVisGpu);
        g.* = .{ .gpa = gpa, .drv = undefined, .cublas = cublas };
        g.drv.func_name = null;
        g.drv.api.cuMemAlloc_v2 = cuMemAlloc;
        g.drv.api.cuMemFree_v2 = cuMemFree;
        g.drv.api.cuMemcpyHtoD_v2 = cuMemcpyHtoD;
        g.drv.api.cuMemcpyHtoDAsync_v2 = cuMemcpyHtoDAsync;
        g.drv.api.cuMemcpyDtoH_v2 = cuMemcpyDtoH;
        g.drv.api.cuMemcpyDtoHAsync_v2 = cuMemcpyDtoHAsync;
        g.drv.api.cuStreamCreate = cuStreamCreate;
        g.drv.api.cuStreamDestroy_v2 = cuStreamDestroy;
        g.drv.api.cuStreamSynchronize = cuStreamSync;
        g.drv.api.cuModuleLoadData = cuModuleLoadData;
        g.drv.api.cuModuleUnload = cuModuleUnload;
        g.drv.api.cuModuleGetFunction = cuModuleGetFunction;
        g.drv.api.cuLaunchKernel = cuLaunchKernel;
        g.drv.api.cuGetErrorName = cuGetErrorName;
        g.drv.api.cuGetErrorString = cuGetErrorString;
        g.drv.api.cuCtxGetDevice = cuCtxGetDevice;
        g.drv.api.cuDeviceGetAttribute = cuDeviceGetAttribute;
        active = g;
        return g;
    }

    pub fn deinit(g: *FakeVisGpu) void {
        cuda.download_stage.closeDriver(&g.drv);
        var it = g.allocs.valueIterator();
        while (it.next()) |sl| g.gpa.free(sl.*);
        g.allocs.deinit(g.gpa);
        g.cublas.deinit();
        if (active == g) active = null;
        g.gpa.destroy(g);
    }

    fn argVal(comptime T: type, p: [*]?*anyopaque, idx: usize) T {
        return @as(*const T, @ptrCast(@alignCast(p[idx].?))).*;
    }
    fn ptrAs(comptime T: type, addr: u64) [*]T {
        return @ptrFromInt(@as(usize, @intCast(addr)));
    }
    fn constPtrAs(comptime T: type, addr: u64) [*]const T {
        return @ptrFromInt(@as(usize, @intCast(addr)));
    }

    fn cuMemAlloc(p: *cuda.abi.DevicePtr, bytes: usize) callconv(.c) cuda.abi.Result {
        const g = active.?;
        const sl = g.gpa.alignedAlloc(u8, .@"16", @max(bytes, 16)) catch return 2;
        @memset(sl, 0);
        const addr: u64 = @intFromPtr(sl.ptr);
        g.allocs.put(g.gpa, addr, sl) catch {
            g.gpa.free(sl);
            return 2;
        };
        p.* = addr;
        return 0;
    }
    fn cuMemFree(ptr: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        const g = active.?;
        if (g.allocs.fetchRemove(ptr)) |kv| g.gpa.free(kv.value);
        return 0;
    }
    fn cuMemcpyHtoD(dst: cuda.abi.DevicePtr, src: ?*const anyopaque, n: usize) callconv(.c) cuda.abi.Result {
        if (n > 0) @memcpy(ptrAs(u8, dst)[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }
    fn cuMemcpyHtoDAsync(dst: cuda.abi.DevicePtr, src: ?*const anyopaque, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuMemcpyHtoD(dst, src, n);
    }
    fn cuMemcpyDtoH(dst: ?*anyopaque, src: cuda.abi.DevicePtr, n: usize) callconv(.c) cuda.abi.Result {
        if (n > 0) @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], constPtrAs(u8, src)[0..n]);
        return 0;
    }
    fn cuMemcpyDtoHAsync(dst: ?*anyopaque, src: cuda.abi.DevicePtr, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuMemcpyDtoH(dst, src, n);
    }
    fn cuStreamCreate(s: *cuda.abi.Stream, _: c_uint) callconv(.c) cuda.abi.Result {
        s.* = @ptrFromInt(0x100);
        return 0;
    }
    fn cuStreamDestroy(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn cuStreamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn cuModuleLoadData(m: *cuda.abi.Module, _: ?*const anyopaque) callconv(.c) cuda.abi.Result {
        m.* = @ptrFromInt(0x200);
        return 0;
    }
    fn cuModuleUnload(_: cuda.abi.Module) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn cuGetErrorName(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "CUDA_ERROR";
        return 0;
    }
    fn cuGetErrorString(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "fake cuda error";
        return 0;
    }
    fn cuCtxGetDevice(dev: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
        dev.* = 0;
        return 0;
    }
    fn cuDeviceGetAttribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return 0;
    }

    fn cuModuleGetFunction(f: *cuda.abi.Function, _: cuda.abi.Module, name: [*:0]const u8) callconv(.c) cuda.abi.Result {
        const s = std.mem.span(name);
        const id: VisFnId = if (std.mem.eql(u8, s, "tf_mg_vis_patch_embed")) .patch_embed else if (std.mem.eql(u8, s, "tf_mg_vis_layer_norm")) .layer_norm else if (std.mem.eql(u8, s, "tf_mg_vis_rms_norm_weightless")) .rms_norm_weightless else if (std.mem.eql(u8, s, "tf_mg_vis_add_bias")) .add_bias else if (std.mem.eql(u8, s, "tf_mg_vis_bias_gelu")) .bias_gelu else if (std.mem.eql(u8, s, "tf_mg_vis_gelu")) .gelu else if (std.mem.eql(u8, s, "tf_mg_vis_bias_res_add")) .bias_res_add else if (std.mem.eql(u8, s, "tf_mg_vis_permute")) .permute else if (std.mem.eql(u8, s, "tf_mg_vis_rope2d")) .rope2d else if (std.mem.eql(u8, s, "tf_mg_vis_attn")) .attn else if (std.mem.eql(u8, s, "tf_mg_vis_video_pool")) .video_pool else if (std.mem.eql(u8, s, "tf_mg_vis_pixel_shuffle")) .pixel_shuffle else if (std.mem.eql(u8, s, "tf_mg_vis_embed_override_f32")) .embed_override_f32 else return 500;
        f.* = @ptrFromInt(@backingInt(id));
        return 0;
    }

    fn cuLaunchKernel(
        f: cuda.abi.Function,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: cuda.abi.Stream,
        params: ?[*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) callconv(.c) cuda.abi.Result {
        const g = active.?;
        g.launches += 1;
        const p = params.?;
        const id: VisFnId = @fromBackingInt(@intCast(@intFromPtr(f)));
        switch (id) {
            .patch_embed => {
                const n: usize = @intCast(argVal(i32, p, 4));
                const k: usize = @intCast(argVal(i32, p, 5));
                const d: usize = @intCast(argVal(i32, p, 6));
                const gh: usize = @intCast(argVal(i32, p, 7));
                const gw: usize = @intCast(argVal(i32, p, 8));
                const ph: usize = @intCast(argVal(i32, p, 9));
                const pw: usize = @intCast(argVal(i32, p, 10));
                const use_ij = argVal(i32, p, 11) != 0;
                const dt: Dtype = if (argVal(i32, p, 12) != 0) .fp16 else .bf16;
                vref.patchEmbed(constPtrAs(f32, argVal(u64, p, 0))[0 .. n * k], constPtrAs(u16, argVal(u64, p, 1))[0 .. d * k], constPtrAs(u16, argVal(u64, p, 2))[0 .. ph * pw * d], ptrAs(u16, argVal(u64, p, 3))[0 .. n * d], n, k, d, gh, gw, ph, pw, use_ij, dt);
            },
            .layer_norm => {
                const rows: usize = @intCast(argVal(i32, p, 4));
                const d: usize = @intCast(argVal(i32, p, 5));
                const eps = argVal(f32, p, 6);
                const dt: Dtype = if (argVal(i32, p, 7) != 0) .fp16 else .bf16;
                vref.layerNorm(constPtrAs(u16, argVal(u64, p, 0))[0 .. rows * d], constPtrAs(u16, argVal(u64, p, 1))[0..d], constPtrAs(u16, argVal(u64, p, 2))[0..d], ptrAs(u16, argVal(u64, p, 3))[0 .. rows * d], rows, d, eps, dt);
            },
            .rms_norm_weightless => {
                const rows: usize = @intCast(argVal(i32, p, 2));
                const d: usize = @intCast(argVal(i32, p, 3));
                const eps = argVal(f32, p, 4);
                const dt: Dtype = if (argVal(i32, p, 5) != 0) .fp16 else .bf16;
                vref.rmsNormWeightless(constPtrAs(u16, argVal(u64, p, 0))[0 .. rows * d], ptrAs(u16, argVal(u64, p, 1))[0 .. rows * d], rows, d, eps, dt);
            },
            .add_bias => {
                const rows: usize = @intCast(argVal(i32, p, 2));
                const d: usize = @intCast(argVal(i32, p, 3));
                const dt: Dtype = if (argVal(i32, p, 4) != 0) .fp16 else .bf16;
                vref.addBias(ptrAs(u16, argVal(u64, p, 0))[0 .. rows * d], constPtrAs(u16, argVal(u64, p, 1))[0..d], rows, d, dt);
            },
            .bias_gelu => {
                const rows: usize = @intCast(argVal(i32, p, 2));
                const d: usize = @intCast(argVal(i32, p, 3));
                const dt: Dtype = if (argVal(i32, p, 4) != 0) .fp16 else .bf16;
                vref.biasGelu(ptrAs(u16, argVal(u64, p, 0))[0 .. rows * d], constPtrAs(u16, argVal(u64, p, 1))[0..d], rows, d, dt);
            },
            .gelu => {
                const count: usize = @intCast(argVal(i64, p, 1));
                const dt: Dtype = if (argVal(i32, p, 2) != 0) .fp16 else .bf16;
                vref.gelu(ptrAs(u16, argVal(u64, p, 0))[0..count], dt);
            },
            .bias_res_add => {
                const rows: usize = @intCast(argVal(i32, p, 3));
                const d: usize = @intCast(argVal(i32, p, 4));
                const dt: Dtype = if (argVal(i32, p, 5) != 0) .fp16 else .bf16;
                vref.biasResAdd(ptrAs(u16, argVal(u64, p, 0))[0 .. rows * d], constPtrAs(u16, argVal(u64, p, 1))[0 .. rows * d], constPtrAs(u16, argVal(u64, p, 2))[0..d], rows, d, dt);
            },
            .permute => {
                const rows: usize = @intCast(argVal(i32, p, 3));
                const d: usize = @intCast(argVal(i32, p, 4));
                vref.permute(constPtrAs(u16, argVal(u64, p, 0))[0 .. rows * d], ptrAs(u16, argVal(u64, p, 1))[0 .. rows * d], constPtrAs(u32, argVal(u64, p, 2))[0..rows], rows, d);
            },
            .rope2d => {
                const rows: usize = @intCast(argVal(i32, p, 4));
                const nh: usize = @intCast(argVal(i32, p, 5));
                const hd: usize = @intCast(argVal(i32, p, 6));
                const dt: Dtype = if (argVal(i32, p, 7) != 0) .fp16 else .bf16;
                vref.rope2d(ptrAs(u16, argVal(u64, p, 0))[0 .. rows * nh * hd], ptrAs(u16, argVal(u64, p, 1))[0 .. rows * nh * hd], constPtrAs(f32, argVal(u64, p, 2))[0 .. rows * (hd / 2)], constPtrAs(f32, argVal(u64, p, 3))[0 .. rows * (hd / 2)], rows, nh, hd, dt);
            },
            .attn => {
                const rows: usize = @intCast(argVal(i32, p, 5));
                const nh: usize = @intCast(argVal(i32, p, 6));
                const full = argVal(i32, p, 7) != 0;
                const sc = argVal(f32, p, 8);
                const dt: Dtype = if (argVal(i32, p, 9) != 0) .fp16 else .bf16;
                const hd = vk.attn_head_dim;
                vref.visAttn(constPtrAs(u16, argVal(u64, p, 0))[0 .. rows * nh * hd], constPtrAs(u16, argVal(u64, p, 1))[0 .. rows * nh * hd], constPtrAs(u16, argVal(u64, p, 2))[0 .. rows * nh * hd], ptrAs(u16, argVal(u64, p, 3))[0 .. rows * nh * hd], constPtrAs([2]u32, argVal(u64, p, 4))[0..rows], rows, nh, hd, full, sc, dt);
            },
            .video_pool => {
                const gh: usize = @intCast(argVal(i32, p, 2));
                const gw: usize = @intCast(argVal(i32, p, 3));
                const d: usize = @intCast(argVal(i32, p, 4));
                const dt: Dtype = if (argVal(i32, p, 5) != 0) .fp16 else .bf16;
                vref.videoPool(constPtrAs(u16, argVal(u64, p, 0))[0 .. gh * gw * d], ptrAs(u16, argVal(u64, p, 1))[0 .. (gh / 2) * (gw / 2) * d], gh, gw, d, dt);
            },
            .pixel_shuffle => {
                const gh: usize = @intCast(argVal(i32, p, 2));
                const gw: usize = @intCast(argVal(i32, p, 3));
                const d: usize = @intCast(argVal(i32, p, 4));
                vref.pixelShuffle(constPtrAs(u16, argVal(u64, p, 0))[0 .. gh * gw * d], ptrAs(u16, argVal(u64, p, 1))[0 .. (gh / 2) * (gw / 2) * d * 4], gh, gw, d);
            },
            .embed_override_f32 => {
                const count: usize = @intCast(argVal(i32, p, 2));
                const d: usize = @intCast(argVal(i32, p, 3));
                const s_row: usize = @intCast(argVal(i32, p, 4));
                const d_row: usize = @intCast(argVal(i32, p, 5));
                const dt: Dtype = if (argVal(i32, p, 6) != 0) .fp16 else .bf16;
                vref.embedOverrideF32(constPtrAs(u16, argVal(u64, p, 0))[0 .. (s_row + count) * d], ptrAs(f32, argVal(u64, p, 1))[0 .. (d_row + count) * d], count, d, s_row, d_row, dt);
            },
        }
        return 0;
    }
};
