//! Host fake CUDA driver vtable dispatching Muse-Glimmer fractional_q4 whole-engine tests without a GPU.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const ref = @import("cuda_ref.zig");
const fk = @import("cuda_q4_fake_kernels_test.zig");

const Dtype = cfg_mod.Dtype;
const ptrAs = fk.ptrAs;
const constPtrAs = fk.constPtrAs;
const argVal = fk.argVal;

const FnId = enum(usize) {
    rmsnorm = 1,
    post_norm_residual_fused,
    rope_neox_kv_write_fast,
    logit_softcap,
    argmax_f32,
    gqa_flash_mma,
    gqa_reduce_gated,
    topk_p1,
    topk_p2,
    tree_stub,
    q4_repack_mma,
    q4_embed_lookup,
    q4_block_embed_raw,
    q4_gemm_mma,
    q4_gemm_mma_bn64,
    q4_gemm_mma_m64,
    q4_splitk_reduce,
    q4_qkvg_mma,
    q4_qkvg_m64,
    q4_qkvg_splitk_reduce,
    q4_gate_up_swiglu_mma,
    q4_gate_up_swiglu_m64,
    unused_stub,
};

pub const Q4FakeGpu = struct {
    gpa: std.mem.Allocator,
    drv: cuda.Driver,
    allocs: std.AutoHashMapUnmanaged(u64, []align(16) u8) = .empty,
    host_allocs: std.AutoHashMapUnmanaged(usize, []align(16) u8) = .empty,
    next_id: usize = 1,
    live_streams: usize = 0,
    live_mods: usize = 0,
    launch_count: usize = 0,

    var active: ?*Q4FakeGpu = null;

    pub fn init(gpa: std.mem.Allocator) !*Q4FakeGpu {
        const g = try gpa.create(Q4FakeGpu);
        g.* = .{ .gpa = gpa, .drv = undefined };
        g.drv.func_name = null;
        g.drv.api.cuMemAlloc_v2 = cuMemAlloc;
        g.drv.api.cuMemFree_v2 = cuMemFree;
        g.drv.api.cuMemHostAlloc = cuMemHostAlloc;
        g.drv.api.cuMemFreeHost = cuMemFreeHost;
        g.drv.api.cuMemcpyHtoD_v2 = cuMemcpyHtoD;
        g.drv.api.cuMemcpyHtoDAsync_v2 = cuMemcpyHtoDAsync;
        g.drv.api.cuMemcpyDtoH_v2 = cuMemcpyDtoH;
        g.drv.api.cuMemcpyDtoHAsync_v2 = cuMemcpyDtoHAsync;
        g.drv.api.cuMemcpyDtoD_v2 = cuMemcpyDtoD;
        g.drv.api.cuMemcpyDtoDAsync_v2 = cuMemcpyDtoDAsync;
        g.drv.api.cuMemsetD8_v2 = cuMemsetD8;
        g.drv.api.cuMemsetD8Async = cuMemsetD8Async;
        g.drv.api.cuStreamCreate = cuStreamCreate;
        g.drv.api.cuStreamDestroy_v2 = cuStreamDestroy;
        g.drv.api.cuStreamSynchronize = cuStreamSync;
        g.drv.api.cuStreamQuery = cuStreamQuery;
        g.drv.api.cuStreamBeginCapture_v2 = cuStreamBeginCapture;
        g.drv.api.cuCtxSynchronize = cuCtxSync;
        g.drv.api.cuCtxGetDevice = cuCtxGetDevice;
        g.drv.api.cuDeviceGetAttribute = cuDeviceGetAttribute;
        g.drv.api.cuModuleLoadData = cuModuleLoadData;
        g.drv.api.cuModuleUnload = cuModuleUnload;
        g.drv.api.cuModuleGetFunction = cuModuleGetFunction;
        g.drv.api.cuLaunchKernel = cuLaunchKernel;
        g.drv.api.cuGetErrorName = cuGetErrorName;
        g.drv.api.cuGetErrorString = cuGetErrorString;
        active = g;
        return g;
    }

    pub fn deinit(g: *Q4FakeGpu) void {
        cuda.download_stage.closeDriver(&g.drv);
        var it = g.allocs.valueIterator();
        while (it.next()) |slice| g.gpa.free(slice.*);
        g.allocs.deinit(g.gpa);
        var hit = g.host_allocs.valueIterator();
        while (hit.next()) |slice| g.gpa.free(slice.*);
        g.host_allocs.deinit(g.gpa);
        if (active == g) active = null;
        g.gpa.destroy(g);
    }

    pub fn expectClean(g: *const Q4FakeGpu) !void {
        try std.testing.expectEqual(@as(usize, 0), g.allocs.count());
        try std.testing.expectEqual(@as(usize, 0), g.host_allocs.count());
        try std.testing.expectEqual(@as(usize, 0), g.live_streams);
        try std.testing.expectEqual(@as(usize, 0), g.live_mods);
    }

    fn cuMemAlloc(out: *cuda.abi.DevicePtr, bytes: usize) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        const buf = g.gpa.alignedAlloc(u8, .@"16", @max(bytes, 16)) catch return 2;
        const addr: u64 = @intFromPtr(buf.ptr);
        g.allocs.put(g.gpa, addr, buf) catch {
            g.gpa.free(buf);
            return 2;
        };
        out.* = addr;
        return 0;
    }

    fn cuMemFree(ptr: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        if (g.allocs.fetchRemove(ptr)) |kv| {
            g.gpa.free(kv.value);
            return 0;
        }
        return 1;
    }

    fn cuMemHostAlloc(out: *?*anyopaque, bytes: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        const buf = g.gpa.alignedAlloc(u8, .@"16", @max(bytes, 16)) catch return 2;
        const key: usize = @intFromPtr(buf.ptr);
        g.host_allocs.put(g.gpa, key, buf) catch {
            g.gpa.free(buf);
            return 2;
        };
        out.* = buf.ptr;
        return 0;
    }

    fn cuMemFreeHost(ptr: ?*anyopaque) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        const key: usize = @intFromPtr(ptr orelse return 1);
        if (g.host_allocs.fetchRemove(key)) |kv| {
            g.gpa.free(kv.value);
            return 0;
        }
        return 1;
    }

    fn cuMemcpyHtoD(dst: cuda.abi.DevicePtr, src: ?*const anyopaque, n: usize) callconv(.c) cuda.abi.Result {
        if (n > 0) @memcpy(ptrAs(u8, dst)[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }
    fn cuMemcpyHtoDAsync(d: cuda.abi.DevicePtr, s: ?*const anyopaque, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuMemcpyHtoD(d, s, n);
    }
    fn cuMemcpyDtoH(dst: ?*anyopaque, src: cuda.abi.DevicePtr, n: usize) callconv(.c) cuda.abi.Result {
        if (n > 0) @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], constPtrAs(u8, src)[0..n]);
        return 0;
    }
    fn cuMemcpyDtoHAsync(d: ?*anyopaque, s: cuda.abi.DevicePtr, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuMemcpyDtoH(d, s, n);
    }
    fn cuMemcpyDtoD(dst: cuda.abi.DevicePtr, src: cuda.abi.DevicePtr, n: usize) callconv(.c) cuda.abi.Result {
        if (n > 0) @memcpy(ptrAs(u8, dst)[0..n], constPtrAs(u8, src)[0..n]);
        return 0;
    }
    fn cuMemcpyDtoDAsync(d: cuda.abi.DevicePtr, s: cuda.abi.DevicePtr, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuMemcpyDtoD(d, s, n);
    }
    fn cuMemsetD8(dst: cuda.abi.DevicePtr, val: u8, n: usize) callconv(.c) cuda.abi.Result {
        if (n > 0) @memset(ptrAs(u8, dst)[0..n], val);
        return 0;
    }
    fn cuMemsetD8Async(d: cuda.abi.DevicePtr, v: u8, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuMemsetD8(d, v, n);
    }
    fn cuStreamCreate(out: *cuda.abi.Stream, _: c_uint) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        g.live_streams += 1;
        g.next_id += 1;
        out.* = @ptrFromInt(0x3000 + g.next_id);
        return 0;
    }
    fn cuStreamDestroy(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        g.live_streams -= 1;
        return 0;
    }
    fn cuStreamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn cuStreamQuery(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn cuStreamBeginCapture(_: cuda.abi.Stream, _: cuda.abi.CaptureMode) callconv(.c) cuda.abi.Result {
        return 901;
    }
    fn cuCtxSync() callconv(.c) cuda.abi.Result {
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
    fn cuModuleLoadData(out: *cuda.abi.Module, _: ?*const anyopaque) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        g.live_mods += 1;
        g.next_id += 1;
        out.* = @ptrFromInt(0x1000 + g.next_id);
        return 0;
    }
    fn cuModuleUnload(_: cuda.abi.Module) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        g.live_mods -= 1;
        return 0;
    }
    fn cuGetErrorName(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "FAKE_CUDA_ERR";
        return 0;
    }
    fn cuGetErrorString(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "fake cuda error";
        return 0;
    }

    fn cuModuleGetFunction(out: *cuda.abi.Function, _: cuda.abi.Module, cname: [*:0]const u8) callconv(.c) cuda.abi.Result {
        const map = .{
            .{ "tf_mg_rmsnorm", FnId.rmsnorm },
            .{ "tf_mg_post_norm_residual_fused", FnId.post_norm_residual_fused },
            .{ "tf_mg_rope_neox_kv_write_fast", FnId.rope_neox_kv_write_fast },
            .{ "tf_mg_logit_softcap", FnId.logit_softcap },
            .{ "tf_mg_argmax_f32", FnId.argmax_f32 },
            .{ "tf_mg_gqa_flash_mma", FnId.gqa_flash_mma },
            .{ "tf_mg_gqa_reduce_gated", FnId.gqa_reduce_gated },
            .{ "tf_mg_topk_f32_p1", FnId.topk_p1 },
            .{ "tf_mg_topk_f32_p2", FnId.topk_p2 },
            .{ "tf_mg_rope_neox_kv_write_tree", FnId.tree_stub },
            .{ "tf_mg_kv_compact_path", FnId.tree_stub },
            .{ "tf_mg_q4_repack_mma", FnId.q4_repack_mma },
            .{ "tf_mg_q4_embed_lookup", FnId.q4_embed_lookup },
            .{ "tf_mg_q4_block_embed_raw", FnId.q4_block_embed_raw },
            .{ "tf_mg_q4_gemm_mma", FnId.q4_gemm_mma },
            .{ "tf_mg_q4_gemm_mma_bn64", FnId.q4_gemm_mma_bn64 },
            .{ "tf_mg_q4_gemm_mma_m64", FnId.q4_gemm_mma_m64 },
            .{ "tf_mg_q4_splitk_reduce", FnId.q4_splitk_reduce },
            .{ "tf_mg_q4_qkvg_mma", FnId.q4_qkvg_mma },
            .{ "tf_mg_q4_qkvg_m64", FnId.q4_qkvg_m64 },
            .{ "tf_mg_q4_qkvg_splitk_reduce", FnId.q4_qkvg_splitk_reduce },
            .{ "tf_mg_q4_gate_up_swiglu_mma", FnId.q4_gate_up_swiglu_mma },
            .{ "tf_mg_q4_gate_up_swiglu_m64", FnId.q4_gate_up_swiglu_m64 },
            .{ "tf_mg_embed_lookup", FnId.unused_stub },
            .{ "tf_mg_post_norm_residual", FnId.unused_stub },
            .{ "tf_mg_rope_neox_kv_write", FnId.unused_stub },
            .{ "tf_mg_attn_gate_sigmoid", FnId.unused_stub },
            .{ "tf_mg_swiglu", FnId.unused_stub },
            .{ "tf_mg_gqa_decode_gated", FnId.unused_stub },
            .{ "tf_mg_gqa_decode_splitkv", FnId.unused_stub },
            .{ "tf_mg_gqa_prefill_flash", FnId.unused_stub },
        };
        const name = std.mem.span(cname);
        inline for (map) |kv| {
            if (std.mem.eql(u8, name, kv[0])) {
                out.* = @ptrFromInt(@backingInt(kv[1]));
                return 0;
            }
        }
        return 500;
    }

    fn execQ4Repack(p: [*]?*anyopaque) void {
        const src_p = constPtrAs(u8, argVal(u64, p, 0));
        const src_s = constPtrAs(u16, argVal(u64, p, 1));
        const src_o = constPtrAs(u16, argVal(u64, p, 2));
        const dst_m = ptrAs(u8, argVal(u64, p, 3));
        const dst_so = ptrAs(u32, argVal(u64, p, 4));
        const n_off: usize = @intCast(argVal(i32, p, 5));
        const rows_ch: usize = @intCast(argVal(i32, p, 6));
        const k: usize = @intCast(argVal(i32, p, 8));
        const hk = k >> 1;
        const ng = k >> 8;
        @memcpy(dst_m[n_off * hk ..][0 .. rows_ch * hk], src_p[0 .. rows_ch * hk]);
        for (0..rows_ch) |r| {
            for (0..ng) |grp| {
                dst_so[(n_off + r) * ng + grp] = @as(u32, src_s[r * ng + grp]) | (@as(u32, src_o[r * ng + grp]) << 16);
            }
        }
    }

    fn execQ4Embed(gx: usize, p: [*]?*anyopaque) void {
        const wp = constPtrAs(u8, argVal(u64, p, 0));
        const ws = constPtrAs(u16, argVal(u64, p, 1));
        const wo = constPtrAs(u16, argVal(u64, p, 2));
        const ids = constPtrAs(u32, argVal(u64, p, 3));
        const out = ptrAs(f32, argVal(u64, p, 4));
        const h: usize = @intCast(argVal(i32, p, 5));
        const vocab: usize = @intCast(argVal(i32, p, 6));
        const eps = argVal(f32, p, 7);
        const hk = h >> 1;
        const ng = h >> 8;
        for (0..gx) |r| {
            const tok = ids[r];
            if (tok >= vocab) {
                @memset(out[r * h ..][0..h], 0.0);
                continue;
            }
            var ss: f32 = 0.0;
            for (0..h) |d| {
                const b = wp[tok * hk + (d >> 1)];
                const q: f32 = @floatFromInt(if ((d & 1) != 0) (b >> 4) & 0xF else b & 0xF);
                const sc: f32 = @floatCast(@as(f16, @bitCast(ws[tok * ng + (d >> 8)])));
                const of: f32 = @floatCast(@as(f16, @bitCast(wo[tok * ng + (d >> 8)])));
                const v = ref.load16(ref.store16((q + of) * sc, .bf16), .bf16);
                out[r * h + d] = v;
                ss = @mulAdd(f32, v, v, ss);
            }
            const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(h)) + eps);
            for (0..h) |d| out[r * h + d] = ref.load16(ref.store16(out[r * h + d] * inv, .bf16), .bf16);
        }
    }

    fn execPostNormFused(gx: usize, p: [*]?*anyopaque) void {
        const res = ptrAs(f32, argVal(u64, p, 0));
        const sub = ptrAs(u16, argVal(u64, p, 1));
        const pw = constPtrAs(u16, argVal(u64, p, 2));
        const nw_addr = argVal(u64, p, 8);
        const no_addr = argVal(u64, p, 9);
        const h: usize = @intCast(argVal(i32, p, 10));
        const post_eps = argVal(f32, p, 11);
        const next_eps = argVal(f32, p, 12);
        const next_cent = argVal(i32, p, 13) != 0;
        const dt: Dtype = if (argVal(i32, p, 14) != 0) .fp16 else .bf16;
        const sk_addr = argVal(u64, p, 15);
        const sk_splits: usize = @intCast(argVal(i32, p, 16));
        const sk_rows: usize = @intCast(argVal(i32, p, 17));
        if (sk_splits > 1 and sk_addr != 0) {
            const sk = constPtrAs(f32, sk_addr);
            for (0..gx) |r| {
                for (0..h) |d| {
                    var acc = sk[r * h + d];
                    for (1..sk_splits) |s| acc += sk[(s * sk_rows + r) * h + d];
                    sub[r * h + d] = ref.store16(acc, dt);
                }
            }
        }
        for (0..gx) |r| {
            const nw: ?[]const u16 = if (nw_addr != 0) constPtrAs(u16, nw_addr)[0..h] else null;
            const no: ?[]u16 = if (no_addr != 0) ptrAs(u16, no_addr)[r * h ..][0..h] else null;
            ref.postNormResidual(res[r * h ..][0..h], sub[r * h ..][0..h], pw[0..h], nw, no, post_eps, next_eps, next_cent, dt);
        }
    }

    fn execRopeKvFast(gy: usize, p: [*]?*anyopaque) void {
        const q = ptrAs(u16, argVal(u64, p, 0));
        const k = constPtrAs(u16, argVal(u64, p, 1));
        const v = constPtrAs(u16, argVal(u64, p, 2));
        const kc = ptrAs(u16, argVal(u64, p, 3));
        const vc = ptrAs(u16, argVal(u64, p, 4));
        const pos = constPtrAs(i64, argVal(u64, p, 5));
        const theta: f64 = if (argVal(u64, p, 6) != 0) 500000.0 else 0.0;
        const qh: usize = @intCast(argVal(i32, p, 7));
        const kvh: usize = @intCast(argVal(i32, p, 8));
        const hd: usize = @intCast(argVal(i32, p, 9));
        const kv_slots: u64 = @intCast(argVal(i64, p, 10));
        const ring_win: usize = @intCast(argVal(i32, p, 11));
        const qk_scale = argVal(f32, p, 12);
        const eps = argVal(f32, p, 13);
        const dt: Dtype = if (argVal(i32, p, 14) != 0) .fp16 else .bf16;
        const q_row = qh * hd;
        const kv_row = kvh * hd;
        const kv_tot: usize = @intCast(kv_slots * @as(u64, kv_row));
        for (0..gy) |r| {
            ref.ropeNeoxKvWriteRing(q[r * q_row ..][0..q_row], k[r * kv_row ..][0..kv_row], v[r * kv_row ..][0..kv_row], kc[0..kv_tot], vc[0..kv_tot], pos[r], qh, kvh, hd, kv_slots, ring_win, theta, qk_scale, eps, dt);
        }
    }

    fn cuLaunchKernel(
        func: cuda.abi.Function,
        gx: c_uint,
        gy: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: cuda.abi.Stream,
        raw_params: ?[*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) callconv(.c) cuda.abi.Result {
        const g = active orelse return 1;
        const p = raw_params orelse return 1;
        g.launch_count += 1;
        const id: FnId = @fromBackingInt(@intCast(@intFromPtr(func)));
        switch (id) {
            .q4_repack_mma => execQ4Repack(p),
            .q4_embed_lookup => execQ4Embed(gx, p),
            .rmsnorm => {
                const x_addr = argVal(u64, p, 0);
                const x_f32 = argVal(i32, p, 1) != 0;
                const w = constPtrAs(u16, argVal(u64, p, 2));
                const out = ptrAs(u16, argVal(u64, p, 3));
                const h: usize = @intCast(argVal(i32, p, 4));
                const eps = argVal(f32, p, 5);
                const cent = argVal(i32, p, 6) != 0;
                const dt: Dtype = if (argVal(i32, p, 7) != 0) .fp16 else .bf16;
                for (0..gx) |r| {
                    if (x_f32) ref.rmsNormF32(constPtrAs(f32, x_addr)[r * h ..][0..h], w[0..h], out[r * h ..][0..h], eps, cent, dt) else ref.rmsNorm16(constPtrAs(u16, x_addr)[r * h ..][0..h], w[0..h], out[r * h ..][0..h], eps, cent, dt);
                }
            },
            .post_norm_residual_fused => execPostNormFused(gx, p),
            .rope_neox_kv_write_fast => execRopeKvFast(gy, p),
            .q4_gemm_mma, .q4_gemm_mma_bn64, .q4_gemm_mma_m64 => fk.execQ4Gemm(p),
            .q4_splitk_reduce => fk.execQ4SplitkReduce(p),
            .q4_qkvg_mma => fk.execQ4Qkvg(p, true),
            .q4_qkvg_m64 => fk.execQ4Qkvg(p, false),
            .q4_qkvg_splitk_reduce => fk.execQ4QkvgReduce(p),
            .q4_gate_up_swiglu_mma, .q4_gate_up_swiglu_m64 => fk.execQ4GateUpSwiglu(p),
            .gqa_flash_mma => fk.execGqaFlashSplit(p),
            .gqa_reduce_gated => fk.execGqaReduce(gy, p),
            .logit_softcap => {
                const n: usize = @intCast(argVal(i64, p, 1));
                ref.logitSoftcap(ptrAs(f32, argVal(u64, p, 0))[0..n], argVal(f32, p, 2), argVal(f32, p, 3));
            },
            .argmax_f32 => {
                const logits = constPtrAs(f32, argVal(u64, p, 0));
                const out_tok = ptrAs(u32, argVal(u64, p, 1));
                const out_nf = ptrAs(u32, argVal(u64, p, 2));
                const vocab: usize = @intCast(argVal(i32, p, 3));
                for (0..gx) |r| {
                    const pick = ref.argmaxF32(logits[r * vocab ..][0..vocab]);
                    out_tok[r] = pick.token;
                    out_nf[r] = pick.nonfinite;
                }
            },
            .topk_p1 => fk.execTopkP1(p),
            .topk_p2 => fk.execTopkP2(p),
            else => return 501,
        }
        return 0;
    }
};
