//! Blackwell sm_121a NVFP4 runtime quantization, D=256 pre-packed MXFP8 FA2, and cached cublasLt Fp4Linear runner.
const std = @import("std");
const cuda = @import("cuda");
const diff = @import("diffusion_cuda");

pub const Precision = enum { bf16, nvfp4_sel, nvfp4_hybrid, nvfp4 };

pub fn pad128(n: usize) usize {
    return ((n + 127) / 128) * 128;
}

pub fn scaleBytes(m_pad: usize, k: usize) usize {
    return (m_pad / 128) * (k / 64) * 512;
}

pub const Fp4Weight = struct {
    q: u64,
    s: u64,
    t: u64,
    n: usize,
    k: usize,
};

pub const pack_kv_smem: u32 = 32 * 1024;
pub const fa2_mxfp8_smem: u32 = 3 * (1056 * 16); // 50688 B

pub const QuantKernels = struct {
    mod: cuda.Module,
    absmax: cuda.Function,
    quant: cuda.Function,
    mod_rmsnorm_nvfp4: cuda.Function,
    sandwich_add_mod_rmsnorm_nvfp4: cuda.Function,
    swiglu_nvfp4: cuda.Function,
    pack_kv_mxfp8: cuda.Function,
    qk_mrope_pack_mxfp8: cuda.Function,
    fa2_mxfp8: cuda.Function,
    fa2_mxfp8_nvfp4: cuda.Function,

    pub fn load(ctx: *const cuda.Context) !QuantKernels {
        const d = ctx.d;
        try diff.images.requireBlackwell(d, ctx.device);
        var mod = try cuda.Module.load(d, diff.images.ideogram46_nvfp4);
        errdefer mod.unload();
        const pkv = try mod.function("tf_id46_pack_kv_mxfp8_d256");
        const qkpk = try mod.function("tf_id46_qk_mrope_pack_mxfp8_d256");
        const fa2 = try mod.function("tf_id46_fa2_mxfp8_prepacked_d256_w8");
        const fa2_fp4 = try mod.function("tf_id46_fa2_mxfp8_prepacked_d256_w8_nvfp4");
        try pkv.allowDynamicShared(pack_kv_smem);
        try qkpk.allowDynamicShared(pack_kv_smem);
        try fa2.allowDynamicShared(fa2_mxfp8_smem);
        try fa2_fp4.allowDynamicShared(fa2_mxfp8_smem);
        return .{
            .mod = mod,
            .absmax = try mod.function("tf_id46_absmax_bf16"),
            .quant = try mod.function("tf_id46_quant_nvfp4"),
            .mod_rmsnorm_nvfp4 = try mod.function("tf_id46_mod_rmsnorm_nvfp4"),
            .sandwich_add_mod_rmsnorm_nvfp4 = try mod.function("tf_id46_sandwich_add_mod_rmsnorm_nvfp4"),
            .swiglu_nvfp4 = try mod.function("tf_id46_swiglu_nvfp4"),
            .pack_kv_mxfp8 = pkv,
            .qk_mrope_pack_mxfp8 = qkpk,
            .fa2_mxfp8 = fa2,
            .fa2_mxfp8_nvfp4 = fa2_fp4,
        };
    }

    pub fn unload(k: *QuantKernels) void {
        k.mod.unload();
    }

    pub fn runAbsmax(k: *const QuantKernels, d: *const cuda.Driver, s: cuda.Stream, x: u64, amax_u32: u64, count: usize) !void {
        try d.check(d.api.cuMemsetD32Async(amax_u32, 0, 1, s.handle), "zero amax");
        var a: cuda.Args = .{};
        a.add(x);
        a.add(amax_u32);
        a.add(@as(i64, @intCast(count)));
        const blocks: u32 = @intCast(@min(@as(usize, 256), (count + 2047) / 2048));
        try cuda.launch.launch(k.absmax, .{ .grid = .{ .x = @max(blocks, 1) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn runQuant(k: *const QuantKernels, s: cuda.Stream, x: u64, amax_u32: u64, w_t_scale: u64, q_out: u64, s_out: u64, t_scale_out: u64, alpha_out: u64, reset_amax_u32: u64, m: usize, kk: usize, m_pad: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, amax_u32, w_t_scale, q_out, s_out, t_scale_out, alpha_out, reset_amax_u32 }) |p| a.add(p);
        for ([_]usize{ m, kk, m_pad }) |n| a.add(@as(c_int, @intCast(n)));
        try cuda.launch.launch(k.quant, .{ .grid = .{ .x = @intCast(m_pad / 32), .y = @intCast(kk / 64) }, .block = .{ .x = 128 } }, s, &a);
    }

    pub fn runModRmsnormNvfp4(k: *const QuantKernels, s: cuda.Stream, x: u64, w: u64, sc: u64, prev_amax_u32: u64, w_t_scale: u64, q_out: u64, s_out: u64, alpha_out: u64, next_amax_u32: u64, m_rows: usize, m_pad: usize, eps: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, w, sc, prev_amax_u32, w_t_scale, q_out, s_out, alpha_out, next_amax_u32 }) |p| a.add(p);
        a.add(@as(c_int, @intCast(m_rows)));
        a.add(eps);
        try cuda.launch.launch(k.mod_rmsnorm_nvfp4, .{ .grid = .{ .x = @intCast(m_pad) }, .block = .{ .x = 288 } }, s, &a);
    }

    pub fn runSandwichAddModRmsnormNvfp4(k: *const QuantKernels, s: cuda.Stream, x: u64, y: u64, w2: u64, g: u64, wnext: u64, snext: u64, prev_amax_u32: u64, w_t_scale: u64, q_out: u64, s_out: u64, alpha_out: u64, next_amax_u32: u64, m_rows: usize, m_pad: usize, eps: f32) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, y, w2, g, wnext, snext, prev_amax_u32, w_t_scale, q_out, s_out, alpha_out, next_amax_u32 }) |p| a.add(p);
        a.add(@as(c_int, @intCast(m_rows)));
        a.add(eps);
        try cuda.launch.launch(k.sandwich_add_mod_rmsnorm_nvfp4, .{ .grid = .{ .x = @intCast(m_pad) }, .block = .{ .x = 288 } }, s, &a);
    }

    pub fn runSwigluNvfp4(k: *const QuantKernels, s: cuda.Stream, w13: u64, prev_amax_u32: u64, w_t_scale: u64, q_out: u64, s_out: u64, alpha_out: u64, next_amax_u32: u64, m_rows: usize, m_pad: usize, width: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ w13, prev_amax_u32, w_t_scale, q_out, s_out, alpha_out, next_amax_u32 }) |p| a.add(p);
        a.add(@as(c_int, @intCast(m_rows)));
        a.add(@as(c_int, @intCast(width)));
        const gy: u32 = @intCast((width / 16 + 255) / 256);
        try cuda.launch.launch(k.swiglu_nvfp4, .{ .grid = .{ .x = @intCast(m_pad), .y = gy }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn runFa2Mxfp8(k: *const QuantKernels, s: cuda.Stream, q: u64, kc: u64, vc: u64, k_fp8: u64, k_sc: u64, v_fp8: u64, v_sc: u64, out: u64, L: usize, h_heads: usize, scale: f32) !void {
        const tiles: usize = (L + 63) / 64;
        var pa: cuda.Args = .{};
        for ([_]u64{ kc, vc, k_fp8, k_sc, v_fp8, v_sc }) |p| pa.add(p);
        pa.add(@as(c_int, @intCast(L)));
        pa.add(@as(c_int, @intCast(h_heads)));
        pa.add(@as(c_int, @intCast(tiles)));
        try cuda.launch.launch(
            k.pack_kv_mxfp8,
            .{ .grid = .{ .x = @intCast(tiles), .y = @intCast(h_heads) }, .block = .{ .x = 256 }, .shared = pack_kv_smem },
            s,
            &pa,
        );

        var fa: cuda.Args = .{};
        for ([_]u64{ q, k_fp8, k_sc, v_fp8, v_sc, out }) |p| fa.add(p);
        fa.add(@as(c_int, @intCast(L)));
        fa.add(@as(c_int, @intCast(h_heads)));
        fa.add(@as(c_int, @intCast(tiles)));
        fa.add(scale);
        try cuda.launch.launch(
            k.fa2_mxfp8,
            .{ .grid = .{ .x = @intCast((L + 127) / 128), .y = @intCast(h_heads) }, .block = .{ .x = 256 }, .shared = fa2_mxfp8_smem },
            s,
            &fa,
        );
    }

    pub fn runQkMropePackMxfp8(
        k: *const QuantKernels,
        s: cuda.Stream,
        qkv: u64,
        nq: u64,
        nk: u64,
        cs: u64,
        sn: u64,
        q_out: u64,
        k_fp8: u64,
        k_sc: u64,
        v_fp8: u64,
        v_sc: u64,
        L: usize,
        h_heads: usize,
        eps: f32,
    ) !void {
        const tiles: usize = (L + 63) / 64;
        var a: cuda.Args = .{};
        for ([_]u64{ qkv, nq, nk, cs, sn, q_out, k_fp8, k_sc, v_fp8, v_sc }) |p| a.add(p);
        a.add(@as(c_int, @intCast(L)));
        a.add(@as(c_int, @intCast(h_heads)));
        a.add(@as(c_int, @intCast(tiles)));
        a.add(eps);
        try cuda.launch.launch(
            k.qk_mrope_pack_mxfp8,
            .{ .grid = .{ .x = @intCast(tiles), .y = @intCast(h_heads) }, .block = .{ .x = 256 }, .shared = pack_kv_smem },
            s,
            &a,
        );
    }

    pub fn runFa2Mxfp8Only(k: *const QuantKernels, s: cuda.Stream, q: u64, k_fp8: u64, k_sc: u64, v_fp8: u64, v_sc: u64, out: u64, L: usize, h_heads: usize, scale: f32) !void {
        const tiles: usize = (L + 63) / 64;
        var fa: cuda.Args = .{};
        for ([_]u64{ q, k_fp8, k_sc, v_fp8, v_sc, out }) |p| fa.add(p);
        fa.add(@as(c_int, @intCast(L)));
        fa.add(@as(c_int, @intCast(h_heads)));
        fa.add(@as(c_int, @intCast(tiles)));
        fa.add(scale);
        try cuda.launch.launch(
            k.fa2_mxfp8,
            .{ .grid = .{ .x = @intCast((L + 127) / 128), .y = @intCast(h_heads) }, .block = .{ .x = 256 }, .shared = fa2_mxfp8_smem },
            s,
            &fa,
        );
    }

    pub fn runFa2Mxfp8Nvfp4(
        k: *const QuantKernels,
        s: cuda.Stream,
        q: u64,
        k_fp8: u64,
        k_sc: u64,
        v_fp8: u64,
        v_sc: u64,
        prev_amax_u32: u64,
        w_t_scale: u64,
        fp4_q: u64,
        fp4_s: u64,
        alpha_out: u64,
        next_amax_u32: u64,
        L: usize,
        h_heads: usize,
        scale: f32,
    ) !void {
        const tiles: usize = (L + 63) / 64;
        var fa: cuda.Args = .{};
        for ([_]u64{ q, k_fp8, k_sc, v_fp8, v_sc, prev_amax_u32, w_t_scale, fp4_q, fp4_s, alpha_out, next_amax_u32 }) |p| fa.add(p);
        fa.add(@as(c_int, @intCast(L)));
        fa.add(@as(c_int, @intCast(h_heads)));
        fa.add(@as(c_int, @intCast(tiles)));
        fa.add(scale);
        try cuda.launch.launch(
            k.fa2_mxfp8_nvfp4,
            .{ .grid = .{ .x = @intCast((L + 127) / 128), .y = @intCast(h_heads) }, .block = .{ .x = 256 }, .shared = fa2_mxfp8_smem },
            s,
            &fa,
        );
    }
};

pub const workspace_bytes: usize = 32 << 20;

pub const Fp4Gemms = struct {
    gpa: std.mem.Allocator,
    lt: *const cuda.cublaslt.Library,
    workspace: cuda.DeviceBuffer,
    zero_dev: cuda.DeviceBuffer,
    plans: std.AutoHashMapUnmanaged([3]u64, diff.fp4_linear.Fp4Linear) = .empty,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, lt: *const cuda.cublaslt.Library) !Fp4Gemms {
        const z = try cuda.DeviceBuffer.alloc(d, 4);
        errdefer {
            var owned = z;
            owned.free();
        }
        const zf = [1]f32{0.0};
        try z.upload(0, std.mem.sliceAsBytes(&zf));
        const ws = try cuda.DeviceBuffer.alloc(d, workspace_bytes);
        return .{ .gpa = gpa, .lt = lt, .workspace = ws, .zero_dev = z };
    }

    pub fn deinit(g: *Fp4Gemms) void {
        var it = g.plans.valueIterator();
        while (it.next()) |p| p.deinit();
        g.plans.deinit(g.gpa);
        g.workspace.free();
        g.zero_dev.free();
    }

    pub fn run(g: *Fp4Gemms, s: cuda.Stream, x_q: u64, x_s: u64, w: Fp4Weight, alpha_dev: u64, y: u64, m_pad: usize) !void {
        const key = [3]u64{ m_pad, w.n, w.k };
        const got = try g.plans.getOrPut(g.gpa, key);
        if (!got.found_existing) {
            const Sync = struct {
                fn wait(ptr: *anyopaque) void {
                    const st: *const cuda.Stream = @ptrCast(@alignCast(ptr));
                    st.synchronize() catch {};
                }
            };
            const tune: diff.fp4_linear.Fp4Linear.TuneBufs = .{
                .x = x_q,
                .sx = x_s,
                .w = w.q,
                .sw = w.s,
                .alpha = alpha_dev,
                .zero = g.zero_dev.ptr,
                .y = y,
                .stream = s.handle,
                .sync_fn = Sync.wait,
                .sync_ctx = @ptrCast(@constCast(&s)),
            };
            got.value_ptr.* = diff.fp4_linear.Fp4Linear.initTuned(g.lt, m_pad, w.n, w.k, .bf16, g.workspace.ptr, workspace_bytes, tune) catch |e| {
                g.plans.removeByPtr(got.key_ptr);
                return e;
            };
        }
        try got.value_ptr.run(x_q, x_s, w.q, w.s, alpha_dev, g.zero_dev.ptr, y, g.workspace.ptr, workspace_bytes, s.handle);
    }
};
