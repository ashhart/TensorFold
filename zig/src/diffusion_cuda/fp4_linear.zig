//! Native Blackwell NVFP4 cuBLASLt Linear (VEC16_UE4M3, SWIZZLE_32_4_4) without modifying cuda/cublaslt.zig.
const std = @import("std");
const cuda = @import("cuda");
const lt_mod = cuda.cublaslt;
const abi = cuda.abi;

const data_type_e2m1: c_int = 33;
const desc_pointer_mode: c_int = 2;
const pointer_mode_device: c_int = 1;
const desc_a_scale_pointer: c_int = 17;
const desc_b_scale_pointer: c_int = 18;
const desc_a_scale_mode: c_int = 31;
const desc_b_scale_mode: c_int = 32;
const scale_mode_vec16_ue4m3: c_int = 1;

const CreateRawLayoutFn = *const fn (*lt_mod.Layout, c_int, u64, u64, i64) callconv(.c) lt_mod.Status;

fn createFp4Layout(lt: *const lt_mod.Library, layout: *lt_mod.Layout, rows: u64, cols: u64, ld: i64, what: []const u8) lt_mod.Error!void {
    const create_raw: CreateRawLayoutFn = @ptrCast(lt.api.cublasLtMatrixLayoutCreate);
    try lt.check(create_raw(layout, data_type_e2m1, rows, cols, ld), what);
}

pub const Fp4Linear = struct {
    lt: *const lt_mod.Library,
    handle: lt_mod.Handle,
    desc: lt_mod.MatmulDesc,
    a: lt_mod.Layout,
    b: lt_mod.Layout,
    c: lt_mod.Layout,
    algo: lt_mod.Algo,
    workspace_need: usize,

    pub const TuneBufs = struct {
        x: abi.DevicePtr,
        sx: abi.DevicePtr,
        w: abi.DevicePtr,
        sw: abi.DevicePtr,
        alpha: abi.DevicePtr,
        zero: abi.DevicePtr,
        y: abi.DevicePtr,
        stream: abi.Stream,
        sync_fn: *const fn (*anyopaque) void,
        sync_ctx: *anyopaque,
    };

    pub fn init(lt: *const lt_mod.Library, m_pad: u64, n: u64, k: u64, out: lt_mod.DataType, workspace_ptr: abi.DevicePtr, workspace_limit: usize) lt_mod.Error!Fp4Linear {
        return initTuned(lt, m_pad, n, k, out, workspace_ptr, workspace_limit, null);
    }

    pub fn initTuned(lt: *const lt_mod.Library, m_pad: u64, n: u64, k: u64, out: lt_mod.DataType, workspace_ptr: abi.DevicePtr, workspace_limit: usize, tune: ?TuneBufs) lt_mod.Error!Fp4Linear {
        if (m_pad % 128 != 0 or n % 128 != 0 or k % 64 != 0) return error.Invalid;
        var self: Fp4Linear = undefined;
        self.lt = lt;
        try lt.check(lt.api.cublasLtCreate(&self.handle), "cublasLtCreate");
        errdefer _ = lt.api.cublasLtDestroy(self.handle);
        try lt.check(lt.api.cublasLtMatmulDescCreate(&self.desc, lt_mod.compute_32f, .f32), "cublasLtMatmulDescCreate");
        errdefer _ = lt.api.cublasLtMatmulDescDestroy(self.desc);

        const ta: c_int = @backingInt(lt_mod.Op.t);
        const tb: c_int = @backingInt(lt_mod.Op.n);
        const pmode: c_int = pointer_mode_device;
        const smode: c_int = scale_mode_vec16_ue4m3;
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, lt_mod.desc_transa, &ta, @sizeOf(c_int)), "fp4 transa");
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, lt_mod.desc_transb, &tb, @sizeOf(c_int)), "fp4 transb");
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_pointer_mode, &pmode, @sizeOf(c_int)), "fp4 pointer_mode");
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_a_scale_mode, &smode, @sizeOf(c_int)), "fp4 a_scale_mode");
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_b_scale_mode, &smode, @sizeOf(c_int)), "fp4 b_scale_mode");

        const dummy_ptr: abi.DevicePtr = workspace_ptr;
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_a_scale_pointer, @ptrCast(&dummy_ptr), @sizeOf(abi.DevicePtr)), "fp4 init a_scale_ptr");
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_b_scale_pointer, @ptrCast(&dummy_ptr), @sizeOf(abi.DevicePtr)), "fp4 init b_scale_ptr");

        try createFp4Layout(lt, &self.a, k, n, @intCast(k), "fp4 layout W");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(self.a);
        try createFp4Layout(lt, &self.b, k, m_pad, @intCast(k), "fp4 layout X");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(self.b);
        try lt.check(lt.api.cublasLtMatrixLayoutCreate(&self.c, out, n, m_pad, @intCast(n)), "fp4 layout Y");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(self.c);

        var pref: lt_mod.Preference = null;
        try lt.check(lt.api.cublasLtMatmulPreferenceCreate(&pref), "fp4 prefCreate");
        defer _ = lt.api.cublasLtMatmulPreferenceDestroy(pref);
        const limit: u64 = workspace_limit;
        try lt.check(lt.api.cublasLtMatmulPreferenceSetAttribute(pref, lt_mod.pref_max_workspace_bytes, &limit, @sizeOf(u64)), "fp4 set workspace");

        var found: [32]lt_mod.Heuristic = undefined;
        var count: c_int = 0;
        try lt.check(lt.api.cublasLtMatmulAlgoGetHeuristic(self.handle, self.desc, self.a, self.b, self.c, self.c, pref, 32, &found, &count), "fp4 heuristic");
        if (count < 1 or found[0].state != 0 or found[0].workspace_size > workspace_limit) return error.NoAlgorithm;
        self.algo = found[0].algo;
        self.workspace_need = found[0].workspace_size;

        if (tune) |tb_ctx| {
            const c_usize: usize = @intCast(count);
            try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_a_scale_pointer, @ptrCast(&tb_ctx.sw), @sizeOf(abi.DevicePtr)), "fp4 tune sw");
            try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_b_scale_pointer, @ptrCast(&tb_ctx.sx), @sizeOf(abi.DevicePtr)), "fp4 tune sx");
            const c_sys = @import("sys").c;
            var best_ns: i64 = std.math.maxInt(i64);
            var best_idx: usize = 0;
            for (0..@min(c_usize, 16)) |i| {
                if (found[i].state != 0 or found[i].workspace_size > workspace_limit) continue;
                const st = lt.api.cublasLtMatmul(self.handle, self.desc, @ptrFromInt(tb_ctx.alpha), tb_ctx.w, self.a, tb_ctx.x, self.b, @ptrFromInt(tb_ctx.zero), tb_ctx.y, self.c, tb_ctx.y, self.c, &found[i].algo, workspace_ptr, workspace_limit, tb_ctx.stream);
                if (st != 0) continue;
                tb_ctx.sync_fn(tb_ctx.sync_ctx);
                var t0: c_sys.timespec = undefined;
                _ = c_sys.clock_gettime(c_sys.CLOCK.MONOTONIC, &t0);
                var ok = true;
                for (0..3) |_| {
                    if (lt.api.cublasLtMatmul(self.handle, self.desc, @ptrFromInt(tb_ctx.alpha), tb_ctx.w, self.a, tb_ctx.x, self.b, @ptrFromInt(tb_ctx.zero), tb_ctx.y, self.c, tb_ctx.y, self.c, &found[i].algo, workspace_ptr, workspace_limit, tb_ctx.stream) != 0) {
                        ok = false;
                        break;
                    }
                }
                tb_ctx.sync_fn(tb_ctx.sync_ctx);
                if (!ok) continue;
                var t1: c_sys.timespec = undefined;
                _ = c_sys.clock_gettime(c_sys.CLOCK.MONOTONIC, &t1);
                const dt = (t1.sec - t0.sec) * 1_000_000_000 + (t1.nsec - t0.nsec);
                if (dt < best_ns) {
                    best_ns = dt;
                    best_idx = i;
                }
            }
            self.algo = found[best_idx].algo;
            self.workspace_need = found[best_idx].workspace_size;
        }
        return self;
    }

    pub fn deinit(self: *Fp4Linear) void {
        _ = self.lt.api.cublasLtMatrixLayoutDestroy(self.c);
        _ = self.lt.api.cublasLtMatrixLayoutDestroy(self.b);
        _ = self.lt.api.cublasLtMatrixLayoutDestroy(self.a);
        _ = self.lt.api.cublasLtMatmulDescDestroy(self.desc);
        _ = self.lt.api.cublasLtDestroy(self.handle);
        self.* = undefined;
    }

    pub fn run(self: *const Fp4Linear, x: abi.DevicePtr, sx: abi.DevicePtr, w: abi.DevicePtr, sw: abi.DevicePtr, alpha_dev: abi.DevicePtr, zero_dev: abi.DevicePtr, y: abi.DevicePtr, workspace: abi.DevicePtr, workspace_len: usize, stream: abi.Stream) lt_mod.Error!void {
        if (workspace_len < self.workspace_need) return error.Invalid;
        try self.lt.check(self.lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_a_scale_pointer, @ptrCast(&sw), @sizeOf(abi.DevicePtr)), "fp4 a_scale_ptr");
        try self.lt.check(self.lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_b_scale_pointer, @ptrCast(&sx), @sizeOf(abi.DevicePtr)), "fp4 b_scale_ptr");
        try self.lt.check(self.lt.api.cublasLtMatmul(self.handle, self.desc, @ptrFromInt(alpha_dev), w, self.a, x, self.b, @ptrFromInt(zero_dev), y, self.c, y, self.c, &self.algo, workspace, workspace_len, stream), "cublasLtMatmul fp4");
    }
};
