//! cuBLASLt products of a ModelOpt part: per-tensor FP8 x FP8, or NVFP4 x NVFP4 with VEC16_UE4M3 block scales.
const std = @import("std");
const cuda = @import("cuda");
const lt_ = cuda.cublaslt;
const Algo = @import("quant.zig").Algo;

const r_8f_e4m3: c_int = 28;
const r_4f_e2m1: c_int = 33;
const r_16bf: c_int = 14;
const scale_vec16_ue4m3: c_int = 1;
const desc_a_scale_pointer: c_int = 17;
const desc_b_scale_pointer: c_int = 18;
const desc_a_scale_mode: c_int = 31;
const desc_b_scale_mode: c_int = 32;

const LayoutCreate = *const fn (*lt_.Layout, c_int, u64, u64, i64) callconv(.c) lt_.Status;

/// D[m, n] (row stride ldd) = alpha . X[m, k] . W[n, k]^T into bf16, a plan kept a shape.
pub const Scaled = struct {
    lt: *const lt_.Library,
    handle: lt_.Handle,
    desc: lt_.MatmulDesc,
    a: lt_.Layout,
    b: lt_.Layout,
    c: lt_.Layout,
    pref: lt_.Preference,
    algo: lt_.Algo,
    workspace_need: usize,
    block: bool,

    pub fn init(lt: *const lt_.Library, kind: Algo, m: u64, n: u64, k: u64, ldd: u64, workspace_limit: usize, any_scales: u64) lt_.Error!Scaled {
        if (kind == .bf16) return error.Invalid;
        var s: Scaled = undefined;
        s.lt = lt;
        s.block = kind == .nvfp4;
        const api = lt.api;
        try lt.check(api.cublasLtCreate(&s.handle), "cublasLtCreate");
        errdefer _ = api.cublasLtDestroy(s.handle);
        try lt.check(api.cublasLtMatmulDescCreate(&s.desc, lt_.compute_32f, .f32), "cublasLtMatmulDescCreate");
        errdefer _ = api.cublasLtMatmulDescDestroy(s.desc);
        const ta: c_int = @backingInt(lt_.Op.t);
        const tb: c_int = @backingInt(lt_.Op.n);
        try lt.check(api.cublasLtMatmulDescSetAttribute(s.desc, lt_.desc_transa, &ta, @sizeOf(c_int)), "set transa");
        try lt.check(api.cublasLtMatmulDescSetAttribute(s.desc, lt_.desc_transb, &tb, @sizeOf(c_int)), "set transb");
        if (s.block) {
            const mode = scale_vec16_ue4m3;
            try lt.check(api.cublasLtMatmulDescSetAttribute(s.desc, desc_a_scale_mode, &mode, @sizeOf(c_int)), "set A scale mode");
            try lt.check(api.cublasLtMatmulDescSetAttribute(s.desc, desc_b_scale_mode, &mode, @sizeOf(c_int)), "set B scale mode");
            // the heuristic refuses block-scaled products whose scale pointers are unset; run sets the real ones
            try lt.check(api.cublasLtMatmulDescSetAttribute(s.desc, desc_a_scale_pointer, &any_scales, @sizeOf(u64)), "set A scales");
            try lt.check(api.cublasLtMatmulDescSetAttribute(s.desc, desc_b_scale_pointer, &any_scales, @sizeOf(u64)), "set B scales");
        }
        const create: LayoutCreate = @ptrCast(api.cublasLtMatrixLayoutCreate);
        const in = if (s.block) r_4f_e2m1 else r_8f_e4m3;
        // column-major view: D^T[n, m] = W[n, k] (stored k x n, transposed) . X^T[k, m]
        try lt.check(create(&s.a, in, k, n, @intCast(k)), "layout W");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(s.a);
        try lt.check(create(&s.b, in, k, m, @intCast(k)), "layout X");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(s.b);
        try lt.check(create(&s.c, r_16bf, n, m, @intCast(ldd)), "layout D");
        errdefer _ = api.cublasLtMatrixLayoutDestroy(s.c);
        try lt.check(api.cublasLtMatmulPreferenceCreate(&s.pref), "cublasLtMatmulPreferenceCreate");
        errdefer _ = api.cublasLtMatmulPreferenceDestroy(s.pref);
        const limit: u64 = workspace_limit;
        try lt.check(api.cublasLtMatmulPreferenceSetAttribute(s.pref, lt_.pref_max_workspace_bytes, &limit, @sizeOf(u64)), "set workspace");
        var found: [1]lt_.Heuristic = undefined;
        var count: c_int = 0;
        try lt.check(api.cublasLtMatmulAlgoGetHeuristic(s.handle, s.desc, s.a, s.b, s.c, s.c, s.pref, 1, &found, &count), "cublasLtMatmulAlgoGetHeuristic");
        if (count < 1 or found[0].state != 0) return error.NoAlgorithm;
        s.algo = found[0].algo;
        s.workspace_need = found[0].workspace_size;
        return s;
    }

    pub fn deinit(s: *Scaled) void {
        const api = s.lt.api;
        _ = api.cublasLtMatmulPreferenceDestroy(s.pref);
        _ = api.cublasLtMatrixLayoutDestroy(s.c);
        _ = api.cublasLtMatrixLayoutDestroy(s.b);
        _ = api.cublasLtMatrixLayoutDestroy(s.a);
        _ = api.cublasLtMatmulDescDestroy(s.desc);
        _ = api.cublasLtDestroy(s.handle);
        s.* = undefined;
    }

    /// D = alpha X W^T; with block scales, w_sf and x_sf are the 128x4-tiled e4m3 scales of W and X.
    pub fn run(s: *const Scaled, alpha: f32, x: u64, x_sf: u64, w: u64, w_sf: u64, d: u64, workspace: u64, workspace_len: usize, stream: cuda.abi.Stream) lt_.Error!void {
        if (workspace_len < s.workspace_need) return error.Invalid;
        const api = s.lt.api;
        if (s.block) {
            try s.lt.check(api.cublasLtMatmulDescSetAttribute(s.desc, desc_a_scale_pointer, &w_sf, @sizeOf(u64)), "set A scales");
            try s.lt.check(api.cublasLtMatmulDescSetAttribute(s.desc, desc_b_scale_pointer, &x_sf, @sizeOf(u64)), "set B scales");
        }
        const zero: f32 = 0;
        try s.lt.check(api.cublasLtMatmul(s.handle, s.desc, &alpha, w, s.a, x, s.b, &zero, d, s.c, d, s.c, &s.algo, workspace, workspace_len, stream), "cublasLtMatmul");
    }
};
