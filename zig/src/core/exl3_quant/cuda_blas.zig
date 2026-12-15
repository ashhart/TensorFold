//! Runtime dlopen wrappers for cuBLAS (TF32/FP32 Tensor Core GEMM & X^T X) and cuSOLVER (FP32 Cholesky).
const std = @import("std");
const cuda = @import("cuda");

const CublasHandle = ?*opaque {};
const CusolverHandle = ?*opaque {};

// cuBLAS / CUDA enum constants (CUDA 12/13 ABI).
const cublas_op_n: c_int = 0;
const cublas_op_t: c_int = 1;
const cuda_r_32f: c_int = 0;
const cublas_compute_32f: c_int = 68;
const cublas_compute_32f_fast_tf32: c_int = 77;
const cublas_gemm_default_tensor_op: c_int = 99;
const cublas_fill_mode_lower: c_int = 0;

const CublasApi = struct {
    create: *const fn (*CublasHandle) callconv(.c) c_int,
    destroy: *const fn (CublasHandle) callconv(.c) c_int,
    set_stream: *const fn (CublasHandle, cuda.abi.Stream) callconv(.c) c_int,
    gemm_ex: *const fn (
        CublasHandle,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const f32,
        u64,
        c_int,
        c_int,
        u64,
        c_int,
        c_int,
        *const f32,
        u64,
        c_int,
        c_int,
        c_int,
        c_int,
    ) callconv(.c) c_int,
};

/// Dynamic cuBLAS handle for TF32/FP32 Hessian outer products and FP32 refit GEMMs.
pub const Cublas = struct {
    lib: std.DynLib,
    api: CublasApi,
    handle: CublasHandle,

    pub fn open() ?Cublas {
        const names = [_][]const u8{ "libcublas.so.13", "libcublas.so.12", "libcublas.so" };
        for (names) |name| {
            var lib = std.DynLib.open(name) catch continue;
            const create = lib.lookup(@TypeOf(@as(CublasApi, undefined).create), "cublasCreate_v2") orelse {
                lib.close();
                continue;
            };
            const destroy = lib.lookup(@TypeOf(@as(CublasApi, undefined).destroy), "cublasDestroy_v2") orelse {
                lib.close();
                continue;
            };
            const set_stream = lib.lookup(@TypeOf(@as(CublasApi, undefined).set_stream), "cublasSetStream_v2") orelse {
                lib.close();
                continue;
            };
            const gemm_ex = lib.lookup(@TypeOf(@as(CublasApi, undefined).gemm_ex), "cublasGemmEx") orelse {
                lib.close();
                continue;
            };
            var handle: CublasHandle = null;
            if (create(&handle) != 0 or handle == null) {
                lib.close();
                continue;
            }
            return .{
                .lib = lib,
                .api = .{ .create = create, .destroy = destroy, .set_stream = set_stream, .gemm_ex = gemm_ex },
                .handle = handle,
            };
        }
        return null;
    }

    pub fn deinit(self: *Cublas) void {
        _ = self.api.destroy(self.handle);
        self.lib.close();
        self.* = undefined;
    }

    pub fn setStream(self: *const Cublas, stream: cuda.Stream) !void {
        if (self.api.set_stream(self.handle, stream.handle) != 0) return error.CublasFailed;
    }

    /// Row-major FP32 GEMM: C[m, n] = alpha * A[m, k] @ B[k, n] + beta * C[m, n].
    pub fn sgemmRowMajor(
        self: *const Cublas,
        a_dev: u64,
        b_dev: u64,
        c_dev: u64,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
        use_tf32: bool,
    ) !void {
        // Row-major C[m,n] = A[m,k] @ B[k,n] is col-major C_cm[n,m] = B_cm[n,k] @ A_cm[k,m].
        const ni: c_int = @intCast(n);
        const mi: c_int = @intCast(m);
        const ki: c_int = @intCast(k);
        const compute = if (use_tf32) cublas_compute_32f_fast_tf32 else cublas_compute_32f;
        const st = self.api.gemm_ex(
            self.handle,
            cublas_op_n,
            cublas_op_n,
            ni,
            mi,
            ki,
            &alpha,
            b_dev,
            cuda_r_32f,
            ni,
            a_dev,
            cuda_r_32f,
            ki,
            &beta,
            c_dev,
            cuda_r_32f,
            ni,
            compute,
            cublas_gemm_default_tensor_op,
        );
        if (st != 0) return error.CublasFailed;
    }

    /// Tensor Core Hessian outer product: H[k, k] = alpha * (X[m, k]^T @ X[m, k]) + beta * H[k, k].
    pub fn hessianOuterF32(
        self: *const Cublas,
        x_dev: u64,
        h_dev: u64,
        m: usize,
        k: usize,
        alpha: f32,
        beta: f32,
        use_tf32: bool,
    ) !void {
        // Row-major X[m,k] is col-major X_cm[k,m], so H_cm[k,k] = X_cm @ X_cm^T (symmetric).
        const ki: c_int = @intCast(k);
        const mi: c_int = @intCast(m);
        const compute = if (use_tf32) cublas_compute_32f_fast_tf32 else cublas_compute_32f;
        const st = self.api.gemm_ex(
            self.handle,
            cublas_op_n,
            cublas_op_t,
            ki,
            ki,
            mi,
            &alpha,
            x_dev,
            cuda_r_32f,
            ki,
            x_dev,
            cuda_r_32f,
            ki,
            &beta,
            h_dev,
            cuda_r_32f,
            ki,
            compute,
            cublas_gemm_default_tensor_op,
        );
        if (st != 0) return error.CublasFailed;
    }
};

const CusolverApi = struct {
    create: *const fn (*CusolverHandle) callconv(.c) c_int,
    destroy: *const fn (CusolverHandle) callconv(.c) c_int,
    set_stream: *const fn (CusolverHandle, cuda.abi.Stream) callconv(.c) c_int,
    spotrf_buf_size: *const fn (CusolverHandle, c_int, c_int, u64, c_int, *c_int) callconv(.c) c_int,
    spotrf: *const fn (CusolverHandle, c_int, c_int, u64, c_int, u64, c_int, u64) callconv(.c) c_int,
};

/// Dynamic cuSOLVER handle for fast GPU FP32 Cholesky (spotrf) with automatic CPU fallback.
pub const Cusolver = struct {
    lib: std.DynLib,
    api: CusolverApi,
    handle: CusolverHandle,

    pub fn open() ?Cusolver {
        const names = [_][]const u8{ "libcusolver.so.12", "libcusolver.so.11", "libcusolver.so" };
        for (names) |name| {
            var lib = std.DynLib.open(name) catch continue;
            const create = lib.lookup(@TypeOf(@as(CusolverApi, undefined).create), "cusolverDnCreate") orelse {
                lib.close();
                continue;
            };
            const destroy = lib.lookup(@TypeOf(@as(CusolverApi, undefined).destroy), "cusolverDnDestroy") orelse {
                lib.close();
                continue;
            };
            const set_stream = lib.lookup(@TypeOf(@as(CusolverApi, undefined).set_stream), "cusolverDnSetStream") orelse {
                lib.close();
                continue;
            };
            const buf_sz = lib.lookup(@TypeOf(@as(CusolverApi, undefined).spotrf_buf_size), "cusolverDnSpotrf_bufferSize") orelse {
                lib.close();
                continue;
            };
            const spotrf = lib.lookup(@TypeOf(@as(CusolverApi, undefined).spotrf), "cusolverDnSpotrf") orelse {
                lib.close();
                continue;
            };
            var handle: CusolverHandle = null;
            if (create(&handle) != 0 or handle == null) {
                lib.close();
                continue;
            }
            return .{
                .lib = lib,
                .api = .{
                    .create = create,
                    .destroy = destroy,
                    .set_stream = set_stream,
                    .spotrf_buf_size = buf_sz,
                    .spotrf = spotrf,
                },
                .handle = handle,
            };
        }
        return null;
    }

    pub fn deinit(self: *Cusolver) void {
        _ = self.api.destroy(self.handle);
        self.lib.close();
        self.* = undefined;
    }

    pub fn setStream(self: *const Cusolver, stream: cuda.Stream) !void {
        if (self.api.set_stream(self.handle, stream.handle) != 0) return error.CusolverFailed;
    }

    pub fn spotrfWorkElems(self: *const Cusolver, d_mat: u64, k: usize) !usize {
        var lwork: c_int = 0;
        const ki: c_int = @intCast(k);
        if (self.api.spotrf_buf_size(self.handle, cublas_fill_mode_lower, ki, d_mat, ki, &lwork) != 0) {
            return error.CusolverFailed;
        }
        return @intCast(@max(lwork, 1));
    }

    pub fn spotrfLower(self: *const Cusolver, d_mat: u64, k: usize, d_work: u64, work_elems: usize, d_info: u64) !void {
        const ki: c_int = @intCast(k);
        const lw: c_int = @intCast(work_elems);
        if (self.api.spotrf(self.handle, cublas_fill_mode_lower, ki, d_mat, ki, d_work, lw, d_info) != 0) {
            return error.CusolverFailed;
        }
    }
};
