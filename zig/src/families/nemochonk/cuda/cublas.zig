// Dynamic cuBLAS BF16 Tensor Core GEMM wrapper for prefill with dual stream-isolated handles and fallback.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const cuda = @import("cuda");
const kt = @import("kernel_types.zig");

const Handle = *anyopaque;

const CUDA_R_32F: c_int = 0;
const CUDA_R_16BF: c_int = 14;
const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;
const CUBLAS_COMPUTE_32F: c_int = 68;
const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

const FnCreate = *const fn (*?Handle) callconv(.c) c_int;
const FnDestroy = *const fn (Handle) callconv(.c) c_int;
const FnSetStream = *const fn (Handle, cuda.abi.Stream) callconv(.c) c_int;
const FnGemmEx = *const fn (
    Handle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f32,
    ?*const anyopaque,
    c_int,
    c_int,
    ?*const anyopaque,
    c_int,
    c_int,
    *const f32,
    ?*anyopaque,
    c_int,
    c_int,
    c_int,
    c_int,
) callconv(.c) c_int;

pub const Cublas = struct {
    lib: platform.DynLib,
    handles: [2]Handle,
    streams: [2]cuda.abi.Stream = .{ null, null },
    fn_destroy: FnDestroy,
    fn_set_stream: FnSetStream,
    fn_gemm_ex: FnGemmEx,

    pub fn open() ?Cublas {
        const names: []const []const u8 = if (builtin.os.tag == .windows)
            &.{ "cublas64_13.dll", "cublas64_12.dll" }
        else
            &.{
                "libcublas.so.13",
                "/usr/local/cuda/lib64/libcublas.so.13",
                "libcublas.so.12",
                "libcublas.so",
            };
        var lib: ?platform.DynLib = null;
        for (names) |name| {
            if (platform.DynLib.open(name)) |h| {
                lib = h;
                break;
            } else |_| {}
        }
        var so = lib orelse return null;
        const fn_create = so.lookup(FnCreate, "cublasCreate_v2") orelse {
            so.close();
            return null;
        };
        const fn_destroy = so.lookup(FnDestroy, "cublasDestroy_v2") orelse {
            so.close();
            return null;
        };
        const fn_set_stream = so.lookup(FnSetStream, "cublasSetStream_v2") orelse {
            so.close();
            return null;
        };
        const fn_gemm_ex = so.lookup(FnGemmEx, "cublasGemmEx") orelse {
            so.close();
            return null;
        };
        var h0: ?Handle = null;
        var h1: ?Handle = null;
        if (fn_create(&h0) != 0 or h0 == null) {
            so.close();
            return null;
        }
        if (fn_create(&h1) != 0 or h1 == null) {
            _ = fn_destroy(h0.?);
            so.close();
            return null;
        }
        return .{
            .lib = so,
            .handles = .{ h0.?, h1.? },
            .fn_destroy = fn_destroy,
            .fn_set_stream = fn_set_stream,
            .fn_gemm_ex = fn_gemm_ex,
        };
    }

    pub fn close(cb: *Cublas) void {
        _ = cb.fn_destroy(cb.handles[0]);
        _ = cb.fn_destroy(cb.handles[1]);
        cb.lib.close();
    }

    fn pickHandle(cb: *Cublas, stream: cuda.abi.Stream) ?Handle {
        if (cb.streams[0] == stream) return cb.handles[0];
        if (cb.streams[1] == stream) return cb.handles[1];
        const idx: usize = if (cb.streams[0] == null) 0 else 1;
        if (cb.fn_set_stream(cb.handles[idx], stream) != 0) return null;
        cb.streams[idx] = stream;
        return cb.handles[idx];
    }

    // Row-major Y[rows, N] = X[rows, K] @ W[N, K]^T via column-major Y^T[N, rows] = W[K, N]^T @ X^T[K, rows].
    pub fn gemmBf16(
        cb: *Cublas,
        s: cuda.Stream,
        x_ptr: u64,
        w_ptr: u64,
        y_ptr: u64,
        out_f32: bool,
        da: kt.DenseArgs,
    ) bool {
        const h = cb.pickHandle(s.handle) orelse return false;
        const alpha: f32 = 1.0;
        const beta: f32 = 0.0;
        const out_ty: c_int = if (out_f32) CUDA_R_32F else CUDA_R_16BF;
        const rc = cb.fn_gemm_ex(
            h,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            @intCast(da.N),
            @intCast(da.rows),
            @intCast(da.K),
            &alpha,
            @ptrFromInt(w_ptr),
            CUDA_R_16BF,
            @intCast(da.K),
            @ptrFromInt(x_ptr),
            CUDA_R_16BF,
            @intCast(da.x_stride),
            &beta,
            @ptrFromInt(y_ptr),
            out_ty,
            @intCast(da.y_stride),
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        );
        return rc == 0;
    }
};
