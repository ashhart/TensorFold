// Dynamic cuBLAS BF16 Tensor Core GEMM wrapper with 4-slot stream-isolated handles and strict FP32 math mode.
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
const CUBLAS_DEFAULT_MATH: c_int = 0;
const CUBLAS_COMPUTE_32F: c_int = 68;
const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

pub const max_handles: usize = 4;

const FnCreate = *const fn (*?Handle) callconv(.c) c_int;
const FnDestroy = *const fn (Handle) callconv(.c) c_int;
const FnSetStream = *const fn (Handle, cuda.abi.Stream) callconv(.c) c_int;
const FnSetMathMode = *const fn (Handle, c_int) callconv(.c) c_int;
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
    lib: ?platform.DynLib = null,
    handles: [max_handles]?Handle = .{ null, null, null, null },
    streams: [max_handles]cuda.abi.Stream = .{ null, null, null, null },
    next_evict: usize = 0,
    fn_create: ?FnCreate = null,
    fn_destroy: FnDestroy,
    fn_set_stream: FnSetStream,
    fn_set_math_mode: ?FnSetMathMode = null,
    fn_gemm_ex: FnGemmEx,

    fn enforceStrictMath(fn_set_math_mode: ?FnSetMathMode, h: Handle) void {
        if (fn_set_math_mode) |sm| _ = sm(h, CUBLAS_DEFAULT_MATH);
    }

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
        const fn_set_math_mode = so.lookup(FnSetMathMode, "cublasSetMathMode");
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
        enforceStrictMath(fn_set_math_mode, h0.?);
        enforceStrictMath(fn_set_math_mode, h1.?);
        return .{
            .lib = so,
            .handles = .{ h0.?, h1.?, null, null },
            .fn_create = fn_create,
            .fn_destroy = fn_destroy,
            .fn_set_stream = fn_set_stream,
            .fn_set_math_mode = fn_set_math_mode,
            .fn_gemm_ex = fn_gemm_ex,
        };
    }

    pub fn close(cb: *Cublas) void {
        for (&cb.handles) |*slot| {
            if (slot.*) |h| {
                _ = cb.fn_destroy(h);
                slot.* = null;
            }
        }
        if (cb.lib) |*l| {
            l.close();
            cb.lib = null;
        }
    }

    fn pickHandle(cb: *Cublas, stream: cuda.abi.Stream) ?Handle {
        for (cb.handles, cb.streams) |mh, st| {
            if (mh) |h| {
                if (st == stream) return h;
            }
        }
        for (cb.handles, 0..) |mh, idx| {
            if (mh) |h| {
                if (cb.streams[idx] == null) {
                    if (cb.fn_set_stream(h, stream) != 0) return null;
                    cb.streams[idx] = stream;
                    return h;
                }
            }
        }
        if (cb.fn_create) |create_fn| {
            for (cb.handles, 0..) |mh, idx| {
                if (mh == null) {
                    var fresh: ?Handle = null;
                    if (create_fn(&fresh) == 0) {
                        if (fresh) |h| {
                            enforceStrictMath(cb.fn_set_math_mode, h);
                            if (cb.fn_set_stream(h, stream) != 0) {
                                _ = cb.fn_destroy(h);
                                return null;
                            }
                            cb.handles[idx] = h;
                            cb.streams[idx] = stream;
                            return h;
                        }
                    }
                    break;
                }
            }
        }
        var active: usize = 0;
        for (cb.handles) |mh| {
            if (mh != null) active += 1 else break;
        }
        if (active == 0) return null;
        const idx = cb.next_evict % active;
        cb.next_evict = (idx + 1) % active;
        const h = cb.handles[idx].?;
        if (cb.fn_set_stream(h, stream) != 0) return null;
        cb.streams[idx] = stream;
        return h;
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

test "Cublas caches 4 stream handles lazily, enforces strict math mode, and round-robins 5th stream" {
    const t = std.testing;
    const Mock = struct {
        var next_id: usize = 0;
        var created: usize = 0;
        var destroyed: usize = 0;
        var set_stream_calls: usize = 0;
        var math_mode_calls: usize = 0;
        var last_math_mode: c_int = -1;
        var gemm_calls: usize = 0;

        fn reset() void {
            next_id = 0x100;
            created = 0;
            destroyed = 0;
            set_stream_calls = 0;
            math_mode_calls = 0;
            last_math_mode = -1;
            gemm_calls = 0;
        }
        fn create(out: *?Handle) callconv(.c) c_int {
            next_id += 0x10;
            created += 1;
            out.* = @ptrFromInt(next_id);
            return 0;
        }
        fn destroy(_: Handle) callconv(.c) c_int {
            destroyed += 1;
            return 0;
        }
        fn setStream(_: Handle, _: cuda.abi.Stream) callconv(.c) c_int {
            set_stream_calls += 1;
            return 0;
        }
        fn setMathMode(_: Handle, mode: c_int) callconv(.c) c_int {
            math_mode_calls += 1;
            last_math_mode = mode;
            return 0;
        }
        fn gemmEx(
            _: Handle,
            _: c_int,
            _: c_int,
            _: c_int,
            _: c_int,
            _: c_int,
            _: *const f32,
            _: ?*const anyopaque,
            _: c_int,
            _: c_int,
            _: ?*const anyopaque,
            _: c_int,
            _: c_int,
            _: *const f32,
            _: ?*anyopaque,
            _: c_int,
            _: c_int,
            compute: c_int,
            _: c_int,
        ) callconv(.c) c_int {
            if (compute != CUBLAS_COMPUTE_32F) return 1;
            gemm_calls += 1;
            return 0;
        }
    };
    Mock.reset();
    var h0: ?Handle = null;
    var h1: ?Handle = null;
    try t.expectEqual(@as(c_int, 0), Mock.create(&h0));
    try t.expectEqual(@as(c_int, 0), Mock.create(&h1));
    Cublas.enforceStrictMath(Mock.setMathMode, h0.?);
    Cublas.enforceStrictMath(Mock.setMathMode, h1.?);
    var cb: Cublas = .{
        .handles = .{ h0.?, h1.?, null, null },
        .fn_create = Mock.create,
        .fn_destroy = Mock.destroy,
        .fn_set_stream = Mock.setStream,
        .fn_set_math_mode = Mock.setMathMode,
        .fn_gemm_ex = Mock.gemmEx,
    };
    const da: kt.DenseArgs = .{ .K = 128, .N = 64, .rows = 4, .x_stride = 128, .y_stride = 64 };
    const s0 = cuda.Stream{ .d = undefined, .handle = @ptrFromInt(0x10) };
    const s1 = cuda.Stream{ .d = undefined, .handle = @ptrFromInt(0x20) };
    const s2 = cuda.Stream{ .d = undefined, .handle = @ptrFromInt(0x30) };
    const s3 = cuda.Stream{ .d = undefined, .handle = @ptrFromInt(0x40) };
    const s4 = cuda.Stream{ .d = undefined, .handle = @ptrFromInt(0x50) };

    for ([_]cuda.Stream{ s0, s1, s2, s3 }) |s| {
        try t.expect(cb.gemmBf16(s, 0x1000, 0x2000, 0x3000, false, da));
    }
    try t.expectEqual(@as(usize, 4), Mock.created);
    try t.expectEqual(@as(usize, 4), Mock.math_mode_calls);
    try t.expectEqual(CUBLAS_DEFAULT_MATH, Mock.last_math_mode);
    try t.expectEqual(@as(usize, 4), Mock.set_stream_calls);

    // Repeating all 4 streams hits the cache with zero additional cublasSetStream calls.
    for ([_]cuda.Stream{ s3, s1, s2, s0 }) |s| {
        try t.expect(cb.gemmBf16(s, 0x1000, 0x2000, 0x3000, true, da));
    }
    try t.expectEqual(@as(usize, 4), Mock.set_stream_calls);
    try t.expectEqual(@as(usize, 8), Mock.gemm_calls);

    // 5th distinct stream reuses slot 0 via round-robin without creating a 5th handle.
    try t.expect(cb.gemmBf16(s4, 0x1000, 0x2000, 0x3000, false, da));
    try t.expectEqual(@as(usize, 4), Mock.created);
    try t.expectEqual(@as(usize, 5), Mock.set_stream_calls);

    cb.close();
    try t.expectEqual(@as(usize, 4), Mock.destroyed);
}
